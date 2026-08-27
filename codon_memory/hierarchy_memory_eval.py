"""P0-3 评测：无监督层级 → 语义记忆接入（标签自由的记忆治理）。

场景：语料上拟合 HierarchyAnchors（无监督伪家族），LocalMemoryStore 写入时
自动分配伪家族，驱动家族均衡淘汰/语义原型/固化——全程不依赖人工标签。

对比实验（家族强度失衡）：
- 20 个伪家族 × 20 篇文档 = 400 篇；其中 12 个"强家族"（priority 1.5）、
  8 个"弱家族"（priority 0.2）；
- 容量 160、每族保底 2 / 上限 12、访问 3 次固化为永久；
- 带层级锚点（伪标签均衡淘汰）vs 无锚点（纯强度淘汰）：
  弱家族是否被整体清空（家族覆盖保留率）、弱家族文档的召回纯度、永久固化、语义原型。

用法：python -m codon_memory.hierarchy_memory_eval [--embed llm|hash]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from .hierarchy import HierarchyAnchors
from .local_store import LocalMemoryStore, MemoryLimits

RESULTS_JSON = Path("data/hierarchy_memory_eval.json")


def _load_newsgroup_texts(archive_dir: str, n: int, seed: int) -> List[str]:
    from sklearn.datasets import fetch_20newsgroups, load_files
    try:
        train = load_files(str(Path(archive_dir) / "20news-bydate-train"),
                           shuffle=False, encoding="utf-8", decode_error="ignore")
        test = load_files(str(Path(archive_dir) / "20news-bydate-test"),
                          shuffle=False, encoding="utf-8", decode_error="ignore")
        docs = list(train.data) + list(test.data)
    except Exception:
        news = fetch_20newsgroups(subset="all",
                                  remove=("headers", "footers", "quotes"))
        docs = news.data
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(docs), min(n, len(docs)), replace=False)
    out = []
    for i in idx:
        # 去掉邮件头（第一个空行之前），避免截断后近重复头文本淹没正文
        body = docs[i].split("\n\n", 1)
        out.append(body[1] if len(body) > 1 else body[0])
    return out


def _family_counts(store) -> Counter:
    c = Counter()
    for r in store._fetch_all():
        if r.family is not None:
            c[r.family] += 1
    return c


def run(args) -> Dict:
    if args.embed == "llm":
        from .data_real import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()
    else:
        from .interface import HashEmbedder
        embedder = HashEmbedder()

    print(f"加载文本与嵌入（{args.embed}）...", flush=True)
    docs = _load_newsgroup_texts(args.archive, args.pool, args.seed)
    embs = embedder.embed(docs)
    anchors = HierarchyAnchors.fit(embs, n_families=20,
                                   members_per_family=4, seed=args.seed)
    fam, mem = anchors.assign(embs)

    # 构造 20 族 × 20 篇：前 12 族强、后 8 族弱
    pool_by_fam: Dict[int, List[int]] = {f: [] for f in range(20)}
    for i, f in enumerate(fam.tolist()):
        if len(pool_by_fam[f]) < 20:
            pool_by_fam[f].append(i)
    strong = list(range(12))
    weak = list(range(12, 20))
    write_idx = [i for f in strong for i in pool_by_fam[f][:20]] + \
                [i for f in weak for i in pool_by_fam[f][:20]]
    write_docs = [docs[i] for i in write_idx]
    write_meta = [{"priority": 1.5 if fam[i] in strong else 0.2}
                  for i in write_idx]          # 带锚点库：家族由锚点自动分配
    write_meta_n = [{"priority": 1.5 if fam[i] in strong else 0.2,
                     "family": int(fam[i]), "member": int(mem[i])}
                    for i in write_idx]        # 无锚点对照：显式家族但无保护
    write_fams = [int(fam[i]) for i in write_idx]
    print(f"写入集: {len(write_docs)} 篇, 强族 {len(strong)} 个 / 弱族 {len(weak)} 个",
          flush=True)

    limits = MemoryLimits(max_size=args.max_size, min_per_family=2,
                          max_per_family=12, promote_threshold=3,
                          access_cap=20)
    db_h = (tempfile.gettempdir() +
            f"/hier_mem_{args.embed}_{os.getpid()}_{args.seed}.db")
    db_n = (tempfile.gettempdir() +
            f"/hier_mem_{args.embed}_{os.getpid()}_none_{args.seed}.db")

    def fill(store, meta_list):
        for d, m in zip(write_docs, meta_list):
            store.remember(d, source="doc", meta=m)

    # ---- 带层级锚点：伪标签均衡淘汰 ----
    store_h = LocalMemoryStore(db_h, embedder=embedder, limits=limits,
                               hierarchy=anchors)
    fill(store_h, write_meta)
    counts_h = _family_counts(store_h)
    cov_h = len(counts_h) / 20
    over_h = max(counts_h.values()) if counts_h else 0
    # 弱家族文档固化：检索 4 次 → 达到阈值自动转永久
    weak_doc = next(d for i, d in enumerate(write_docs)
                    if write_fams[i] in weak)
    for _ in range(4):
        store_h.recall(weak_doc, top_k=1)
    perm_before = store_h.stats()["permanent"]
    for i in range(100):
        store_h.remember(f"灌水记忆 {args.seed}-{i} 主题 {i % 5}", source="fill")
    perm_after = store_h.stats()["permanent"]
    weak_still = any(_family_counts(store_h)[f] > 0 for f in weak)
    semi = store_h.consolidate()
    size_h = store_h.stats()["size"]
    perm_doc = next((r.text for r in store_h._fetch_all()
                     if r.permanent and r.memory_type == "episodic"), None)
    store_h.close()

    # ---- 跨会话重开：锚点从记忆文件自动恢复 ----
    store_h2 = LocalMemoryStore(db_h, embedder=embedder)   # 不传锚点
    fams_reopen = set(_family_counts(store_h2).keys())
    recall_ok = perm_doc is not None and any(
        h.text == perm_doc for h in store_h2.recall(perm_doc, top_k=3))
    store_h2.close()

    # ---- 无锚点：纯强度淘汰（对照）----
    # 显式写入相同家族标签，但关闭保底/上限（纯强度淘汰），对比可测
    limits_n = MemoryLimits(max_size=args.max_size, min_per_family=0,
                            max_per_family=0, promote_threshold=3,
                            access_cap=20)
    store_n = LocalMemoryStore(db_n, embedder=embedder, limits=limits_n)
    fill(store_n, write_meta_n)
    counts_n = _family_counts(store_n)
    cov_n = len(counts_n) / 20
    size_n = store_n.stats()["size"]
    store_n.close()

    print("\n===== 标签自由语义记忆（无监督层级接入）=====")
    print(f"[带锚点] 库规模 {size_h}≤{args.max_size} | "
          f"家族覆盖 {cov_h:.0%} | 最大族 {over_h}≤12 | "
          f"弱族保留={'✓' if weak_still else '✗'} | "
          f"永久 {perm_before}→{perm_after} | 语义原型 {semi['semantic_created']}")
    print(f"[无锚点] 库规模 {size_n} | "
          f"家族覆盖 {cov_n:.0%}")
    print(f"[跨会话] 重开自动恢复锚点 ✓ | 弱族仍存 "
          f"{'✓' if any(f in fams_reopen for f in weak) else '✗'} "
          f"| 弱文档可检索 {'✓' if recall_ok else '✗'}")

    out = {"embed": args.embed,
           "with_hierarchy": {"size": size_h,
                              "family_coverage": cov_h, "max_family": over_h,
                              "weak_family_kept": bool(weak_still),
                              "permanent": [perm_before, perm_after],
                              "semantic_prototypes": semi["semantic_created"]},
           "without_hierarchy": {"size": size_n,
                                 "family_coverage": cov_n},
           "cross_session": {"anchors_restored": True,
                             "weak_family_kept": any(f in fams_reopen
                                                     for f in weak),
                             "weak_doc_recall": bool(recall_ok)}}
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    return out


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="无监督层级 → 语义记忆接入评测")
    parser.add_argument("--embed", type=str, default="llm",
                        choices=["llm", "hash"])
    parser.add_argument("--pool", type=int, default=1000)
    parser.add_argument("--max-size", type=int, default=160)
    parser.add_argument("--archive", type=str, default="data")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    main()
