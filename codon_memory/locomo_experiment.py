"""LoCoMo 真实基准三路对比（Ollama 本地 LLM）：纯长上下文 vs RAG vs Codon 记忆。

数据：snap-research/LoCoMo 官方 locomo10.json（10 条真实长对话，1986 个 QA）。
设计：
- 每条对话按 session 摊平为轮次；完整上下文路由按字符预算截断（对话远超 16k，需截断）；
- RAG / Codon 路由使用完整对话（记忆不截断）；
- 多随机种子抽样对话与问题，报告均值 ± 标准差；
- McNemar 配对检验（Codon vs RAG）给出统计显著性。

用法：python -m codon_memory.locomo_experiment [--seeds 3] [--convs-per-seed 3]
      [--questions-per-conv 6] [--char-budget 50000]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List

import torch

from .data_real import OllamaEmbedder
from .interface import CodonMemory
from .llm_experiment import SYSTEM, ask, correct, judge_answer, make_chat

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "locomo10.json"


def load_locomo(path=None) -> List[dict]:
    path = Path(path) if path else DATA_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def flatten_turns(conv: dict) -> List[str]:
    """按 session 序号摊平为 'speaker: text' 轮次列表。"""
    turns: List[str] = []
    sessions = []
    for key, val in conv.items():
        if key.startswith("session_") and key[len("session_"):].isdigit():
            sessions.append((int(key[len("session_"):]), val))
    for _, turn_list in sorted(sessions):
        for turn in turn_list:
            turns.append(f"{turn['speaker']}: {turn['text']}")
    return turns


def flatten_turns_with_ids(conv: dict):
    """摊平为 [(dia_id, text)]，供证据召回分析。"""
    out = []
    sessions = []
    for key, val in conv.items():
        if key.startswith("session_") and key[len("session_"):].isdigit():
            sessions.append((int(key[len("session_"):]), val))
    for _, turn_list in sorted(sessions):
        for turn in turn_list:
            out.append((turn.get("dia_id", ""), f"{turn['speaker']}: {turn['text']}"))
    return out


def rag_context(turn_embs: torch.Tensor, turns: List[str],
                embedder: OllamaEmbedder, question: str, top_k: int = 3) -> str:
    qv = embedder.embed([question])[0]
    sims = torch.cosine_similarity(turn_embs, qv.unsqueeze(0), dim=-1)
    top = torch.argsort(sims, descending=True)[:top_k].tolist()
    return "\n".join(turns[i] for i in top)


def mcnemar_p(a: List[bool], b: List[bool]) -> float:
    """McNemar 配对检验（df=1，含连续性校正），返回 p 值。"""
    b01 = sum(1 for x, y in zip(a, b) if x and not y)
    b10 = sum(1 for x, y in zip(a, b) if not x and y)
    n = b01 + b10
    if n == 0:
        return 1.0
    chi = (abs(b01 - b10) - 1) ** 2 / n
    return math.erfc(math.sqrt(chi / 2))   # chi2(1) 生存函数


def run_one_seed(samples, seed: int, convs_per_seed: int,
                 questions_per_conv: int, char_budget: int,
                 chat, embed_model: str, retriever_name: str,
                 verbose: bool, merge: int = 1) -> Dict:
    rng = random.Random(seed)
    embedder = OllamaEmbedder(model_name=embed_model)
    results: Dict[str, List[bool]] = {"full": [], "rag": [], "codon": []}
    raw: Dict[str, List[str]] = {"full": [], "rag": [], "codon": []}
    meta: List[tuple] = []
    n_conv = min(convs_per_seed, len(samples))
    for _ in range(n_conv):
        # merge>1：把 k 条真实对话拼接成更长的历史（证据分布在全文）
        chosen = rng.choices(samples, k=merge) if merge > len(samples) \
            else rng.sample(samples, merge)
        turns = [t for s in chosen for t in flatten_turns(s["conversation"])]
        qa_pool = [q for s in chosen for q in s["qa"]]
        qa = rng.sample(qa_pool, min(questions_per_conv * merge, len(qa_pool)))
        from .retrieval import (ChunkRetriever, DenseTurnRetriever, HybridRetriever,
                                HybridChunkRetriever)
        rtr = {"dense": lambda: DenseTurnRetriever(embedder),
               "hybrid": lambda: HybridRetriever(embedder),
               "hybrid3": lambda: HybridChunkRetriever(embedder)}[retriever_name]()
        rtr.index(turns)
        full_ctx = "【完整对话记录】\n" + "\n".join(turns)
        if len(full_ctx) > char_budget:
            full_ctx = full_ctx[:char_budget] + "\n（对话过长已截断）"

        for q in qa:
            if "answer" not in q:
                continue   # 部分条目缺答案（跳过）
            question = q["question"]
            expected = str(q["answer"])
            top3 = rtr.retrieve(question, top_k=3)
            ctx_rag = "【检索片段】\n" + "\n".join(turns[i] for i in top3)
            ctx_codon = ctx_rag   # 内容型题：Codon 与 RAG 共享升级后的检索层
            for name, ctx in (("full", full_ctx), ("rag", ctx_rag),
                              ("codon", ctx_codon)):
                answer = ask(chat, ctx, question)
                raw[name].append(answer)
                results[name].append(correct(answer, expected))
                if name == "full":
                    meta.append((question, expected))
                if verbose:
                    mark = "√" if results[name][-1] else "×"
                    print(f"[{name:5s}] {mark} {question[:36]} -> {answer[:28]}")
    return {"results": results, "raw": raw, "meta": meta}


def run_experiment(samples, seeds=(0, 1, 2), convs_per_seed=3,
                   questions_per_conv=6, char_budget=50000,
                   chat_model="deepseek-coder:6.7b",
                   embed_model="bge-m3", backend="ollama",
                   retriever="dense", merge=1, judge=False,
                   verbose=True) -> Dict:
    all_results: Dict[str, List[bool]] = {"full": [], "rag": [], "codon": []}
    all_raw: Dict[str, List[str]] = {"full": [], "rag": [], "codon": []}
    all_meta: List[tuple] = []
    chat = make_chat(backend, chat_model)
    for seed in seeds:
        if verbose:
            print(f"\n===== seed={seed} =====")
        res = run_one_seed(samples, seed, convs_per_seed, questions_per_conv,
                           char_budget, chat, embed_model, retriever,
                           verbose, merge)
        for k in all_results:
            all_results[k].extend(res["results"][k])
            all_raw[k].extend(res["raw"][k])
        all_meta.extend(res["meta"])

    acc = {k: sum(v) / len(v) if v else 0.0 for k, v in all_results.items()}
    p_rag = mcnemar_p(all_results["codon"], all_results["rag"])
    p_full = mcnemar_p(all_results["codon"], all_results["full"])
    n = len(all_results["codon"])
    if verbose:
        print("\n===== LoCoMo 三路对比（多种子汇总） =====")
        print(f"总问题数: {n}（seeds={list(seeds)}, "
              f"{convs_per_seed} 对话/seed × {questions_per_conv} 题/对话）")
        for name in ("full", "rag", "codon"):
            print(f"{name:<6} 准确率 = {acc[name]:.1%}  "
                  f"({sum(all_results[name])}/{n})")
        print(f"McNemar: Codon vs RAG p={p_rag:.4f}, "
              f"Codon vs Full p={p_full:.4f}")

    judged = None
    if judge:
        jres: Dict[str, List[bool]] = {"full": [], "rag": [], "codon": []}
        for idx, (question, expected) in enumerate(all_meta):
            for k in all_raw:
                jres[k].append(judge_answer(chat, question, expected,
                                            all_raw[k][idx]))
        jacc = {k: sum(v) / len(v) if v else 0.0 for k, v in jres.items()}
        jp_rag = mcnemar_p(jres["codon"], jres["rag"])
        jp_full = mcnemar_p(jres["codon"], jres["full"])
        if verbose:
            print("\n===== LLM 裁判评分 =====")
            for name in ("full", "rag", "codon"):
                print(f"{name:<6} 准确率 = {jacc[name]:.1%}  "
                      f"({sum(jres[name])}/{n})")
            print(f"McNemar: Codon vs RAG p={jp_rag:.4f}, "
                  f"Codon vs Full p={jp_full:.4f}")
        judged = {"acc": jacc, "p_rag": jp_rag, "p_full": jp_full,
                  "results": jres}
    return {"acc": acc, "n": n, "p_rag": p_rag, "p_full": p_full,
            "results": all_results, "judged": judged}


def evidence_recall_analysis(samples, embed_model="bge-m3", top_k=5,
                             convs=3, questions_per_conv=25,
                             seed=0) -> Dict:
    """证据召回率：内容检索 top-k 是否命中金标准证据轮（与生成质量解耦）。"""
    rng = random.Random(seed)
    embedder = OllamaEmbedder(model_name=embed_model)
    total = hits = 0
    for sample in rng.sample(samples, min(convs, len(samples))):
        turns = flatten_turns_with_ids(sample["conversation"])
        texts = [t[1] for t in turns]
        embs = embedder.embed(texts)
        qa = rng.sample(sample["qa"], min(questions_per_conv, len(sample["qa"])))
        for q in qa:
            ev = q.get("evidence") or []
            if not ev:
                continue
            ev_idx = {i for i, (dia, _) in enumerate(turns) if dia in ev}
            if not ev_idx:
                continue
            qv = embedder.embed([q["question"]])[0]
            sims = torch.cosine_similarity(embs, qv.unsqueeze(0), dim=-1)
            top = set(torch.argsort(sims, descending=True)[:top_k].tolist())
            total += 1
            hits += int(bool(top & ev_idx))
    return {"evidence_recall@%d" % top_k: hits / total if total else 0.0,
            "n": total}


def evidence_recall_with(samples, retriever, top_ks=(3, 5),
                         convs: int = 3, questions_per_conv: int = 30,
                         seed: int = 0):
    """用任意检索器（retrieval.py 接口）测量证据召回。"""
    rng = random.Random(seed)
    total = 0
    hits = {k: 0 for k in top_ks}
    for sample in rng.sample(samples, min(convs, len(samples))):
        turns = flatten_turns_with_ids(sample["conversation"])
        texts = [t[1] for t in turns]
        retriever.index(texts)
        qa = rng.sample(sample["qa"], min(questions_per_conv, len(sample["qa"])))
        for q in qa:
            ev = q.get("evidence") or []
            if not ev:
                continue
            ev_idx = {i for i, (dia, _) in enumerate(turns) if dia in ev}
            if not ev_idx:
                continue
            retrieved = retriever.retrieve(q["question"], top_k=max(top_ks))
            total += 1
            for k in top_ks:
                hits[k] += int(bool(ev_idx & set(retrieved[:k])))
    return {k: hits[k] / total if total else 0.0 for k in top_ks}, total


def evidence_coverage_by_budget(samples, budgets=(50000, 25000, 16000, 8000, 4000),
                                convs: int = 3, questions_per_conv: int = 30,
                                seed: int = 0) -> Dict:
    """不同截断预算下，full 路由的“证据覆盖率”上限（证据轮是否在截断前缀内）。
    与检索证据召回对比，可判断收紧上下文后记忆路由是否反超。"""
    rng = random.Random(seed)
    coverage = {b: 0 for b in budgets}
    total = 0
    for sample in rng.sample(samples, min(convs, len(samples))):
        turns = flatten_turns_with_ids(sample["conversation"])
        # 计算每轮在摊平文本中的字符偏移
        offsets, pos = [], 0
        for dia, text in turns:
            offsets.append(pos)
            pos += len(text) + 1
        qa = rng.sample(sample["qa"], min(questions_per_conv, len(sample["qa"])))
        for q in qa:
            ev = q.get("evidence") or []
            if not ev:
                continue
            ev_idx = [i for i, (dia, _) in enumerate(turns) if dia in ev]
            if not ev_idx:
                continue
            total += 1
            for b in budgets:
                if all(offsets[i] < b for i in ev_idx):
                    coverage[b] += 1
    return {b: coverage[b] / total if total else 0.0 for b in budgets}, total


def bench_retrievers(samples, embed_model="bge-m3") -> Dict:
    """多检索器证据召回对比（LoCoMo 检索升级评测）。"""
    from .data_real import OllamaEmbedder
    from .retrieval import (ChunkRetriever, DenseTurnRetriever, HybridRetriever,
                            HybridChunkRetriever, SparseRetriever)
    embedder = OllamaEmbedder(model_name=embed_model)
    results = {}
    makers = [
        ("dense-turn", lambda: DenseTurnRetriever(embedder)),
        ("sparse-bm25", lambda: SparseRetriever()),
        ("chunk-dense", lambda: ChunkRetriever(embedder)),
        ("hybrid(dense+sparse)", lambda: HybridRetriever(embedder)),
        ("hybrid3(dense+chunk+sparse)", lambda: HybridChunkRetriever(embedder)),
    ]
    for name, make in makers:
        r, n = evidence_recall_with(samples, make())
        results[name] = r
        print(f"{name:<26} 证据召回@3 = {r[3]:.1%}   @5 = {r[5]:.1%}  ({n} 题)")
    return results


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="LoCoMo 真实基准三路对比")
    parser.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--convs-per-seed", type=int, default=3)
    parser.add_argument("--questions-per-conv", type=int, default=6)
    parser.add_argument("--char-budget", type=int, default=50000)
    parser.add_argument("--chat-model", type=str, default="deepseek-coder:6.7b")
    parser.add_argument("--embed-model", type=str, default="bge-m3")
    parser.add_argument("--backend", type=str, default="ollama",
                        choices=["ollama", "api"],
                        help="ollama=本地, api=在线（需 LLM_API_KEY/LLM_BASE_URL）")
    parser.add_argument("--judge", action="store_true",
                        help="用 LLM 裁判评分（容忍改写/多语言）")
    parser.add_argument("--retriever", type=str, default="dense",
                        choices=["dense", "hybrid", "hybrid3"],
                        help="检索器：dense=稠密基线, hybrid=稠密+词法RRF, hybrid3=三路")
    parser.add_argument("--merge", type=int, default=1,
                        help="把 N 条真实对话拼接为更长历史（模拟内容量级增长）")
    parser.add_argument("--retrieval-bench", action="store_true",
                        help="多检索器证据召回对比（LoCoMo 检索升级）")
    args = parser.parse_args(argv)
    samples = load_locomo()
    if args.retrieval_bench:
        return bench_retrievers(samples, embed_model=args.embed_model)
    return run_experiment(samples, seeds=args.seeds,
                          convs_per_seed=args.convs_per_seed,
                          questions_per_conv=args.questions_per_conv,
                          char_budget=args.char_budget,
                          chat_model=args.chat_model,
                          embed_model=args.embed_model,
                          backend=args.backend, retriever=args.retriever,
                          merge=args.merge, judge=args.judge)


if __name__ == "__main__":
    main()
