"""FAISS 索引测试：等价性、store 集成、淘汰同步。"""

import numpy as np
import pytest
import torch

from codon_memory.ann import FAISS_AVAILABLE, FaissIndex
from codon_memory.interface import HashEmbedder
from codon_memory.local_store import LocalMemoryStore, MemoryLimits

pytestmark = pytest.mark.skipif(not FAISS_AVAILABLE,
                                reason="需要 faiss-cpu")


def _norm_vectors(n, dim=64, seed=0):
    rng = np.random.RandomState(seed)
    v = rng.randn(n, dim).astype(np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)


def test_faiss_index_matches_bruteforce():
    n, dim = 1000, 64
    vecs = _norm_vectors(n, dim)
    idx = FaissIndex(dim)
    idx.add(list(range(n)), vecs)
    assert idx.size == n
    q = _norm_vectors(1, dim)[0]
    ids, sims = idx.search(q, top_k=10)
    torch_sims = torch.cosine_similarity(
        torch.from_numpy(vecs), torch.from_numpy(q).unsqueeze(0), dim=-1)
    brute_ids = torch.argsort(torch_sims, descending=True)[:10]
    assert list(ids) == [int(i) for i in brute_ids.tolist()]
    np.testing.assert_allclose(sims, torch_sims[brute_ids].numpy(), atol=1e-5)
    # 删除后同步
    idx.remove([0, 1])
    assert idx.size == n - 2
    ids2, _ = idx.search(q, top_k=10)
    assert 0 not in ids2.tolist() and 1 not in ids2.tolist()


def test_store_ann_equals_bruteforce(tmp_path):
    texts = [f"记忆 {i}: 关于主题 {i % 7} 的内容" for i in range(60)]
    emb = HashEmbedder(dim=256)
    db_a = tmp_path / "ann.db"
    db_b = tmp_path / "brute.db"
    a = LocalMemoryStore(db_a, embedder=emb,
                         limits=MemoryLimits(max_size=100), ann=True,
                         ann_threshold=0)     # 强制走 FAISS 路径
    b = LocalMemoryStore(db_b, embedder=emb,
                         limits=MemoryLimits(max_size=100), ann=False)
    for t in texts:
        a.remember(t, source="doc")
        b.remember(t, source="doc")
    for q in ("主题 3 的内容", "主题 0 的内容", "记忆 42"):
        ha = sorted(a.recall(q, top_k=5), key=lambda h: -h.similarity)
        hb = sorted(b.recall(q, top_k=5), key=lambda h: -h.similarity)
        sims_a = [round(h.similarity, 4) for h in ha]
        sims_b = [round(h.similarity, 4) for h in hb]
        assert sims_a == sims_b, f"query={q}: {sims_a} vs {sims_b}"
        # 非并列（相似度不同）位置必须 id 一致；并列位置允许平局排序差异
        for x, y in zip(ha, hb):
            if abs(x.similarity - y.similarity) > 1e-6:
                assert x.memory_id == y.memory_id
    assert a.ann_index is not None
    assert a.ann_index.size == a._count()
    a.close()
    b.close()


def test_store_ann_eviction_sync(tmp_path):
    emb = HashEmbedder(dim=256)
    db = tmp_path / "evict.db"
    store = LocalMemoryStore(db, embedder=emb,
                             limits=MemoryLimits(max_size=8, min_per_family=0,
                                                 max_per_family=0),
                             ann=True)
    for i in range(40):
        store.remember(f"记忆 {i}: 主题 {i % 4}")
    assert store._count() == 8
    assert store.ann_index.size == 8          # 淘汰同步删除索引条目
    # 已淘汰的 id 不再出现在检索中
    for h in store.recall("主题 0", top_k=8):
        assert h.memory_id in {r.memory_id for r in store._fetch_all()}
    store.close()
    # 重开：索引从 SQLite 重建且一致
    store2 = LocalMemoryStore(db, embedder=emb, ann=True)
    assert store2.ann_index.size == store2._count()
    store2.close()
