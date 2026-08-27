"""FAISS 近似最近邻索引包装（P2：检索规模化）。

设计：
- IndexIDMap + IndexFlatIP：L2 归一化向量做内积 = 余弦相似度，**精确检索**
  （与暴力余弦结果一致，无召回损失）；
- 数值 id 直接用记忆的 timestamp（唯一、与 memory_id 一一对应）；
- 删除（淘汰）同步 remove_ids，保证索引与 SQLite 一致；
- 索引不单独持久化：打开库时从 SQLite 行重建（十万级 <1s），
  避免双写一致性问题——SQLite 是唯一事实源。

用法（一般由 LocalMemoryStore(ann=True) 内部使用）：
    idx = FaissIndex(dim=256)
    idx.add([1, 2], vecs)
    ids, sims = idx.search(q, top_k=5)
    idx.remove([2])
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except Exception:                     # pragma: no cover - 环境无 faiss 时降级
    faiss = None
    FAISS_AVAILABLE = False


class FaissIndex:
    """归一化向量余弦 ANN 索引（精确模式，支持增删查）。"""

    def __init__(self, dim: int):
        if not FAISS_AVAILABLE:
            raise RuntimeError("faiss 未安装：pip install faiss-cpu")
        self.dim = int(dim)
        self.index = faiss.IndexIDMap(faiss.IndexFlatIP(self.dim))

    @property
    def size(self) -> int:
        return int(self.index.ntotal)

    def add(self, ids: Sequence[int], vecs: np.ndarray) -> None:
        """批量加入：ids 为数值 id（timestamp），vecs 为 (N, dim) float32 归一化向量。"""
        if len(ids) == 0:
            return
        arr = np.ascontiguousarray(np.asarray(vecs, dtype=np.float32))
        self.index.add_with_ids(arr, np.asarray(ids, dtype=np.int64))

    def remove(self, ids: Sequence[int]) -> None:
        ids = [int(i) for i in ids if i is not None]
        if not ids:
            return
        self.index.remove_ids(np.asarray(ids, dtype=np.int64))

    def search(self, q: np.ndarray, top_k: int
               ) -> Tuple[np.ndarray, np.ndarray]:
        """查询：返回 (ids, sims)，sims 为余弦相似度（-1..1）。"""
        q = np.ascontiguousarray(np.asarray(q, dtype=np.float32)).reshape(1, -1)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        top_k = max(1, min(top_k, self.size))
        if top_k == 0 or self.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        sims, ids = self.index.search(q, top_k)
        return ids[0].astype(np.int64), sims[0].astype(np.float32)

    def rebuild(self, ids: Sequence[int], vecs: np.ndarray) -> None:
        """整体重建（打开库时从 SQLite 行同步）。"""
        self.index = faiss.IndexIDMap(faiss.IndexFlatIP(self.dim))
        self.add(ids, vecs)
