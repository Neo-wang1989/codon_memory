"""LoCoMo 检索升级：多检索器与混合融合。

背景：纯稠密整轮检索的证据召回仅 33-44%（LoCoMo 长轮次稀释事实）。
本模块提供：
- DenseTurnRetriever  整轮次稠密检索（基线）
- SparseRetriever     TF-IDF 词法检索（实体精确匹配，bigram）
- ChunkRetriever      句子/块级稠密检索，映射回轮次
- HybridRetriever     稠密 + 词法 RRF 融合
- HybridChunkRetriever 稠密块 + 稠密轮 + 词法 三路 RRF 融合

统一接口：index(turns: List[str]) / retrieve(question, top_k) -> List[int]。
"""

from __future__ import annotations

import re
from typing import List, Optional

import numpy as np
import torch


def rrf_fuse(rankings: List[List[int]], k: int = 60) -> List[int]:
    """Reciprocal Rank Fusion：多路排名融合。"""
    scores: dict = {}
    for ranks in rankings:
        for i, idx in enumerate(ranks):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + i + 1)
    return sorted(scores, key=scores.get, reverse=True)


def chunk_text(text: str, block_len: int = 150) -> List[str]:
    """按句子切分并合并成 ~block_len 字符的块。"""
    sents = re.split(r"(?<=[.!?。])\s+", text)
    chunks, buf = [], ""
    for s in sents:
        buf += s + " "
        if len(buf) >= block_len:
            chunks.append(buf.strip())
            buf = ""
    if buf.strip():
        chunks.append(buf.strip())
    return chunks or [text]


class DenseTurnRetriever:
    """整轮次稠密检索。"""
    def __init__(self, embedder, top_n: int = 64):
        self.embedder = embedder
        self.top_n = top_n

    def index(self, turns: List[str]):
        self.turns = turns
        self.embs = self.embedder.embed(turns)

    def retrieve(self, question: str, top_k: int = 5) -> List[int]:
        qv = self.embedder.embed([question])[0]
        sims = torch.cosine_similarity(self.embs, qv.unsqueeze(0), dim=-1)
        return torch.argsort(sims, descending=True)[:max(self.top_n, top_k)].tolist()


class SparseRetriever:
    """TF-IDF 词法检索（bigram、子线性 tf、停用词过滤）。"""
    def __init__(self, top_n: int = 64):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                          stop_words="english", min_df=1)
        self.top_n = top_n

    def index(self, turns: List[str]):
        self.turns = turns
        self.X = self.vectorizer.fit_transform(turns)

    def retrieve(self, question: str, top_k: int = 5) -> List[int]:
        q = self.vectorizer.transform([question])
        sims = np.asarray((self.X @ q.T).toarray()).ravel()
        return np.argsort(-sims)[:max(self.top_n, top_k)].tolist()


class ChunkRetriever:
    """句子/块级稠密检索，按块排名映射回轮次（去重）。"""
    def __init__(self, embedder, block_len: int = 150, top_n: int = 64):
        self.embedder = embedder
        self.block_len = block_len
        self.top_n = top_n

    def index(self, turns: List[str]):
        self.turns = turns
        self.chunks: List[tuple] = []
        for i, t in enumerate(turns):
            for c in chunk_text(t, self.block_len):
                self.chunks.append((i, c))
        self.chunk_embs = self.embedder.embed([c for _, c in self.chunks])

    def retrieve(self, question: str, top_k: int = 5) -> List[int]:
        qv = self.embedder.embed([question])[0]
        sims = torch.cosine_similarity(self.chunk_embs, qv.unsqueeze(0), dim=-1)
        order = torch.argsort(sims, descending=True).tolist()
        seen, result = set(), []
        for i in order:
            ti = self.chunks[i][0]
            if ti not in seen:
                seen.add(ti)
                result.append(ti)
            if len(result) >= max(self.top_n, top_k):
                break
        return result


class HybridRetriever:
    """稠密轮次 + 词法 RRF 融合。"""
    def __init__(self, embedder, dense_top: int = 64, sparse_top: int = 64):
        self.dense = DenseTurnRetriever(embedder, dense_top)
        self.sparse = SparseRetriever(sparse_top)

    def index(self, turns: List[str]):
        self.dense.index(turns)
        self.sparse.index(turns)

    def retrieve(self, question: str, top_k: int = 5) -> List[int]:
        ranks = [self.dense.retrieve(question, self.dense.top_n),
                 self.sparse.retrieve(question, self.sparse.top_n)]
        return rrf_fuse(ranks)[:top_k]


class HybridChunkRetriever:
    """稠密轮次 + 稠密块 + 词法 三路 RRF 融合。"""
    def __init__(self, embedder, dense_top: int = 64, sparse_top: int = 64,
                 chunk_top: int = 64):
        self.dense = DenseTurnRetriever(embedder, dense_top)
        self.sparse = SparseRetriever(sparse_top)
        self.chunk = ChunkRetriever(embedder, top_n=chunk_top)

    def index(self, turns: List[str]):
        self.dense.index(turns)
        self.sparse.index(turns)
        self.chunk.index(turns)

    def retrieve(self, question: str, top_k: int = 5) -> List[int]:
        ranks = [self.dense.retrieve(question, self.dense.top_n),
                 self.sparse.retrieve(question, self.sparse.top_n),
                 self.chunk.retrieve(question, self.chunk.top_n)]
        return rrf_fuse(ranks)[:top_k]
