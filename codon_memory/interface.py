"""对外文本接口：让 LLM/agent 以自然语言使用记忆系统。

设计要点（对应"突破上下文限制"的集成蓝图）：
- 存：``remember(text)`` → 文本经可插拔嵌入器转向量，存为 Codon（原文保留在 meta）；
- 取：``recall(query)`` 内容检索；``recent(k)`` 近期片段（供上下文注入）；
      ``recall_recent(lag)`` 精确时序回忆——目标记忆被淘汰则返回 None（显式门控，不编造）；
- 管：``consolidate()`` 修复/淘汰（有家族标签时生成语义原型）；``save/load`` 跨会话持久化。

嵌入器可插拔：实现 :class:`TextEmbedder` 协议即可接入任意 LLM embedding
（如 OpenAI embedding、SentenceTransformer）。默认 :class:`HashEmbedder` 零依赖可跑。

示例::

    from codon_memory.interface import CodonMemory
    mem = CodonMemory(max_size=64)
    mem.remember("用户提到他住在上海")
    hits = mem.recall("用户在哪个城市")
    prev = mem.recall_recent(1)     # 上一轮说了什么
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence

import torch
import torch.nn.functional as F

from .memory import Codon, VirtualDNAGenome, dna_repair, recombinase


class TextEmbedder(Protocol):
    """文本 → 向量（可插拔）。实现 dim 与 embed() 即可。"""
    dim: int

    def embed(self, texts: Sequence[str]) -> torch.Tensor: ...


class HashEmbedder:
    """零依赖文本嵌入：字符 n-gram 哈希袋 + L2 归一化。演示/测试够用。"""

    def __init__(self, dim: int = 1024, ngram: tuple = (1, 3)):
        self.dim = dim
        self.ngram = ngram

    def embed(self, texts: Sequence[str]) -> torch.Tensor:
        out = torch.zeros(len(texts), self.dim)
        for i, text in enumerate(texts):
            for lo in range(self.ngram[0], self.ngram[1] + 1):
                for j in range(max(len(text) - lo + 1, 0)):
                    tok = text[j:j + lo]
                    h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                    out[i, h % self.dim] += 1.0
        return F.normalize(out, dim=-1)


@dataclass
class RecallHit:
    """一次检索/回忆的结果。"""
    text: str
    memory_id: str
    timestamp: int
    similarity: float
    source: str = ""
    meta: dict = field(default_factory=dict)


class CodonMemory:
    """文本记忆接口：LLM/agent 使用的外部记忆。"""

    def __init__(self, embedder: Optional[TextEmbedder] = None,
                 encoder=None, max_size: int = 256,
                 min_similarity: float = 0.0):
        self.embedder = embedder or HashEmbedder()
        self.encoder = encoder
        self.input_dim = self.embedder.dim
        # 无家族标签时用纯强度淘汰（min_per_family=0，max_per_family 置大）
        self.genome = VirtualDNAGenome(max_size=max_size, verbose=False,
                                       min_per_family=0,
                                       max_per_family=1 << 30)
        self.max_size = max_size
        self.min_similarity = min_similarity
        self.texts: Dict[str, str] = {}
        self.timestamps: Dict[int, str] = {}
        self._tick = 0
        self._lock = threading.Lock()

    # ---------------- 写入 ----------------
    def remember(self, text: str, source: str = "user",
                 meta: Optional[dict] = None,
                 vector: Optional[torch.Tensor] = None) -> str:
        """存入一条文本记忆，返回 memory_id。
        vector 可预计算（批量嵌入场景避免逐条调嵌入器）。"""
        with self._lock:
            self._tick += 1
            tick = self._tick
            # 刷新年龄，保证淘汰按"旧→弱"进行
            for c in self.genome.codon_list:
                c.meta["age"] = tick - c.meta["timestamp"]

            obs = vector if vector is not None else self.embedder.embed([text])[0]
            if self.encoder is not None:
                main, comp = self.encoder(obs.unsqueeze(0))
                main, comp = main[0], comp[0]
            else:
                main = F.normalize(obs, dim=-1)
                comp = torch.zeros_like(main)

            memory_id = f"mem_{tick}"
            codon = Codon(main_vec=main, comp_vec=comp, meta={
                "memory_type": "episodic",
                "timestamp": tick,
                "confidence": 0.9,
                "age": 0,
                "conflict_flag": False,
                "source": source,
                "priority": 1.0,
                "family": None,
                "member": None,
                "memory_id": memory_id,
                "text": text,
                **(meta or {}),
            })
            self.genome.append_codon(codon)
            self.texts[memory_id] = text
            self.timestamps[tick] = memory_id
            return memory_id

    # ---------------- 读取 ----------------
    def recall(self, query: str, top_k: int = 5,
               min_similarity: Optional[float] = None) -> List[RecallHit]:
        """内容检索：与查询语义最相近的记忆。"""
        threshold = self.min_similarity if min_similarity is None else min_similarity
        q = self.embedder.embed([query])[0]
        if self.encoder is not None:
            q, _ = self.encoder(q.unsqueeze(0))
            q = q[0]
        codons, sims = self.genome.retrieve_topk(q, top_k)
        return [self._to_hit(c, s) for c, s in zip(codons, sims)
                if s >= threshold]

    def recent(self, k: int = 5) -> List[RecallHit]:
        """最近 k 条记忆（时间通道，供上下文注入）。"""
        codons = sorted(self.genome.codon_list,
                        key=lambda c: c.meta["timestamp"], reverse=True)[:k]
        return [self._to_hit(c, 1.0) for c in codons]

    def recall_recent(self, lag: int = 1) -> Optional[RecallHit]:
        """精确时序回忆：lag 步前那条记忆。
        被淘汰/不存在时返回 None（显式门控，不编造）。"""
        with self._lock:
            memory_id = self.timestamps.get(self._tick - lag)
            if memory_id is None:
                return None
            for c in self.genome.codon_list:
                if c.meta.get("memory_id") == memory_id:
                    return self._to_hit(c, 1.0)
            return None   # 已被淘汰

    # ---------------- 管理 ----------------
    def consolidate(self) -> dict:
        """修复（年龄/冲突）+ 淘汰；存在家族标签时生成语义原型。"""
        with self._lock:
            dna_repair(self.genome, self._tick)
            has_family = any(c.meta.get("family") is not None
                             for c in self.genome.codon_list)
            semantic = 0
            if has_family:
                new_codon = recombinase(self.genome, self._tick)
                if new_codon is not None:
                    self.genome.append_codon(new_codon)
                    semantic = 1
            return {"semantic_created": semantic,
                    "size": len(self.genome.codon_list),
                    "tick": self._tick}

    def stats(self) -> dict:
        return {"size": len(self.genome.codon_list),
                "max_size": self.max_size,
                "tick": self._tick,
                "total_remembered": self._tick}

    # ---------------- 持久化 ----------------
    def save(self, path: str | Path) -> None:
        state = {
            "tick": self._tick,
            "texts": self.texts,
            "timestamps": self.timestamps,
            "codons": [(c.main_vec, c.comp_vec, c.meta) for c in self.genome.codon_list],
            "embedder_dim": self.embedder.dim,
            "max_size": self.max_size,
            "min_similarity": self.min_similarity,
        }
        torch.save(state, path)

    @classmethod
    def load(cls, path: str | Path, embedder: Optional[TextEmbedder] = None,
             encoder=None) -> "CodonMemory":
        state = torch.load(path, weights_only=False)
        mem = cls(embedder=embedder, encoder=encoder,
                  max_size=state["max_size"],
                  min_similarity=state["min_similarity"])
        mem._tick = state["tick"]
        mem.texts = state["texts"]
        mem.timestamps = state["timestamps"]
        for main, comp, meta in state["codons"]:
            mem.genome.codon_list.append(
                Codon(main_vec=main, comp_vec=comp, meta=meta))
        return mem

    # ---------------- 内部 ----------------
    def _to_hit(self, c: Codon, similarity: float) -> RecallHit:
        return RecallHit(
            text=c.meta.get("text", ""),
            memory_id=c.meta.get("memory_id", ""),
            timestamp=c.meta["timestamp"],
            similarity=similarity,
            source=c.meta.get("source", ""),
            meta={k: v for k, v in c.meta.items() if k != "text"},
        )


def main(argv=None) -> None:
    import argparse
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="文本记忆接口演示")
    parser.add_argument("--max-size", type=int, default=64)
    parser.add_argument("--save", type=str, default=None, help="演示后保存路径")
    args = parser.parse_args(argv)

    mem = CodonMemory(max_size=args.max_size)
    turns = [
        "用户: 帮我写一个 Python 快速排序",
        "用户: 快速排序的时间复杂度是多少",
        "用户: 周末想去杭州爬山",
        "用户: 爬山要带什么装备",
        "用户: Python 列表推导式怎么写",
    ]
    for t in turns:
        mem.remember(t)

    print("===== 文本记忆接口演示 =====")
    hits = mem.recall("python 算法 复杂度", top_k=2)
    print("内容检索 'python 算法 复杂度':")
    for h in hits:
        print(f"  [{h.similarity:.3f}] {h.text}")
    prev = mem.recall_recent(1)
    print("上一轮 (recall_recent(1)):", prev.text if prev else None)
    print("最近 3 条 (recent(3)):")
    for h in mem.recent(3):
        print(f"  t{h.timestamp}: {h.text}")
    print("统计:", mem.stats())

    if args.save:
        mem.save(args.save)
        loaded = CodonMemory.load(args.save)
        print(f"持久化验证: 加载后大小={loaded.stats()['size']}, "
              f"recall_recent(1)={'OK' if loaded.recall_recent(1) else 'MISS'}")


if __name__ == "__main__":
    main()
