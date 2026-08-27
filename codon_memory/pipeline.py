"""记忆读取管线：转录（meta 驱动重排）、表观调控、证据计算与拒绝决策。"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from .memory import Codon, VirtualDNAGenome


# --------------------------
# 打分权重常量（转录 / 表观调控）
# --------------------------
TRANSCRIPTION_WEIGHTS = {
    "confidence": 0.3,
    "priority": 0.2,
    "conflict_penalty": -0.6,
    "age_penalty": -0.0001,
}
EPIGENETIC_WEIGHTS = {
    "conflict_penalty": -0.45,
    "age_penalty": -0.00005,
}


# --------------------------
# 转录模块 Transcription (meta驱动过滤重排)
# --------------------------
def transcription(dna_genome: VirtualDNAGenome,
                  query_vec: torch.Tensor,
                  max_work_memory_size: int,
                  current_tick: int,
                  weights: Optional[Dict] = None) -> List[Codon]:
    w = weights or TRANSCRIPTION_WEIGHTS
    # 排除当前 tick 刚写入的记忆：检索的是“过去的记忆”，避免自匹配占位
    candidates, sim_scores = dna_genome.retrieve_topk(
        query_vec, top_k=max_work_memory_size * 3, exclude_timestamp=current_tick)
    scored = []
    for codon, sim_score in zip(candidates, sim_scores):
        conflict_penalty = w["conflict_penalty"] if codon.meta["conflict_flag"] else 0.0
        conf_score = codon.meta["confidence"]
        priority_bonus = w["priority"] * codon.meta.get("priority", 0.5)
        time_age = max(0, current_tick - codon.meta["timestamp"])
        age_penalty = w["age_penalty"] * time_age
        final_score = (sim_score + w["confidence"] * conf_score
                       + priority_bonus + conflict_penalty + age_penalty)
        scored.append((final_score, codon))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [cod for s, cod in scored[:max_work_memory_size]]


# --------------------------
# 表观调控模块 Epigenetic Modulator
# --------------------------
def epigenetic_modulator(transcribed_codons: List[Codon],
                         meta_cognition_signal: Dict,
                         current_tick: int,
                         weights: Optional[Dict] = None) -> List[torch.Tensor]:
    w = weights or EPIGENETIC_WEIGHTS
    alpha_list = []
    for codon in transcribed_codons:
        meta = codon.meta
        base = meta["confidence"]
        if meta["conflict_flag"]:
            base += w["conflict_penalty"]
        # 与转录模块一致：现算年龄，不再依赖可能过期的 meta["age"]
        base += w["age_penalty"] * max(0, current_tick - meta["timestamp"])
        base += meta_cognition_signal.get("context_relevance", 0.0)
        alpha = torch.clamp(torch.tensor(base, device=codon.device), min=0.0, max=1.0)
        alpha_list.append(alpha)
    return alpha_list


# --------------------------
# 证据计算与显式不确定性拒绝
# --------------------------
def compute_evidence(query_vec: torch.Tensor, transcribed: List[Codon],
                     sim_threshold: float = 0.25) -> float:
    """证据强度：转录结果中与查询相似度超过阈值部分的加权和。
    强相关记忆（如同成员，相似度~0.84）贡献大，弱噪声（~0.26）贡献微小。"""
    return float(sum(max(0.0, torch.cosine_similarity(query_vec, c.main_vec, dim=0).item() - sim_threshold)
                     for c in transcribed))


def decide_with_rejection(backbone, wm_buf: torch.Tensor,
                          query_vec: torch.Tensor, evidence: float,
                          min_support: float = 0.10):
    """显式不确定性拒绝：证据不足时返回 None（表示“不知道”），
    否则返回主干预测的家族编号。"""
    if evidence < min_support:
        return None
    return int(torch.argmax(backbone(wm_buf, query_vec)).item())
