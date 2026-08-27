"""记忆核心：Codon 数据结构、记忆库（检索/淘汰）、巩固（修复/重组）。"""

from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


# --------------------------
# Codon 数据结构
# --------------------------
@dataclass
class Codon:
    main_vec: torch.Tensor
    comp_vec: torch.Tensor
    meta: Dict

    @property
    def device(self):
        return self.main_vec.device

    def to(self, device):
        return Codon(
            main_vec=self.main_vec.to(device),
            comp_vec=self.comp_vec.to(device),
            meta=copy.deepcopy(self.meta),
        )


# --------------------------
# Virtual DNA Genome 虚拟DNA记忆库
# --------------------------
class VirtualDNAGenome:
    def __init__(self, max_size: int = 256, verbose: bool = True,
                 min_per_family: int = 3, max_per_family: int = 4):
        self.codon_list: List[Codon] = []
        self.max_size = max_size
        self.verbose = verbose
        self.min_per_family = min_per_family
        self.max_per_family = max_per_family

    def append_codon(self, codon: Codon):
        """只追加，禁止修改旧codon向量；仅meta字典可内部更新。
        超过容量上限时触发家族均衡淘汰。"""
        self.codon_list.append(codon)
        self._prune()

    def _prune(self):
        if len(self.codon_list) <= self.max_size:
            return

        def strength(c: Codon) -> float:
            return (c.meta.get("confidence", 0.5)
                    + 0.5 * c.meta.get("priority", 0.5)
                    - 0.002 * c.meta.get("age", 0))

        before = len(self.codon_list)
        # 家族均衡淘汰：每个家族先保底 min_per_family 条最强记忆；
        # 剩余名额按强度全局补足，但每个家族不超过 max_per_family，
        # 避免高频家族挤爆工作记忆容量、低频家族被整体清空
        groups: Dict = {}
        for c in self.codon_list:
            groups.setdefault(c.meta.get("family"), []).append(c)

        kept = []
        evictable = []
        family_count: Dict = {}
        for codons in groups.values():
            codons_sorted = sorted(codons, key=strength, reverse=True)
            take = min(self.min_per_family, len(codons_sorted))
            kept.extend(codons_sorted[:take])
            family_count[codons_sorted[0].meta.get("family")] = take
            evictable.extend(codons_sorted[self.min_per_family:])

        evictable.sort(key=strength, reverse=True)
        room = self.max_size - len(kept)
        for c in evictable:
            if room <= 0:
                break
            fam = c.meta.get("family")
            if family_count.get(fam, 0) >= self.max_per_family:
                continue
            kept.append(c)
            family_count[fam] = family_count.get(fam, 0) + 1
            room -= 1

        kept.sort(key=strength, reverse=True)
        self.codon_list = kept[:self.max_size]
        if self.verbose:
            print(f"[记忆库] 超过容量{self.max_size}，淘汰 {before - len(self.codon_list)} 条弱记忆")

    def retrieve_topk(self, query_vec: torch.Tensor, top_k: int,
                      exclude_timestamp: Optional[int] = None) -> Tuple[List[Codon], List[float]]:
        if not self.codon_list:
            return [], []
        mat = torch.stack([c.main_vec for c in self.codon_list])              # (N, D)
        sims = torch.cosine_similarity(mat, query_vec.unsqueeze(0), dim=-1)   # (N,)
        k = min(top_k, len(self.codon_list))
        idx_list = []
        for i in torch.argsort(sims, descending=True).tolist():
            if exclude_timestamp is not None and self.codon_list[i].meta.get("timestamp") == exclude_timestamp:
                continue
            idx_list.append(i)
            if len(idx_list) >= k:
                break
        return [self.codon_list[i] for i in idx_list], [sims[i].item() for i in idx_list]


# --------------------------
# 记忆巩固：DNA修复 + 基因重组
# --------------------------
def dna_repair(dna_genome: VirtualDNAGenome, current_tick: int, conflict_thresh: float = 0.7):
    codons = dna_genome.codon_list
    # 更新老化age
    for c in codons:
        c.meta["age"] = max(0, current_tick - c.meta["timestamp"])
    # 冲突检测前清空旧标记，保证标记只反映当前状态
    for c in codons:
        c.meta["conflict_flag"] = False
    if len(codons) < 2:
        return
    # 向量化两两冲突检测：|main_i · comp_j| > thresh 则双方标记冲突
    main_mat = torch.stack([c.main_vec for c in codons])   # (N, D)
    comp_mat = torch.stack([c.comp_vec for c in codons])   # (N, D)
    sim_mat = main_mat @ comp_mat.t()                      # (N, N)
    conflict_mask = sim_mat.abs() > conflict_thresh
    conflict_mask.fill_diagonal_(False)
    flagged = conflict_mask.any(dim=0)
    for c, flag in zip(codons, flagged.tolist()):
        if flag:
            c.meta["conflict_flag"] = True


def recombinase(dna_genome: VirtualDNAGenome, current_tick: int,
                min_conf: float = 0.6) -> Optional[Codon]:
    # 只重组情景记忆：避免语义记忆自我递归造成漂移
    episodic = [c for c in dna_genome.codon_list
                if c.meta["memory_type"] == "episodic"
                and (not c.meta["conflict_flag"])
                and c.meta["confidence"] >= min_conf]
    if len(episodic) < 3:
        return None
    # 按家族分组，优先重组“尚未生成语义记忆”的最大组：语义 = 家族级泛化
    groups: Dict[int, List[Codon]] = {}
    for c in episodic:
        groups.setdefault(c.meta["family"], []).append(c)
    group = None
    for g in sorted((g for g in groups.values() if len(g) >= 3), key=len, reverse=True):
        gf = g[0].meta["family"]
        if not any(c.meta["memory_type"] == "semantic" and c.meta["family"] == gf
                   for c in dna_genome.codon_list):
            group = g
            break
    if group is None:
        return None
    group_family = group[0].meta["family"]
    # 组内按置信度从高到低选取
    selected = sorted(group, key=lambda c: c.meta["confidence"], reverse=True)[:8]
    main_stack = torch.stack([c.main_vec for c in selected])
    comp_stack = torch.stack([c.comp_vec for c in selected])
    new_main = nn.functional.normalize(torch.mean(main_stack, dim=0), dim=0)
    new_comp = nn.functional.normalize(torch.mean(comp_stack, dim=0), dim=0)
    avg_conf = sum(c.meta["confidence"] for c in selected) / len(selected)
    new_meta = {
        "memory_type": "semantic",
        "timestamp": current_tick,
        "confidence": avg_conf,
        "age": 0,
        "conflict_flag": False,
        "source": "recombination",
        "priority": 0.6,
        "family": group_family,
        "member": None,
    }
    # 直接在潜在空间构造新Codon，避免把 latent 向量误送入输入层
    return Codon(main_vec=new_main, comp_vec=new_comp, meta=new_meta)


async def memory_consolidate_task(dna_genome: VirtualDNAGenome, current_tick: int,
                                  lock: asyncio.Lock, verbose: bool = True):
    """后台异步记忆巩固任务：真正并行调度，用锁保护记忆库写操作"""
    async with lock:
        dna_repair(dna_genome, current_tick)
        new_sem_codon = recombinase(dna_genome, current_tick)
        if new_sem_codon is not None:
            dna_genome.append_codon(new_sem_codon)
            if verbose:
                print(f"[后台巩固] 生成新语义Codon, conf={new_sem_codon.meta['confidence']:.3f}")
    await asyncio.sleep(0.01)
