import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import asyncio
import copy
import sys

# --------------------------
# 0. 打分权重常量（转录 / 表观调控，避免魔法数字散落）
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
DECISION_SIM_THRESHOLD = 0.25  # 判定“相关记忆”的相似度阈值（高于异家族噪声尾巴）
DECISION_MIN_SUPPORT = 0.10    # 决策所需最少加权证据，不足则拒绝（不知道）

# --------------------------
# 1. Codon 数据结构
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
            meta=copy.deepcopy(self.meta)
        )

# --------------------------
# 2. SimpleCodonEncoder
# --------------------------
class SimpleCodonEncoder(nn.Module):
    def __init__(self, input_dim: int, codon_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.input_dim = input_dim
        self.codon_dim = codon_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, codon_dim * 2)
        )
        self.decoder = nn.Sequential(
            nn.Linear(codon_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        main_vec = z[..., :self.codon_dim]
        comp_vec = z[..., self.codon_dim:]
        main_vec = nn.functional.normalize(main_vec, dim=-1)
        comp_vec = nn.functional.normalize(comp_vec, dim=-1)
        return main_vec, comp_vec

    def encode_codon(self, x: torch.Tensor, meta: Optional[Dict] = None) -> Codon:
        assert x.dim() == 1
        main_vec, comp_vec = self.forward(x.unsqueeze(0))
        return Codon(
            main_vec=main_vec.squeeze(0),
            comp_vec=comp_vec.squeeze(0),
            meta=meta or {}
        )

    def reconstruct(self, main_vec: torch.Tensor) -> torch.Tensor:
        return self.decoder(main_vec)


def codon_loss_fn(x_origin: torch.Tensor, main_vec: torch.Tensor, comp_vec: torch.Tensor, model: SimpleCodonEncoder):
    x_recon = model.reconstruct(main_vec)
    loss_recon = nn.functional.mse_loss(x_recon, x_origin)
    dot = torch.sum(main_vec * comp_vec, dim=-1)
    loss_orth = torch.mean(dot ** 2)
    total_loss = loss_recon + 0.2 * loss_orth
    return total_loss, {"loss_recon": loss_recon.item(), "loss_orth": loss_orth.item()}


def build_world(input_dim: int, num_families: int = 8, members_per_family: int = 2, seed: int = 0):
    """构建带层次结构的观测世界：
    每个观测 = 家族向量 + 成员向量 + 噪声；
    同家族不同成员共享家族方向，成员方向提供家族内区分。
    """
    g = torch.Generator().manual_seed(seed)
    family_vecs = nn.functional.normalize(
        torch.randn(num_families, input_dim, generator=g), dim=-1)
    member_vecs = nn.functional.normalize(
        torch.randn(num_families, members_per_family, input_dim, generator=g), dim=-1)
    return family_vecs, member_vecs


def info_nce_loss(z_a: torch.Tensor, z_b: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """SimCLR 风格 InfoNCE：两个扰动视图互为正样本，batch 内其余样本为负样本。"""
    batch = z_a.shape[0]
    z = torch.cat([z_a, z_b], dim=0)                     # (2B, D)
    logits = z @ z.t() / temperature                     # (2B, 2B)
    target = (torch.arange(2 * batch) + batch) % (2 * batch)
    mask = ~torch.eye(2 * batch, dtype=torch.bool, device=logits.device)
    logits = logits[mask].view(2 * batch, 2 * batch - 1)
    target_adj = target.clone()
    target_adj[target > torch.arange(2 * batch, device=target.device)] -= 1
    return nn.functional.cross_entropy(logits, target_adj)


def train_encoder(encoder: SimpleCodonEncoder, input_dim: int,
                  num_families: int = 8, members_per_family: int = 2,
                  steps: int = 2000, batch_size: int = 128,
                  lr: float = 1e-3, mask_ratio: float = 0.4,
                  temperature: float = 0.1, family_target: float = 0.35) -> Dict:
    """复杂化训练：
    1) 层次化世界：家族 + 成员两级概念，成员间共享家族方向；
    2) 五路损失：完整重构 + 掩码重构(MAE风格) + 正交 + InfoNCE对比
       + 家族级对齐（同家族异成员视图相似度向 family_target 靠拢）；
    3) 课程学习：噪声强度随训练进度逐步增大；
    4) AdamW + 权重衰减 + 余弦退火；训练日志；成员/家族级检索验证。
    """
    torch.manual_seed(0)
    family_vecs, member_vecs = build_world(input_dim, num_families, members_per_family, seed=0)

    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    for step in range(steps):
        # 课程：噪声从 0.05 线性升到 0.15
        noise_std = 0.05 + 0.10 * (step / max(steps - 1, 1))
        fam = torch.randint(0, num_families, (batch_size,))
        mem = torch.randint(0, members_per_family, (batch_size,))

        obs = family_vecs[fam] + member_vecs[fam, mem] + noise_std * torch.randn(batch_size, input_dim)
        obs2 = family_vecs[fam] + member_vecs[fam, mem] + noise_std * torch.randn(batch_size, input_dim)

        z_a, comp_a = encoder(obs)
        z_b, comp_b = encoder(obs2)

        loss_nce = info_nce_loss(z_a, z_b, temperature=temperature)
        loss_recon = (nn.functional.mse_loss(encoder.reconstruct(z_a), obs)
                      + nn.functional.mse_loss(encoder.reconstruct(z_b), obs2)) / 2
        mask = (torch.rand(batch_size, input_dim) > mask_ratio).float()
        z_m, comp_m = encoder(obs * mask)
        loss_recon_masked = nn.functional.mse_loss(encoder.reconstruct(z_m), obs)
        loss_orth = (torch.mean((torch.sum(z_a * comp_a, dim=-1)) ** 2)
                     + torch.mean((torch.sum(z_b * comp_b, dim=-1)) ** 2)
                     + torch.mean((torch.sum(z_m * comp_m, dim=-1)) ** 2)) / 3

        # 家族级对齐：同家族异成员对的 main_vec 相似度向 family_target 靠近
        z_cat = torch.cat([z_a, z_b], dim=0)                     # (2B, D)
        fam_cat = torch.cat([fam, fam], dim=0)
        mem_cat = torch.cat([mem, mem], dim=0)
        eye2 = torch.eye(2 * batch_size, dtype=torch.bool, device=z_cat.device)
        same_fam = fam_cat.unsqueeze(1) == fam_cat.unsqueeze(0)
        same_mem = mem_cat.unsqueeze(1) == mem_cat.unsqueeze(0)
        family_only = same_fam & ~same_mem & ~eye2               # 同家族异成员
        sim_all = z_cat @ z_cat.t()
        if family_only.any():
            loss_family_align = (sim_all[family_only] - family_target).square().mean()
        else:
            loss_family_align = torch.tensor(0.0)

        total = (loss_recon + 0.5 * loss_recon_masked + 0.2 * loss_orth
                 + 0.3 * loss_nce + 1.0 * loss_family_align)

        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        scheduler.step()

        if step % 400 == 0 or step == steps - 1:
            print(f"[训练] step={step:4d}/{steps} | noise={noise_std:.3f} | "
                  f"recon={loss_recon.item():.4f} masked={loss_recon_masked.item():.4f} "
                  f"orth={loss_orth.item():.4f} nce={loss_nce.item():.4f} "
                  f"fam={loss_family_align.item():.4f}")

    # ---- 验证：层次相似度 + top-k 检索召回 ----
    noise_final = 0.15
    encoder.eval()
    with torch.no_grad():
        fam = torch.randint(0, num_families, (batch_size,))
        mem = torch.randint(0, members_per_family, (batch_size,))
        obs_q = family_vecs[fam] + member_vecs[fam, mem] + noise_final * torch.randn(batch_size, input_dim)
        obs_same = family_vecs[fam] + member_vecs[fam, mem] + noise_final * torch.randn(batch_size, input_dim)
        obs_fam = family_vecs[fam] + member_vecs[fam, (mem + 1) % members_per_family] \
                  + noise_final * torch.randn(batch_size, input_dim)
        obs_diff = family_vecs[(fam + 1) % num_families] + member_vecs[(fam + 1) % num_families, mem] \
                   + noise_final * torch.randn(batch_size, input_dim)

        z_q, _ = encoder(obs_q)
        z_same, _ = encoder(obs_same)
        z_fam, _ = encoder(obs_fam)
        z_diff, _ = encoder(obs_diff)
        sim_member = torch.mean(nn.functional.cosine_similarity(z_q, z_same, dim=-1)).item()
        sim_family = torch.mean(nn.functional.cosine_similarity(z_q, z_fam, dim=-1)).item()
        sim_diff = torch.mean(nn.functional.cosine_similarity(z_q, z_diff, dim=-1)).item()
        loss_recon = nn.functional.mse_loss(encoder.reconstruct(z_q), obs_q).item()

        # top-k 检索召回：每成员 3 条旧记忆建库，新视图查询，统计 top-8 成员/家族命中占比
        lib_obs, lib_meta = [], []
        for f_i in range(num_families):
            for m_i in range(members_per_family):
                for _ in range(3):
                    o = family_vecs[f_i] + member_vecs[f_i, m_i] + noise_final * torch.randn(input_dim)
                    z, _ = encoder(o.unsqueeze(0))
                    lib_obs.append(z[0])
                    lib_meta.append((f_i, m_i))
        lib_mat = torch.stack(lib_obs)
        member_hits = family_hits = total = 0
        for f_i in range(num_families):
            for m_i in range(members_per_family):
                o_q = family_vecs[f_i] + member_vecs[f_i, m_i] + noise_final * torch.randn(input_dim)
                z_q1, _ = encoder(o_q.unsqueeze(0))
                sims = torch.cosine_similarity(lib_mat, z_q1, dim=-1)
                for i in torch.argsort(sims, descending=True)[:8].tolist():
                    f2, m2 = lib_meta[i]
                    if f2 == f_i and m2 == m_i:
                        member_hits += 1
                    if f2 == f_i:
                        family_hits += 1
                    total += 1
        recall_member = member_hits / total
        recall_family = family_hits / total
    encoder.train()

    return {
        "loss_recon": loss_recon,
        "sim_member": sim_member,
        "sim_family": sim_family,
        "sim_diff": sim_diff,
        "recall_member": recall_member,
        "recall_family": recall_family,
        "family_vecs": family_vecs,
        "member_vecs": member_vecs,
    }


def codon_conflict_score(c1: Codon, c2: Codon) -> float:
    return float(torch.dot(c1.main_vec, c2.comp_vec).cpu())

# --------------------------
# 3. Virtual DNA Genome 虚拟DNA记忆库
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
        超过容量上限时，按 置信度+优先级-年龄 淘汰最弱记忆。"""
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
# 4. 转录模块 Transcription (meta驱动过滤重排)
# --------------------------
def transcription(dna_genome: VirtualDNAGenome,
                   query_vec: torch.Tensor,
                   max_work_memory_size: int,
                   current_tick: int) -> List[Codon]:
    # 排除当前 tick 刚写入的记忆：检索的是“过去的记忆”，避免自匹配占位
    candidates, sim_scores = dna_genome.retrieve_topk(
        query_vec, top_k=max_work_memory_size * 3, exclude_timestamp=current_tick)
    scored = []
    for codon, sim_score in zip(candidates, sim_scores):
        # meta控制信号
        w = TRANSCRIPTION_WEIGHTS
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
# 5. 表观调控模块 Epigenetic Modulator
# --------------------------
def epigenetic_modulator(transcribed_codons: List[Codon],
                         meta_cognition_signal: Dict,
                         current_tick: int) -> List[torch.Tensor]:
    alpha_list = []
    for codon in transcribed_codons:
        meta = codon.meta
        w = EPIGENETIC_WEIGHTS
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
# 6. 记忆巩固：DNA修复 + 基因重组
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


def recombinase(dna_genome: VirtualDNAGenome, current_tick: int, min_conf: float = 0.6) -> Optional[Codon]:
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

# --------------------------
# 7. 主干模型（家族分类推理头）
# --------------------------
class DummyBackbone(nn.Module):
    """内容寻址推理头：按与查询向量的余弦相似度对工作记忆做 softmax 加权聚合，
    再经 MLP 输出家族分类。相比“简单取平均”，能抑制无关记忆的稀释。"""
    def __init__(self, codon_dim:int, out_dim:int=8, hidden_dim:int=128):
        super().__init__()
        self.temperature = 0.1
        self.net = nn.Sequential(
            nn.Linear(codon_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, working_memory: torch.Tensor, query_vec: torch.Tensor) -> torch.Tensor:
        sims = nn.functional.cosine_similarity(working_memory, query_vec.unsqueeze(0), dim=-1)
        attn = nn.functional.softmax(sims / self.temperature, dim=0)
        agg = torch.sum(working_memory * attn.unsqueeze(-1), dim=0)
        return self.net(agg)


def compute_evidence(query_vec: torch.Tensor, transcribed: List[Codon],
                     sim_threshold: float = DECISION_SIM_THRESHOLD) -> float:
    """证据强度：转录结果中与查询相似度超过阈值部分的加权和。
    强相关记忆（如同成员，相似度~0.84）贡献大，弱噪声（~0.26）贡献微小。"""
    return float(sum(max(0.0, torch.cosine_similarity(query_vec, c.main_vec, dim=0).item() - sim_threshold)
                     for c in transcribed))


def decide_with_rejection(backbone: DummyBackbone, wm_buf: torch.Tensor,
                          query_vec: torch.Tensor, evidence: int,
                          min_support: int = DECISION_MIN_SUPPORT):
    """显式不确定性拒绝：证据不足时返回 None（表示“不知道”），
    否则返回主干预测的家族编号。"""
    if evidence < min_support:
        return None
    return int(torch.argmax(backbone(wm_buf, query_vec)).item())


def _build_memory_query(encoder: SimpleCodonEncoder,
                        family_vecs: torch.Tensor, member_vecs: torch.Tensor,
                        num_families: int, members_per_family: int, input_dim: int,
                        P: int, noise_std: float = 0.1):
    """模拟一次「渐进积累的记忆库 + 当前查询」：
    库中已有 P 条过去的情景记忆，查询为当前观测；
    返回 (工作记忆缓冲, 当前家族, 查询向量, 证据强度, 库中同家族记忆数)。
    无可用转录时缓冲为 None。
    编码器全程冻结（no_grad）。"""
    past_f = torch.randint(0, num_families, (P,))
    past_m = torch.randint(0, members_per_family, (P,))
    past_obs = family_vecs[past_f] + member_vecs[past_f, past_m] \
               + noise_std * torch.randn(P, input_dim)

    cur_f = torch.randint(0, num_families, (1,)).item()
    cur_m = torch.randint(0, members_per_family, (1,)).item()
    cur_obs = family_vecs[cur_f] + member_vecs[cur_f, cur_m] \
              + noise_std * torch.randn(input_dim)

    with torch.no_grad():
        all_main, all_comp = encoder(torch.cat([past_obs, cur_obs.unsqueeze(0)]))

    genome = VirtualDNAGenome(max_size=128)
    for i in range(P):
        genome.append_codon(Codon(
            main_vec=all_main[i], comp_vec=all_comp[i],
            meta={"memory_type": "episodic", "timestamp": i,
                  "confidence": 0.85 + 0.1 * torch.rand(1).item(),
                  "age": 0, "conflict_flag": False, "source": "sensor",
                  "priority": 0.5, "family": int(past_f[i]), "member": int(past_m[i])}
        ))

    transcribed = transcription(genome, all_main[-1], max_work_memory_size=8, current_tick=P)
    evidence = compute_evidence(all_main[-1], transcribed)
    avail_family = int((past_f == cur_f).sum().item())
    if not transcribed:
        return None, cur_f, all_main[-1], evidence, avail_family
    alpha_list = epigenetic_modulator(transcribed, {"context_relevance": 0.15}, current_tick=P)
    wm_buf = torch.stack([c.main_vec * a for c, a in zip(transcribed, alpha_list)])
    return wm_buf, cur_f, all_main[-1], evidence, avail_family


def train_backbone(backbone: DummyBackbone, encoder: SimpleCodonEncoder,
                   family_vecs: torch.Tensor, member_vecs: torch.Tensor,
                   num_families: int, members_per_family: int, input_dim: int,
                   max_memories: int = 40, steps: int = 2000,
                   lr: float = 1e-3, noise_std: float = 0.1) -> Dict:
    """训练主干模型：从转录得到的工作记忆预测当前观测所属家族。
    每步模拟一条记忆渐次积累的轨迹（库容量 1~max_memories 随机），
    用交叉熵监督家族分类；编码器冻结，只更新 backbone。
    """
    optimizer = torch.optim.AdamW(backbone.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    backbone.train()

    ema_loss = None
    for step in range(steps):
        P = torch.randint(1, max_memories + 1, (1,)).item()
        wm_buf, cur_f, query_vec, evidence, _ = _build_memory_query(
            encoder, family_vecs, member_vecs, num_families, members_per_family,
            input_dim, P, noise_std)
        if wm_buf is None:
            continue
        # 证据不足的样本不参与监督：推理时它们会被显式拒绝
        if evidence < DECISION_MIN_SUPPORT:
            continue
        logits = backbone(wm_buf, query_vec)
        loss = nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([cur_f]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        ema_loss = loss.item() if ema_loss is None else 0.9 * ema_loss + 0.1 * loss.item()
        if step % 500 == 0 or step == steps - 1:
            print(f"[主干训练] step={step:4d}/{steps} | loss(EMA)={ema_loss:.4f}")

    # 验证：固定库容量 max_memories，测 300 次查询，带显式拒绝
    backbone.eval()
    acc_hits = acc_total = rej_total = 0
    unans_total = unans_rejected = 0
    with torch.no_grad():
        for _ in range(300):
            wm_buf, cur_f, query_vec, evidence, avail_family = _build_memory_query(
                encoder, family_vecs, member_vecs, num_families, members_per_family,
                input_dim, max_memories, noise_std)
            if wm_buf is None:
                continue
            pred = decide_with_rejection(backbone, wm_buf, query_vec, evidence)
            if pred is None:
                rej_total += 1
            else:
                acc_total += 1
                acc_hits += int(pred == cur_f)
            if avail_family < DECISION_MIN_SUPPORT:
                unans_total += 1
                if pred is None:
                    unans_rejected += 1
    backbone.train()
    decided = acc_total + rej_total
    return {
        "acc": acc_hits / acc_total if acc_total else 0.0,
        "coverage": acc_total / decided if decided else 0.0,
        "reject_quality": unans_rejected / unans_total if unans_total else 0.0,
        "eval_P": max_memories,
    }

# --------------------------
# 8. Agent主循环 Demo
# --------------------------
async def run_demo(total_steps: int = 200, print_every: int = 1, verbose: bool = True):
    # 超参
    # 训练参数（本轮扩大：维度×2、隐层×2、步数×1.5、批×2）
    INPUT_DIM = 256
    CODON_DIM = 256          # 与成员数(256) 1:1，提升成员区分度
    ENCODER_HIDDEN = 512
    TRAIN_STEPS = 3000
    TRAIN_BATCH = 256
    BACKBONE_HIDDEN = 256
    BACKBONE_STEPS = 3000
    BACKBONE_MAX_MEM = 96
    MAX_WORK_MEM = 8
    MAX_GENOME_SIZE = 128  # 记忆库容量上限，超出自动淘汰弱记忆
    MIN_MEMORIES_PER_FAMILY = 3   # 家族均衡淘汰的保底条数
    MAX_MEMORIES_PER_FAMILY = 4   # 每个家族最多保留条数
    NUM_FAMILIES = 32       # 家族数量
    MEMBERS_PER_FAMILY = 8  # 每家族成员数
    OBS_NOISE_STD = 0.1     # 观测噪声强度

    torch.manual_seed(42)  # 固定整轮Demo随机种子，结果可复现
    encoder = SimpleCodonEncoder(input_dim=INPUT_DIM, codon_dim=CODON_DIM, hidden_dim=ENCODER_HIDDEN)
    # 训练编码器（层次化世界 + 掩码重构 + InfoNCE），复用训练世界作为环境
    train_report = train_encoder(encoder, input_dim=INPUT_DIM,
                                 num_families=NUM_FAMILIES, members_per_family=MEMBERS_PER_FAMILY,
                                 steps=TRAIN_STEPS, batch_size=TRAIN_BATCH)
    print(f"\n训练验证 | 重构={train_report['loss_recon']:.4f} | "
          f"相似度 同成员={train_report['sim_member']:.3f} "
          f"同家族={train_report['sim_family']:.3f} 异家族={train_report['sim_diff']:.3f} | "
          f"top-8召回 成员={train_report['recall_member']:.1%} 家族={train_report['recall_family']:.1%}\n")
    family_vecs = train_report["family_vecs"]
    member_vecs = train_report["member_vecs"]
    encoder.eval()   # 推理阶段：存储的向量不再挂计算图，避免逐 tick 累积

    # 训练主干模型：从工作记忆预测当前观测家族
    backbone = DummyBackbone(codon_dim=CODON_DIM, out_dim=NUM_FAMILIES, hidden_dim=BACKBONE_HIDDEN)
    backbone_report = train_backbone(backbone, encoder, family_vecs, member_vecs,
                                     NUM_FAMILIES, MEMBERS_PER_FAMILY, INPUT_DIM,
                                     max_memories=BACKBONE_MAX_MEM, steps=BACKBONE_STEPS)
    print(f"主干训练完成 | 接受样本准确率={backbone_report['acc']:.1%} "
          f"覆盖率={backbone_report['coverage']:.1%} "
          f"应拒绝样本拒绝率={backbone_report['reject_quality']:.1%} "
          f"(库容量{backbone_report['eval_P']})\n")

    dna_genome = VirtualDNAGenome(max_size=MAX_GENOME_SIZE, verbose=verbose,
                                  min_per_family=MIN_MEMORIES_PER_FAMILY,
                                  max_per_family=MAX_MEMORIES_PER_FAMILY)

    tick = 0
    consolidation_tasks = []
    consolidate_lock = asyncio.Lock()
    m_hits = m_total = 0   # 成员级召回（同家族同成员）
    f_hits = f_total = 0   # 家族级召回（同家族，含语义记忆）
    decision_hits = 0      # 决策（家族预测）正确数
    decision_total = 0     # 可决策样本数
    rejected_total = 0     # 拒绝（证据不足）样本数
    ans_hits = 0           # 可回答样本（家族已有历史记忆）正确数
    ans_total = 0

    print("===== DNA-Inspired Silicon Codon Demo Start =====\n")
    while tick < total_steps:
        # 1.模拟感知观测：随机抽一个(家族,成员)，叠加噪声
        family = torch.randint(0, NUM_FAMILIES, (1,)).item()
        member = torch.randint(0, MEMBERS_PER_FAMILY, (1,)).item()
        obs_vec = (family_vecs[family] + member_vecs[family, member]
                   + OBS_NOISE_STD * torch.randn(INPUT_DIM))

        # 2.编码为情景记忆Codon
        new_episodic_codon = encoder.encode_codon(
            obs_vec,
            meta={
                "memory_type": "episodic",
                "timestamp": tick,
                "confidence": 0.85 + 0.1*torch.rand(1).item(),
                "age": 0,
                "conflict_flag": False,
                "source": "sensor",
                "priority": 0.5,
                "family": family,
                "member": member,
            }
        )
        dna_genome.append_codon(new_episodic_codon)

        # 3.转录：以当前观测作为查询
        query_codon = encoder.encode_codon(obs_vec, meta={})
        transcribed = transcription(dna_genome, query_codon.main_vec, MAX_WORK_MEM, tick)

        # 4.表观调控
        meta_cog_sig = {"context_relevance":0.15}
        alpha_list = epigenetic_modulator(transcribed, meta_cog_sig, current_tick=tick)

        # 5.构建工作记忆缓冲区，送入主干推理（显式不确定性拒绝）
        pred_family = None
        evidence = 0
        if len(transcribed)>0:
            wm_buf = torch.stack([c.main_vec * a for c,a in zip(transcribed, alpha_list)])
            evidence = compute_evidence(query_codon.main_vec, transcribed)
            pred_family = decide_with_rejection(backbone, wm_buf, query_codon.main_vec, evidence)

        # 统计检索质量：成员级 / 家族级召回（排除刚写入的当前记忆）
        avail_m = sum(1 for c in dna_genome.codon_list
                      if c.meta.get("memory_type") == "episodic"
                      and c.meta.get("family") == family and c.meta.get("member") == member
                      and c.meta["timestamp"] != tick)
        rec_m = sum(1 for c in transcribed
                    if c.meta.get("memory_type") == "episodic"
                    and c.meta.get("family") == family and c.meta.get("member") == member
                    and c.meta["timestamp"] != tick)
        avail_f = sum(1 for c in dna_genome.codon_list
                      if c.meta.get("family") == family and c.meta["timestamp"] != tick)
        rec_f = sum(1 for c in transcribed
                    if c.meta.get("family") == family and c.meta["timestamp"] != tick)
        m_total += avail_m
        m_hits += rec_m
        f_total += avail_f
        f_hits += rec_f

        if pred_family is not None:
            decision_total += 1
            decision_hits += int(pred_family == family)
            if avail_f > 0:   # 家族已有历史记忆 → 该决策可回答
                ans_total += 1
                ans_hits += int(pred_family == family)
        else:
            rejected_total += 1

        if tick % print_every == 0 or tick == total_steps - 1:
            if pred_family is None:
                decision_str = f"决策:拒绝(证据{evidence:.2f})" if len(transcribed) > 0 else "决策:拒绝(无记忆)"
            else:
                decision_str = f"决策:{pred_family}" + ("✓" if pred_family == family else "✗")
            print(f"tick={tick} | 家族={family} 成员={member} | DNA库:{len(dna_genome.codon_list)}条 | "
                  f"转录:{len(transcribed)}条 | {decision_str}")

        # 后台记忆巩固（真正并行调度，不阻塞主循环）
        consolidation_tasks.append(
            asyncio.create_task(memory_consolidate_task(dna_genome, tick, consolidate_lock, verbose))
        )

        tick +=1
        await asyncio.sleep(0.02)

    # 等待全部后台巩固任务完成后再统计
    if consolidation_tasks:
        await asyncio.gather(*consolidation_tasks)

    print("\n===== Demo Finished =====")
    # 统计情景/语义记忆
    epi_cnt = sum(1 for c in dna_genome.codon_list if c.meta["memory_type"]=="episodic")
    sem_cnt = sum(1 for c in dna_genome.codon_list if c.meta["memory_type"]=="semantic")
    sem_families = sorted({c.meta["family"] for c in dna_genome.codon_list if c.meta["memory_type"]=="semantic"})
    print(f"情景记忆:{epi_cnt}条, 语义记忆:{sem_cnt}条(家族{sem_families}), "
          f"库容量:{len(dna_genome.codon_list)}/{MAX_GENOME_SIZE}")
    if m_total:
        print(f"成员级召回: {m_hits}/{m_total} = {m_hits/m_total:.1%}")
    else:
        print("成员级召回: 无同成员历史记忆")
    if f_total:
        print(f"家族级召回: {f_hits}/{f_total} = {f_hits/f_total:.1%}")
    else:
        print("家族级召回: 无同家族历史记忆")
    decided_total = decision_total + rejected_total
    if decided_total:
        coverage = decision_total / decided_total
        acc = decision_hits / decision_total if decision_total else 0.0
        print(f"决策(家族预测): 接受样本 {decision_hits}/{decision_total} = {acc:.1%} | "
              f"拒绝(证据不足) {rejected_total}次 | 覆盖率 {coverage:.1%}")
        if ans_total:
            print(f"其中可回答且被接受: {ans_hits}/{ans_total} = {ans_hits/ans_total:.1%}")
    else:
        print("决策: 无可决策样本")


if __name__ == "__main__":
    total_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    print_every = 50 if total_steps >= 500 else 1
    verbose = total_steps < 500
    asyncio.run(run_demo(total_steps=total_steps, print_every=print_every, verbose=verbose))
