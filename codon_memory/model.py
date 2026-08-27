"""模型：SimpleCodonEncoder、内容寻址主干，以及两阶段训练。"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .config import Config
from .data import SyntheticData, mask_observation
from .memory import Codon, VirtualDNAGenome
from .pipeline import (compute_evidence, decide_with_rejection,
                       epigenetic_modulator, transcription)


# --------------------------
# SimpleCodonEncoder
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


def codon_loss_fn(x_origin: torch.Tensor, main_vec: torch.Tensor,
                  comp_vec: torch.Tensor, model: SimpleCodonEncoder):
    x_recon = model.reconstruct(main_vec)
    loss_recon = nn.functional.mse_loss(x_recon, x_origin)
    dot = torch.sum(main_vec * comp_vec, dim=-1)
    loss_orth = torch.mean(dot ** 2)
    total_loss = loss_recon + 0.2 * loss_orth
    return total_loss, {"loss_recon": loss_recon.item(), "loss_orth": loss_orth.item()}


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


def train_encoder(encoder: SimpleCodonEncoder, cfg: Config,
                  data=None) -> Dict:
    """训练编码器（五路损失）：
    完整重构 + 掩码重构(MAE风格) + 正交 + InfoNCE对比 + 家族级对齐；
    课程噪声、AdamW + 权重衰减 + 余弦退火。
    data 为数据源（SyntheticData 或真实数据适配器），缺省用合成世界。
    """
    torch.manual_seed(cfg.encoder_seed)
    if data is None:
        data = SyntheticData(cfg.input_dim, cfg.num_families,
                             cfg.members_per_family, cfg.obs_noise_std,
                             cfg.world_seed)

    batch_size = cfg.train_batch
    steps = cfg.train_steps
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    for step in range(steps):
        # 课程：噪声从 noise_min 线性升到 noise_max
        noise_std = cfg.noise_min + (cfg.noise_max - cfg.noise_min) * (step / max(steps - 1, 1))
        obs, obs2, fam, mem = data.sample_pair_batch(batch_size, noise_std)

        z_a, comp_a = encoder(obs)
        z_b, comp_b = encoder(obs2)

        loss_nce = info_nce_loss(z_a, z_b, temperature=cfg.temperature)
        loss_recon = (nn.functional.mse_loss(encoder.reconstruct(z_a), obs)
                      + nn.functional.mse_loss(encoder.reconstruct(z_b), obs2)) / 2
        mask = (torch.rand(batch_size, cfg.input_dim) > cfg.mask_ratio).float()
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
            loss_family_align = (sim_all[family_only] - cfg.family_target).square().mean()
        else:
            loss_family_align = torch.tensor(0.0)

        total = (loss_recon + 0.5 * loss_recon_masked + 0.2 * loss_orth
                 + cfg.nce_weight * loss_nce
                 + cfg.family_align_weight * loss_family_align)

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
    encoder.eval()
    if isinstance(data, SyntheticData):
        family_vecs = data.family_vecs
        member_vecs = data.member_vecs
        noise_final = cfg.noise_max
        with torch.no_grad():
            fam = torch.randint(0, cfg.num_families, (batch_size,))
            mem = torch.randint(0, cfg.members_per_family, (batch_size,))
            obs_q = family_vecs[fam] + member_vecs[fam, mem] + noise_final * torch.randn(batch_size, cfg.input_dim)
            obs_same = family_vecs[fam] + member_vecs[fam, mem] + noise_final * torch.randn(batch_size, cfg.input_dim)
            obs_fam = family_vecs[fam] + member_vecs[fam, (mem + 1) % cfg.members_per_family] \
                      + noise_final * torch.randn(batch_size, cfg.input_dim)
            obs_diff = family_vecs[(fam + 1) % cfg.num_families] + member_vecs[(fam + 1) % cfg.num_families, mem] \
                       + noise_final * torch.randn(batch_size, cfg.input_dim)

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
            for f_i in range(cfg.num_families):
                for m_i in range(cfg.members_per_family):
                    for _ in range(3):
                        o = family_vecs[f_i] + member_vecs[f_i, m_i] + noise_final * torch.randn(cfg.input_dim)
                        z, _ = encoder(o.unsqueeze(0))
                        lib_obs.append(z[0])
                        lib_meta.append((f_i, m_i))
            lib_mat = torch.stack(lib_obs)
            member_hits = family_hits = total = 0
            for f_i in range(cfg.num_families):
                for m_i in range(cfg.members_per_family):
                    o_q = family_vecs[f_i] + member_vecs[f_i, m_i] + noise_final * torch.randn(cfg.input_dim)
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
            "data": data,
        }

    # 真实数据验证：同成员/同家族/异家族相似度 + top-8 家族召回
    with torch.no_grad():
        sim_member = _mean_cos_pairs(encoder, data, "member", n=64)
        sim_family = _mean_cos_pairs(encoder, data, "family", n=64)
        sim_diff = _mean_cos_pairs(encoder, data, "diff", n=64)
        obs, _, _ = data.sample_documents(batch_size)
        z, _ = encoder(obs)
        loss_recon = nn.functional.mse_loss(encoder.reconstruct(z), obs).item()
        recall_member, recall_family = _real_topk_recall(encoder, data)
    encoder.train()
    return {
        "loss_recon": loss_recon,
        "sim_member": sim_member,
        "sim_family": sim_family,
        "sim_diff": sim_diff,
        "recall_member": recall_member,
        "recall_family": recall_family,
        "family_vecs": None,
        "member_vecs": None,
        "data": data,
    }


def _mean_cos_pairs(encoder, data, kind: str, n: int = 64) -> float:
    """真实数据：采样指定关系的文档对，平均编码余弦相似度。"""
    sims = []
    with torch.no_grad():
        for _ in range(n):
            a, b = data.sample_related_pair(kind)
            za, _ = encoder(a.unsqueeze(0))
            zb, _ = encoder(b.unsqueeze(0))
            sims.append(nn.functional.cosine_similarity(za, zb, dim=-1).item())
    return sum(sims) / len(sims)


def _real_topk_recall(encoder, data):
    """真实数据：每家族 6 条文档建库，查询 top-8 的成员/家族命中占比。"""
    with torch.no_grad():
        lib_obs, lib_meta = [], []
        for f in range(data.num_families):
            got = 0
            while got < 6:
                obs, fam, mem = data.sample_documents(1)
                if int(fam[0]) != f:
                    continue
                z, _ = encoder(obs)
                lib_obs.append(z[0])
                lib_meta.append((int(fam[0]), int(mem[0])))
                got += 1
        lib_mat = torch.stack(lib_obs)
        member_hits = family_hits = total = 0
        for f in range(data.num_families):
            for _ in range(2):
                obs, fam, mem = data.sample_documents(1)
                if int(fam[0]) != f:
                    obs, fam, mem = data.sample_documents(1)
                if int(fam[0]) != f:
                    continue
                zq, _ = encoder(obs)
                sims = torch.cosine_similarity(lib_mat, zq, dim=-1)
                for i in torch.argsort(sims, descending=True)[:8].tolist():
                    f2, m2 = lib_meta[i]
                    if f2 == int(fam[0]) and m2 == int(mem[0]):
                        member_hits += 1
                    if f2 == int(fam[0]):
                        family_hits += 1
                    total += 1
    return member_hits / total if total else 0.0, family_hits / total if total else 0.0


# --------------------------
# 主干模型（家族分类推理头）
# --------------------------
class DummyBackbone(nn.Module):
    """内容寻址推理头：按与查询向量的余弦相似度对工作记忆做 softmax 加权聚合，
    再经 MLP 输出家族分类。相比“简单取平均”，能抑制无关记忆的稀释。"""
    def __init__(self, codon_dim: int, out_dim: int = 8, hidden_dim: int = 128):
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


def _build_memory_query(encoder: SimpleCodonEncoder,
                        family_vecs: torch.Tensor, member_vecs: torch.Tensor,
                        cfg: Config, P: int, noise_std: Optional[float] = None):
    """模拟一次「渐进积累的记忆库 + 当前查询」：
    库中已有 P 条过去的情景记忆，查询为当前观测；
    返回 (工作记忆缓冲, 当前家族, 查询向量, 证据强度, 库中同家族记忆数, 转录结果)。
    无可用转录时缓冲为 None。编码器全程冻结（no_grad）。"""
    noise_std = cfg.obs_noise_std if noise_std is None else noise_std
    past_f = torch.randint(0, cfg.num_families, (P,))
    past_m = torch.randint(0, cfg.members_per_family, (P,))
    past_obs = family_vecs[past_f] + member_vecs[past_f, past_m] \
               + noise_std * torch.randn(P, cfg.input_dim)

    cur_f = torch.randint(0, cfg.num_families, (1,)).item()
    cur_m = torch.randint(0, cfg.members_per_family, (1,)).item()
    cur_obs_raw = family_vecs[cur_f] + member_vecs[cur_f, cur_m] \
                  + noise_std * torch.randn(cfg.input_dim)
    # 掩码任务：查询观测信息残缺，必须借助记忆推断家族
    cur_obs = mask_observation(cur_obs_raw, cfg.query_mask_ratio)

    with torch.no_grad():
        all_main, all_comp = encoder(torch.cat([past_obs, cur_obs.unsqueeze(0)]))

    genome = VirtualDNAGenome(max_size=cfg.max_genome_size)
    for i in range(P):
        genome.append_codon(Codon(
            main_vec=all_main[i], comp_vec=all_comp[i],
            meta={"memory_type": "episodic", "timestamp": i,
                  "confidence": 0.85 + 0.1 * torch.rand(1).item(),
                  "age": 0, "conflict_flag": False, "source": "sensor",
                  "priority": 0.5, "family": int(past_f[i]), "member": int(past_m[i])}
        ))

    transcribed = transcription(genome, all_main[-1], max_work_memory_size=cfg.max_work_mem,
                                current_tick=P)
    evidence = compute_evidence(all_main[-1], transcribed, sim_threshold=cfg.decision_sim_threshold)
    avail_family = int((past_f == cur_f).sum().item())
    if not transcribed:
        return None, cur_f, all_main[-1], evidence, avail_family, transcribed
    alpha_list = epigenetic_modulator(transcribed, {"context_relevance": 0.15}, current_tick=P)
    wm_buf = torch.stack([c.main_vec * a for c, a in zip(transcribed, alpha_list)])
    return wm_buf, cur_f, all_main[-1], evidence, avail_family, transcribed


def evaluate_with_rejection(backbone: DummyBackbone, encoder: SimpleCodonEncoder,
                            family_vecs: torch.Tensor, member_vecs: torch.Tensor,
                            cfg: Config, n_queries: int = 300,
                            seed: Optional[int] = None) -> Dict:
    """带显式拒绝的评估：接受样本准确率、覆盖率、应拒绝样本拒绝率。"""
    if seed is not None:
        torch.manual_seed(seed)
    backbone.eval()
    acc_hits = acc_total = rej_total = 0
    unans_total = unans_rejected = 0
    min_support = cfg.decision_min_support
    with torch.no_grad():
        for _ in range(n_queries):
            wm_buf, cur_f, query_vec, evidence, avail_family, _ = _build_memory_query(
                encoder, family_vecs, member_vecs, cfg, cfg.backbone_max_mem)
            if wm_buf is None:
                continue
            pred = decide_with_rejection(backbone, wm_buf, query_vec, evidence, min_support)
            if pred is None:
                rej_total += 1
            else:
                acc_total += 1
                acc_hits += int(pred == cur_f)
            if avail_family < min_support:
                unans_total += 1
                if pred is None:
                    unans_rejected += 1
    backbone.train()
    decided = acc_total + rej_total
    return {
        "acc": acc_hits / acc_total if acc_total else 0.0,
        "coverage": acc_total / decided if decided else 0.0,
        "reject_quality": unans_rejected / unans_total if unans_total else 0.0,
        "eval_P": cfg.backbone_max_mem,
    }


def train_backbone(backbone: DummyBackbone, encoder: SimpleCodonEncoder,
                   family_vecs: torch.Tensor, member_vecs: torch.Tensor,
                   cfg: Config) -> Dict:
    """训练主干模型：从转录得到的工作记忆预测当前观测所属家族。
    每步模拟一条记忆渐次积累的轨迹（库容量 1~max_memories 随机），
    用交叉熵监督家族分类；编码器冻结，只更新 backbone；
    证据不足的样本不参与监督（推理时它们会被显式拒绝）。
    """
    torch.manual_seed(cfg.backbone_seed)
    steps = cfg.backbone_steps
    max_memories = cfg.backbone_max_mem
    min_support = cfg.decision_min_support

    optimizer = torch.optim.AdamW(backbone.parameters(), lr=cfg.backbone_lr,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    backbone.train()

    ema_loss = None
    for step in range(steps):
        P = torch.randint(1, max_memories + 1, (1,)).item()
        wm_buf, cur_f, query_vec, evidence, _, _ = _build_memory_query(
            encoder, family_vecs, member_vecs, cfg, P)
        if wm_buf is None:
            continue
        if evidence < min_support:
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

    # 验证：固定库容量 max_memories，带显式拒绝
    return evaluate_with_rejection(backbone, encoder, family_vecs, member_vecs, cfg)
