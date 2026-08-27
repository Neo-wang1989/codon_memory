"""基线评估：与 随机 / 最近邻 / 无记忆 方法对比，证明记忆系统的价值。

用法：python -m codon_memory.baseline [--config cfg.json] [--queries 300]
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict

import torch
import torch.nn as nn

from .config import Config
from .data import mask_observation
from .model import (DummyBackbone, SimpleCodonEncoder, _build_memory_query,
                    evaluate_with_rejection, train_backbone, train_encoder)


class NoMemoryHead(nn.Module):
    """仅用当前观测的编码预测家族，不使用任何记忆。"""
    def __init__(self, codon_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(codon_dim, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, query_vec: torch.Tensor) -> torch.Tensor:
        return self.net(query_vec)


def train_no_memory_head(encoder: SimpleCodonEncoder,
                         family_vecs: torch.Tensor, member_vecs: torch.Tensor,
                         cfg: Config, steps: int = 2000) -> NoMemoryHead:
    """无记忆基线：仅从当前观测编码预测家族（编码器冻结）。"""
    torch.manual_seed(cfg.backbone_seed + 100)
    head = NoMemoryHead(cfg.codon_dim, cfg.num_families)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.backbone_lr,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    head.train()
    for step in range(steps):
        fam = torch.randint(0, cfg.num_families, (cfg.train_batch,))
        mem = torch.randint(0, cfg.members_per_family, (cfg.train_batch,))
        obs = family_vecs[fam] + member_vecs[fam, mem] \
              + cfg.obs_noise_std * torch.randn(cfg.train_batch, cfg.input_dim)
        obs = mask_observation(obs, cfg.query_mask_ratio)
        with torch.no_grad():
            main, _ = encoder(obs)
        logits = head(main)
        loss = nn.functional.cross_entropy(logits, fam)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return head


def evaluate_no_memory(head: NoMemoryHead, encoder: SimpleCodonEncoder,
                       family_vecs: torch.Tensor, member_vecs: torch.Tensor,
                       cfg: Config, n_queries: int = 300, seed: int = 0) -> float:
    torch.manual_seed(seed)
    head.eval()
    hits = total = 0
    with torch.no_grad():
        for _ in range(n_queries):
            fam = torch.randint(0, cfg.num_families, (1,)).item()
            mem = torch.randint(0, cfg.members_per_family, (1,)).item()
            obs = family_vecs[fam] + member_vecs[fam, mem] \
                  + cfg.obs_noise_std * torch.randn(cfg.input_dim)
            obs = mask_observation(obs, cfg.query_mask_ratio)
            main, _ = encoder(obs.unsqueeze(0))
            if torch.argmax(head(main[0])).item() == fam:
                hits += 1
            total += 1
    head.train()
    return hits / total


def evaluate_nearest_neighbor(encoder: SimpleCodonEncoder,
                              family_vecs: torch.Tensor, member_vecs: torch.Tensor,
                              cfg: Config, n_queries: int = 300, seed: int = 0) -> Dict:
    """最近邻基线：预测转录结果中与查询最相似记忆的家族；使用同一证据拒绝门。"""
    torch.manual_seed(seed)
    acc_hits = acc_total = rej_total = 0
    unans_total = unans_rejected = 0
    with torch.no_grad():
        for _ in range(n_queries):
            wm_buf, cur_f, query_vec, evidence, avail_family, transcribed = _build_memory_query(
                encoder, family_vecs, member_vecs, cfg, cfg.backbone_max_mem)
            if not transcribed:
                continue
            if evidence < cfg.decision_min_support:
                pred = None
            else:
                best = max(transcribed, key=lambda c: torch.cosine_similarity(
                    query_vec, c.main_vec, dim=0).item())
                pred = best.meta["family"]
            if pred is None:
                rej_total += 1
            else:
                acc_total += 1
                acc_hits += int(pred == cur_f)
            if avail_family < cfg.decision_min_support:
                unans_total += 1
                if pred is None:
                    unans_rejected += 1
    decided = acc_total + rej_total
    return {
        "acc": acc_hits / acc_total if acc_total else 0.0,
        "coverage": acc_total / decided if decided else 0.0,
        "reject_quality": unans_rejected / unans_total if unans_total else 0.0,
    }


def evaluate_random(cfg: Config, n_queries: int = 300, seed: int = 0) -> float:
    torch.manual_seed(seed)
    hits = 0
    for _ in range(n_queries):
        fam = torch.randint(0, cfg.num_families, (1,)).item()
        pred = torch.randint(0, cfg.num_families, (1,)).item()
        hits += int(pred == fam)
    return hits / n_queries


def run_baselines(cfg: Config, n_queries: int = 300,
                  seed: int = 123, verbose: bool = True) -> Dict:
    """训练完整系统并评估 4 条基线，返回对比结果。"""
    encoder = SimpleCodonEncoder(input_dim=cfg.input_dim, codon_dim=cfg.codon_dim,
                                 hidden_dim=cfg.encoder_hidden)
    train_report = train_encoder(encoder, cfg)
    family_vecs = train_report["family_vecs"]
    member_vecs = train_report["member_vecs"]
    encoder.eval()

    backbone = DummyBackbone(codon_dim=cfg.codon_dim, out_dim=cfg.num_families,
                             hidden_dim=cfg.backbone_hidden)
    train_backbone(backbone, encoder, family_vecs, member_vecs, cfg)

    memory = evaluate_with_rejection(backbone, encoder, family_vecs, member_vecs,
                                     cfg, n_queries=n_queries, seed=seed)
    nn_res = evaluate_nearest_neighbor(encoder, family_vecs, member_vecs, cfg,
                                       n_queries=n_queries, seed=seed)
    rand = evaluate_random(cfg, n_queries=n_queries, seed=seed)
    head = train_no_memory_head(encoder, family_vecs, member_vecs, cfg)
    no_mem = evaluate_no_memory(head, encoder, family_vecs, member_vecs, cfg,
                                n_queries=n_queries, seed=seed)

    if verbose:
        print("\n===== 基线评估 =====")
        print(f"记忆系统(骨干+拒绝): 接受准确率={memory['acc']:.1%}  "
              f"覆盖率={memory['coverage']:.1%}  应拒绝拒绝率={memory['reject_quality']:.1%}")
        print(f"最近邻(top-1+拒绝):  接受准确率={nn_res['acc']:.1%}  "
              f"覆盖率={nn_res['coverage']:.1%}  应拒绝拒绝率={nn_res['reject_quality']:.1%}")
        print(f"随机:                准确率={rand:.1%}  (理论 1/{cfg.num_families}={1 / cfg.num_families:.1%})")
        print(f"无记忆(仅当前观测):  准确率={no_mem:.1%}")

    return {"memory": memory, "nearest_neighbor": nn_res, "random": rand, "no_memory": no_mem}


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="记忆系统基线评估")
    parser.add_argument("--config", type=str, default=None, help="JSON 配置文件路径")
    parser.add_argument("--queries", type=int, default=300, help="每基线评估查询数")
    args = parser.parse_args(argv)
    cfg = Config.from_json(args.config) if args.config else Config()
    return run_baselines(cfg, n_queries=args.queries)


if __name__ == "__main__":
    main()
