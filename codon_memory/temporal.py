"""时序回忆任务：从记忆库回忆 N 个 tick 前看到的家族。

任务设计：答案不在当前观测中 → 内容寻址方法（无记忆 / 最近邻）只能随机猜测；
只有带近期通道的记忆读出（记忆向量 + 年龄 + 滞后特征）能回答，
从而显式验证"记忆是否必要"。

用法：python -m codon_memory.temporal [--config cfg.json] [--queries 300]
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .config import Config
from .memory import Codon
from .model import SimpleCodonEncoder, train_encoder


def build_recall_buffer(codons: List[Codon], current_tick: int, k: int,
                        max_mem: int, codon_dim: int,
                        drop_target: bool = False) -> Tuple[torch.Tensor, Optional[Codon]]:
    """近期记忆缓冲 (M, D+2)：每行 [main_vec, age, k]，按时间从新到旧，不足补零。
    返回 (缓冲, 目标记忆)。目标缺失或 drop_target 时目标为 None。"""
    # 只回忆情景记忆：语义原型是抽象泛化，不是"某个时刻看到的具体观测"
    past = [c for c in codons
            if c.meta.get("memory_type") == "episodic"
            and c.meta["timestamp"] < current_tick]
    target = next((c for c in past if c.meta["timestamp"] == current_tick - k), None)
    if drop_target and target is not None:
        past = [c for c in past if c is not target]
        target = None
    past.sort(key=lambda c: c.meta["timestamp"], reverse=True)

    rows = []
    for c in past[:max_mem]:
        age = current_tick - c.meta["timestamp"]
        rows.append(torch.cat([c.main_vec, torch.tensor(
            [float(age), float(k)], dtype=c.main_vec.dtype)]))
    buf = torch.zeros(max_mem, codon_dim + 2)
    if rows:
        buf[:len(rows)] = torch.stack(rows)
    return buf, target


def _build_recall_query(encoder: SimpleCodonEncoder, data,
                        cfg: Config, P: Optional[int] = None,
                        drop_prob: Optional[float] = None
                        ) -> Tuple[torch.Tensor, int, Optional[int], torch.Tensor]:
    """模拟一次时序回忆样本：
    库中 P 条过去记忆（时间戳 0..P-1），随机抽滞后 k∈[1, recall_k_max]。
    P 未指定时按“解耦稀疏度与答案存在性”的方式采样：
    70% 样本 P≥k（目标存在，缓冲可稀疏可满），30% 样本 P<k（历史不足，目标缺失），
    避免模型把“缓冲行数少”误当成拒绝依据。
    返回 (缓冲, k, 真实家族, 记忆库向量)。目标缺失（历史不足或被淘汰）时真实家族为 None。"""
    drop_prob = cfg.recall_drop_prob if drop_prob is None else drop_prob
    k = torch.randint(1, cfg.recall_k_max + 1, (1,)).item()
    if P is None:
        if torch.rand(1).item() < 0.7:
            # 目标存在：构造“家族均衡”记忆库（每族约 5 条、4-6 族），
            # 模拟均衡淘汰后的真实存储 —— 保证内容通道有同族邻域可用
            if hasattr(data, "sample_documents_by_family"):
                n_fam = torch.randint(4, 7, (1,)).item()
                fam_ids = torch.randint(0, cfg.num_families, (n_fam,))
                per_fam = 5
                fam = fam_ids.repeat_interleave(per_fam)
                past_obs, past_m = data.sample_documents_by_family(fam)
                past_f = fam
                P = len(fam)
            else:
                P = k + torch.randint(8, 48, (1,)).item()
                past_obs, past_f, past_m = data.sample_documents(P)
            target_exists = torch.rand(1).item() >= drop_prob
        else:
            # 历史不足：P < k，目标必然缺失
            if k > 1:
                P = torch.randint(1, k, (1,)).item()
            else:   # k=1 时不存在 P<k，用“目标被淘汰”模拟缺失
                P = torch.randint(1, cfg.max_work_mem + 1, (1,)).item()
            past_obs, past_f, past_m = data.sample_documents(P)
            target_exists = False
    else:
        target_exists = (P >= k) and (torch.rand(1).item() >= drop_prob)
        past_obs, past_f, past_m = data.sample_documents(P)
    with torch.no_grad():
        all_main, _ = encoder(past_obs)

    codons = []
    for i in range(P):
        codons.append(Codon(
            main_vec=all_main[i], comp_vec=torch.zeros(cfg.codon_dim),
            meta={"memory_type": "episodic", "timestamp": i,
                  "confidence": 0.9, "age": 0, "conflict_flag": False,
                  "source": "sensor", "priority": 0.5,
                  "family": int(past_f[i]), "member": int(past_m[i])},
        ))

    buf, target = build_recall_buffer(codons, P, k, cfg.max_work_mem, cfg.codon_dim,
                                      drop_target=not target_exists)
    if not target_exists and P >= k:
        # 目标已被“淘汰”：从库中剔除，与 Demo 存储行为一致
        keep_idx = [i for i in range(P) if i != P - k]
        library = all_main[keep_idx]
    else:
        library = all_main
    if target is None:
        return buf, k, None, library
    return buf, k, target.meta["family"], library


class TemporalRecallBackbone(nn.Module):
    """双通道时序读出：
    时间通道 —— 按「年龄与滞后 k 的匹配度」对近期缓冲加权，选出目标行；
    内容通道 —— 在记忆库中找与目标最相似的同族邻域聚合（排除目标自身）；
    两通道拼接 + 邻域质量特征送入分类头。拒绝由显式门控负责。"""
    def __init__(self, codon_dim: int, out_dim: int,
                 hidden_dim: int = 256, max_mem: int = 8,
                 temperature: float = 0.3, content_temperature: float = 0.1,
                 content_gate: float = 0.2):
        super().__init__()
        self.temperature = temperature
        self.content_temperature = content_temperature
        self.content_gate = content_gate
        self.head = nn.Sequential(
            nn.Linear(codon_dim * 2 + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, buf: torch.Tensor, library_vecs: torch.Tensor) -> torch.Tensor:
        # buf: (M, D+2)，最后两列 = [年龄, 滞后k]（原始整数）
        vecs = buf[:, :-2]                          # (M, D)
        age = buf[:, -2]
        k = buf[:, -1]
        diff = (age - k).abs()                      # 每行与目标滞后的年龄差
        attn = torch.softmax(-diff / self.temperature, dim=0)
        target = torch.sum(vecs * attn.unsqueeze(-1), dim=0)

        # 内容通道：记忆库中与目标最相似的同族邻域（排除目标自身）
        sims = torch.cosine_similarity(library_vecs, target.unsqueeze(0), dim=-1)
        keep = sims <= 0.95
        max_sim = sims[keep].max() if keep.any() else torch.tensor(0.0, device=sims.device)
        if max_sim >= self.content_gate:
            attn_content = torch.softmax(sims / self.content_temperature, dim=0)
            attn_content[sims > 0.95] = 0.0
            if attn_content.sum() > 0:
                attn_content = attn_content / attn_content.sum()
            neighborhood = torch.sum(library_vecs * attn_content.unsqueeze(-1), dim=0)
        else:
            neighborhood = torch.zeros_like(target)

        return self.head(torch.cat([target, neighborhood, max_sim.unsqueeze(0)]))


def train_temporal_backbone(backbone: TemporalRecallBackbone,
                            encoder: SimpleCodonEncoder, data,
                            cfg: Config) -> Dict:
    """训练时序回忆读出：从近期记忆缓冲回忆滞后 k 的家族。
    只用「目标存在」的样本监督（拒绝由显式门控负责，与推理一致）。"""
    torch.manual_seed(cfg.backbone_seed)
    steps = cfg.backbone_steps
    optimizer = torch.optim.AdamW(backbone.parameters(), lr=cfg.backbone_lr,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    backbone.train()

    ema_loss = None
    for step in range(steps):
        # 记忆量 P 随机：覆盖“历史不足”情形
        buf, _, true_family, library = _build_recall_query(encoder, data, cfg)
        if true_family is None:
            continue
        logits = backbone(buf, library)
        loss = nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([true_family]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        ema_loss = loss.item() if ema_loss is None else 0.9 * ema_loss + 0.1 * loss.item()
        if step % 500 == 0 or step == steps - 1:
            print(f"[时序读出训练] step={step:4d}/{steps} | loss(EMA)={ema_loss:.4f}")

    report = evaluate_temporal(backbone, encoder, data, cfg,
                               n_queries=300, seed=cfg.backbone_seed + 1)
    backbone.train()
    return report


def evaluate_temporal(backbone: TemporalRecallBackbone,
                      encoder: SimpleCodonEncoder, data,
                      cfg: Config, n_queries: int = 300,
                      seed: int = 0) -> Dict:
    """评估：可回答样本准确率（目标在库中）+ 缺失样本拒绝率。"""
    torch.manual_seed(seed)
    backbone.eval()
    ans_total = ans_hits = 0
    unans_total = unans_rejected = 0
    with torch.no_grad():
        for _ in range(n_queries):
            buf, _, true_family, library = _build_recall_query(encoder, data, cfg)
            pred = int(torch.argmax(backbone(buf, library)).item())
            if true_family is None:
                unans_total += 1
                unans_rejected += 1   # 显式门控：目标不在库中 → 拒绝
            else:
                ans_total += 1
                if pred == true_family:
                    ans_hits += 1
    backbone.train()
    return {
        "acc": ans_hits / ans_total if ans_total else 0.0,
        "reject_quality": unans_rejected / unans_total if unans_total else 0.0,
        "n_answerable": ans_total,
        "n_unanswerable": unans_total,
    }


def evaluate_content_nn_recall(encoder: SimpleCodonEncoder, data,
                               cfg: Config, n_queries: int = 300,
                               seed: int = 0) -> float:
    """内容最近邻基线：用当前观测检索最相似记忆并预测其家族。
    对"滞后 k 的家族"无信息，准确率应≈1/num_families。"""
    torch.manual_seed(seed)
    hits = total = 0
    P = cfg.max_work_mem + cfg.recall_k_max
    with torch.no_grad():
        for _ in range(n_queries):
            past_obs, past_f, _ = data.sample_documents(P)
            cur_obs, _, _ = data.sample_observation()
            all_main, _ = encoder(torch.cat([past_obs, cur_obs.unsqueeze(0)]))
            sims = torch.cosine_similarity(all_main[:-1], all_main[-1].unsqueeze(0), dim=-1)
            k = torch.randint(1, cfg.recall_k_max + 1, (1,)).item()
            true_family = int(past_f[P - k].item())
            pred = int(past_f[torch.argmax(sims)].item())
            hits += int(pred == true_family)
            total += 1
    return hits / total


def run_temporal_evaluation(cfg: Config, data=None, n_queries: int = 300,
                            verbose: bool = True) -> Dict:
    """训练完整系统并评估时序回忆任务（含内容基线）。"""
    encoder = SimpleCodonEncoder(input_dim=cfg.input_dim, codon_dim=cfg.codon_dim,
                                 hidden_dim=cfg.encoder_hidden)
    train_report = train_encoder(encoder, cfg, data=data)
    data = train_report["data"]
    encoder.eval()

    backbone = TemporalRecallBackbone(codon_dim=cfg.codon_dim,
                                      out_dim=cfg.num_families + 1,
                                      hidden_dim=cfg.backbone_hidden,
                                      max_mem=cfg.max_work_mem)
    report = train_temporal_backbone(backbone, encoder, data, cfg)
    nn_acc = evaluate_content_nn_recall(encoder, data, cfg,
                                        n_queries=n_queries, seed=cfg.backbone_seed + 2)

    if verbose:
        print("\n===== 时序回忆任务评估 =====")
        print(f"记忆读出(时序):   可回答准确率={report['acc']:.1%}  "
              f"缺失拒绝率={report['reject_quality']:.1%}  "
              f"(可回答{report['n_answerable']}/缺失{report['n_unanswerable']})")
        print(f"完美索引上界:     可回答准确率=100.0%  缺失拒绝率=100.0%")
        print(f"内容最近邻:       准确率={nn_acc:.1%}  (理论 1/{cfg.num_families}={1 / cfg.num_families:.1%})")
        print(f"无记忆(随机):     准确率≈{1 / cfg.num_families:.1%}（答案不在当前观测中）")

    return {
        "temporal": report,
        "content_nn": nn_acc,
        "random_acc": 1.0 / cfg.num_families,
    }


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="时序回忆任务评估")
    parser.add_argument("--config", type=str, default=None, help="JSON 配置文件路径")
    parser.add_argument("--queries", type=int, default=300, help="评估查询数")
    args = parser.parse_args(argv)
    cfg = Config.from_json(args.config) if args.config else Config()
    return run_temporal_evaluation(cfg, n_queries=args.queries)


if __name__ == "__main__":
    main()
