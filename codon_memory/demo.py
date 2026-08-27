"""Agent 主循环 Demo：世界采样 → 编码 → 记忆 → 时序回忆决策 → 巩固。"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Dict

import torch

from .config import Config
from .data import mask_observation
from .memory import VirtualDNAGenome, memory_consolidate_task
from .model import SimpleCodonEncoder, train_encoder
from .pipeline import transcription
from .temporal import (TemporalRecallBackbone, build_recall_buffer,
                       train_temporal_backbone)


async def run_demo(cfg: Config) -> Dict:
    encoder = SimpleCodonEncoder(input_dim=cfg.input_dim, codon_dim=cfg.codon_dim,
                                 hidden_dim=cfg.encoder_hidden)
    # 训练编码器（层次化世界 + 五路损失），复用训练世界作为环境
    train_report = train_encoder(encoder, cfg)
    print(f"\n训练验证 | 重构={train_report['loss_recon']:.4f} | "
          f"相似度 同成员={train_report['sim_member']:.3f} "
          f"同家族={train_report['sim_family']:.3f} 异家族={train_report['sim_diff']:.3f} | "
          f"top-8召回 成员={train_report['recall_member']:.1%} 家族={train_report['recall_family']:.1%}\n")
    data = train_report["data"]
    encoder.eval()   # 推理阶段：存储的向量不再挂计算图，避免逐 tick 累积

    # 训练时序记忆读出：回忆 recall_lag 个 tick 前的家族
    temporal_backbone = TemporalRecallBackbone(codon_dim=cfg.codon_dim,
                                               out_dim=cfg.num_families,
                                               hidden_dim=cfg.backbone_hidden,
                                               max_mem=cfg.max_work_mem)
    temporal_report = train_temporal_backbone(temporal_backbone, encoder, data, cfg)
    print(f"时序读出训练完成 | 可回答准确率={temporal_report['acc']:.1%} "
          f"缺失拒绝率={temporal_report['reject_quality']:.1%}\n")

    dna_genome = VirtualDNAGenome(max_size=cfg.max_genome_size, verbose=cfg.verbose,
                                  min_per_family=cfg.min_per_family,
                                  max_per_family=cfg.max_per_family)

    torch.manual_seed(cfg.seed)   # 固定观测序列种子，结果可复现
    tick = 0
    consolidation_tasks = []
    consolidate_lock = asyncio.Lock()
    m_hits = m_total = 0      # 成员级召回（内容检索诊断）
    f_hits = f_total = 0      # 家族级召回（内容检索诊断）
    ans_hits = ans_total = 0  # 时序回忆：答案在库中
    unans_rejected = unans_total = 0  # 时序回忆：答案已被淘汰
    decision_hits = decision_total = 0  # 提交了家族预测
    rejected_total = 0        # 输出 REJECT 类

    print("===== DNA-Inspired Silicon Codon Demo Start =====\n")
    while tick < cfg.total_steps:
        # 1.模拟感知观测：随机抽一个(家族,成员)，叠加噪声
        obs_vec, family, member = data.sample_observation()

        # 2.编码为情景记忆Codon
        new_episodic_codon = encoder.encode_codon(
            obs_vec,
            meta={
                "memory_type": "episodic",
                "timestamp": tick,
                "confidence": 0.85 + 0.1 * torch.rand(1).item(),
                "age": 0,
                "conflict_flag": False,
                "source": "sensor",
                "priority": 0.5,
                "family": family,
                "member": member,
            }
        )
        dna_genome.append_codon(new_episodic_codon)

        # 3.内容检索诊断（转录）：记忆库仍支持内容寻址
        query_obs = mask_observation(obs_vec, cfg.query_mask_ratio)
        query_codon = encoder.encode_codon(query_obs, meta={})
        transcribed = transcription(dna_genome, query_codon.main_vec,
                                    cfg.max_work_mem, tick)

        # 4.时序回忆决策：recall_lag 个 tick 前的家族（时间通道 + 内容通道）
        buf, target_codon = build_recall_buffer(
            dna_genome.codon_list, tick, cfg.recall_lag,
            cfg.max_work_mem, cfg.codon_dim)
        library_list = [c.main_vec for c in dna_genome.codon_list
                        if c.meta.get("memory_type") == "episodic"
                        and c.meta["timestamp"] != tick]
        library_vecs = torch.stack(library_list) if library_list \
            else torch.zeros(1, cfg.codon_dim)
        pred = int(torch.argmax(temporal_backbone(buf, library_vecs)).item())
        if target_codon is not None:
            ans_total += 1
            decision_total += 1
            if pred == target_codon.meta["family"]:
                ans_hits += 1
                decision_hits += 1
        else:
            unans_total += 1
            unans_rejected += 1      # 显式门控：目标记忆不在库中 → 拒绝
            rejected_total += 1

        # 内容检索召回统计（排除刚写入的当前记忆）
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

        if tick % cfg.print_every == 0 or tick == cfg.total_steps - 1:
            if target_codon is None:
                decision_str = "决策:拒绝(回忆缺失)"
            else:
                decision_str = f"决策:{pred}" + ("√" if pred == target_codon.meta["family"] else "×")
            print(f"tick={tick} | 家族={family} 成员={member} | "
                  f"DNA库:{len(dna_genome.codon_list)}条 | 转录:{len(transcribed)}条 | "
                  f"回忆{cfg.recall_lag}前:{decision_str}")

        # 后台记忆巩固（真正并行调度，不阻塞主循环）
        consolidation_tasks.append(
            asyncio.create_task(memory_consolidate_task(dna_genome, tick, consolidate_lock, cfg.verbose))
        )

        tick += 1
        await asyncio.sleep(0.02)

    # 等待全部后台巩固任务完成后再统计
    if consolidation_tasks:
        await asyncio.gather(*consolidation_tasks)

    print("\n===== Demo Finished =====")
    epi_cnt = sum(1 for c in dna_genome.codon_list if c.meta["memory_type"] == "episodic")
    sem_cnt = sum(1 for c in dna_genome.codon_list if c.meta["memory_type"] == "semantic")
    sem_families = sorted({c.meta["family"] for c in dna_genome.codon_list
                           if c.meta["memory_type"] == "semantic"})
    print(f"情景记忆:{epi_cnt}条, 语义记忆:{sem_cnt}条(家族{sem_families}), "
          f"库容量:{len(dna_genome.codon_list)}/{cfg.max_genome_size}")
    if m_total:
        print(f"成员级召回: {m_hits}/{m_total} = {m_hits/m_total:.1%}")
    else:
        print("成员级召回: 无同成员历史记忆")
    if f_total:
        print(f"家族级召回: {f_hits}/{f_total} = {f_hits/f_total:.1%}")
    else:
        print("家族级召回: 无同家族历史记忆")

    if ans_total:
        print(f"时序回忆({cfg.recall_lag} tick前): 可回答 {ans_hits}/{ans_total} = {ans_hits/ans_total:.1%}")
    else:
        print("时序回忆: 无答案在库中的样本")
    if unans_total:
        print(f"回忆缺失(已淘汰): 正确拒绝 {unans_rejected}/{unans_total} = {unans_rejected/unans_total:.1%}")
    decided_total = decision_total + rejected_total
    coverage = decision_total / decided_total if decided_total else 0.0
    acc = decision_hits / decision_total if decision_total else 0.0
    if decided_total:
        print(f"决策: 接受 {decision_hits}/{decision_total} = {acc:.1%} | "
              f"拒绝 {rejected_total}次 | 覆盖率 {coverage:.1%}")

    return {
        "episodic": epi_cnt,
        "semantic": sem_cnt,
        "semantic_families": sem_families,
        "genome_size": len(dna_genome.codon_list),
        "member_recall": (m_hits, m_total),
        "family_recall": (f_hits, f_total),
        "decision": (decision_hits, decision_total),
        "rejected": rejected_total,
        "coverage": coverage,
        "answerable": (ans_hits, ans_total),
        "temporal": {
            "acc": ans_hits / ans_total if ans_total else 0.0,
            "reject_quality": unans_rejected / unans_total if unans_total else 0.0,
            "n_answerable": ans_total,
            "n_unanswerable": unans_total,
        },
        "temporal_report": temporal_report,
        "train_report": {
            "loss_recon": train_report["loss_recon"],
            "sim_member": train_report["sim_member"],
            "sim_family": train_report["sim_family"],
            "sim_diff": train_report["sim_diff"],
        },
    }


def main(argv=None) -> Dict:
    # 兼容中文 Windows GBK 控制台：输出统一 UTF-8，避免编码崩溃
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="DNA 启发的硅基 Codon 记忆系统 Demo（时序回忆任务）")
    parser.add_argument("steps", nargs="?", type=int, default=None,
                        help="tick 数（默认取配置 total_steps）")
    parser.add_argument("--config", type=str, default=None,
                        help="JSON 配置文件路径")
    parser.add_argument("--seed", type=int, default=None, help="Demo 观测序列种子")
    parser.add_argument("--lag", type=int, default=None, help="时序回忆滞后（tick）")
    args = parser.parse_args(argv)

    cfg = Config.from_json(args.config) if args.config else Config()
    if args.steps is not None:
        cfg.total_steps = args.steps
    if args.seed is not None:
        cfg.seed = args.seed
    if args.lag is not None:
        cfg.recall_lag = args.lag
    if cfg.total_steps >= 500:
        cfg.print_every = 50
        cfg.verbose = False
    return asyncio.run(run_demo(cfg))


if __name__ == "__main__":
    main()
