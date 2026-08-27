"""里程碑 2：无监督层级发现评测 —— 伪标签替代人工家族标签，端到端落地。

流程：
1. 监督基线：真标签（新闻组类别）训练编码器 + 时序读出 → 时序回忆/内容基线；
2. 无监督层级发现：从文本嵌入两层级聚类（家族+成员）→ 伪标签；
3. EM 精炼：训练编码器（伪家族对齐）→ 用编码器表征重新发现层级 → 循环；
4. 最终管线：伪标签训练完整记忆系统，评估
   - 层级质量（NMI/ARI/纯度，仅诊断）；
   - 伪家族时序回忆（操作性指标）；
   - 语义迁移时序回忆（伪家族 → 多数真类别映射后的真类召回）；
   - 内容最近邻基线。

用法：python -m codon_memory.hierarchy_eval --embed tfidf --em-iters 2
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path
from typing import Dict

import torch

from .config import Config
from .data_real import RealNewsgroupData
from .hierarchy import (PseudoLabelData, discover_hierarchy,
                        hierarchy_quality, majority_map)
from .memory import Codon
from .model import SimpleCodonEncoder, train_encoder
from .temporal import (TemporalRecallBackbone, build_recall_buffer,
                       evaluate_content_nn_recall, train_temporal_backbone)

def _build_data(args) -> RealNewsgroupData:
    if args.embed == "llm":
        try:
            from .data_real import SentenceTransformerEmbedder
            embedder = SentenceTransformerEmbedder()
        except Exception:
            class _Shim:
                model_name = "all-MiniLM-L6-v2"
                dim = 384
            embedder = _Shim()   # 仅用于命中已有缓存
        return RealNewsgroupData(members_per_family=4, cache_dir=args.cache,
                                 archive_dir=args.archive, embedder=embedder)
    return RealNewsgroupData(input_dim=256, members_per_family=4,
                             cache_dir=args.cache, archive_dir=args.archive)


def _encoder_embeddings(encoder: SimpleCodonEncoder, data) -> torch.Tensor:
    encoder.eval()
    with torch.no_grad():
        out = []
        for i in range(0, len(data.emb), 1024):
            main, _ = encoder(data.emb[i:i + 1024])
            out.append(main)
        encoder.train()
        return torch.cat(out, dim=0)


def _train_encoder_on(data_p, cfg) -> SimpleCodonEncoder:
    encoder = SimpleCodonEncoder(input_dim=cfg.input_dim,
                                 codon_dim=cfg.codon_dim,
                                 hidden_dim=cfg.encoder_hidden)
    train_encoder(encoder, cfg, data=data_p)
    return encoder


def evaluate_temporal_dual(backbone, encoder, data_p, mapping,
                           cfg: Config, n_queries: int = 300,
                           seed: int = 0) -> Dict:
    """双标签时序评估：同一批样本同时给出伪家族召回与真类别（映射后）召回。"""
    torch.manual_seed(seed)
    backbone.eval()
    ans_total = ans_pseudo = ans_true = 0
    unans_total = unans_rejected = 0
    with torch.no_grad():
        for _ in range(n_queries):
            k = torch.randint(1, cfg.recall_k_max + 1, (1,)).item()
            if torch.rand(1).item() < 0.7:
                P = k + torch.randint(8, 48, (1,)).item()
                target_exists = torch.rand(1).item() >= cfg.recall_drop_prob
            else:
                P = torch.randint(1, k, (1,)).item() if k > 1 else \
                    torch.randint(1, cfg.max_work_mem + 1, (1,)).item()
                target_exists = False
            obs, fam_p, mem_p, idx = data_p.sample_documents_with_idx(P)
            all_main, _ = encoder(obs)
            codons = []
            for i in range(P):
                codons.append(Codon(
                    main_vec=all_main[i], comp_vec=torch.zeros(cfg.codon_dim),
                    meta={"memory_type": "episodic", "timestamp": i,
                          "confidence": 0.9, "age": 0,
                          "conflict_flag": False, "source": "sensor",
                          "priority": 0.5, "family": int(fam_p[i]),
                          "member": int(mem_p[i])}))
            buf, target = build_recall_buffer(
                codons, P, k, cfg.max_work_mem, cfg.codon_dim,
                drop_target=not target_exists)
            if target is None:
                unans_total += 1
                unans_rejected += 1
                continue
            pred = int(torch.argmax(backbone(buf, all_main)).item())
            ans_total += 1
            ans_pseudo += int(pred == int(fam_p[P - k]))
            true_target = int(data_p.fam_true[idx[P - k]].item())
            ans_true += int(mapping.get(pred, -1) == true_target)
    backbone.train()
    return {
        "acc_pseudo": ans_pseudo / ans_total if ans_total else 0.0,
        "acc_true": ans_true / ans_total if ans_total else 0.0,
        "reject_quality": unans_rejected / unans_total if unans_total else 0.0,
        "n_answerable": ans_total,
        "n_unanswerable": unans_total,
    }


def run_pipeline(data_p, cfg, mapping, n_queries: int) -> Dict:
    """伪标签下完整训练 + 双标签评估（伪家族 / 真类别迁移）。"""
    encoder = _train_encoder_on(data_p, cfg)
    backbone = TemporalRecallBackbone(codon_dim=cfg.codon_dim,
                                      out_dim=cfg.num_families + 1,
                                      hidden_dim=cfg.backbone_hidden,
                                      max_mem=cfg.max_work_mem)
    report = train_temporal_backbone(backbone, encoder, data_p, cfg)
    nn_acc = evaluate_content_nn_recall(encoder, data_p, cfg,
                                        n_queries=n_queries,
                                        seed=cfg.backbone_seed + 2)
    dual = evaluate_temporal_dual(backbone, encoder, data_p, mapping,
                                  cfg, n_queries=n_queries,
                                  seed=cfg.backbone_seed + 3)
    return {"temporal": report, "content_nn": nn_acc, "dual": dual}


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="里程碑 2：无监督层级发现评测")
    parser.add_argument("--embed", type=str, default="tfidf",
                        choices=["tfidf", "llm"])
    parser.add_argument("--em-iters", type=int, default=2,
                        help="EM 精炼轮数（编码器训练 + 重新发现层级）")
    parser.add_argument("--train-steps", type=int, default=6000)
    parser.add_argument("--pretrain-steps", type=int, default=6000,
                        help="对比学习预训练步数（--pretrain contrastive 时生效）")
    parser.add_argument("--pretrain-temp", type=float, default=0.2,
                        help="预训练 InfoNCE 温度（默认与训练一致 0.2）")
    parser.add_argument("--pretrain-nce-weight", type=float, default=0.3,
                        help="预训练 InfoNCE 权重（默认与训练一致 0.3）")
    parser.add_argument("--backbone-steps", type=int, default=6000)
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--cache", type=str, default="data")
    parser.add_argument("--archive", type=str, default="data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pretrain", type=str, default="none",
                        choices=["none", "contrastive"],
                        help="contrastive=先用无标签对比学习（重构+InfoNCE+正交，"
                             "家族对齐权重归零）预训练编码器，再在其表征上发现层级")
    args = parser.parse_args(argv)

    cfg = Config(input_dim=256, num_families=20, members_per_family=4,
                 train_steps=args.train_steps,
                 backbone_steps=args.backbone_steps,
                 family_align_weight=8.0, temperature=0.2,
                 print_every=400, verbose=False)
    data = _build_data(args)
    if args.embed == "llm":
        cfg.input_dim = data.input_dim
    print(f"数据就绪: {len(data.emb)} 篇, {data.num_families} 真类别(家族), "
          f"嵌入维度 {data.input_dim}, 缓存={data.emb.shape}", flush=True)

    # 1) 监督基线
    from .temporal import run_temporal_evaluation
    print("\n===== 监督基线（真标签）=====", flush=True)
    baseline = run_temporal_evaluation(cfg, data=data, n_queries=args.queries,
                                       verbose=False)
    print(f"基线: 时序回忆 acc={baseline['temporal']['acc']:.1%} "
          f"拒绝={baseline['temporal']['reject_quality']:.1%} "
          f"内容NN={baseline['content_nn']:.1%}", flush=True)

    # 2) 无监督 EM（可选：先对比学习预训练引导）
    pretrain_quality = None
    if args.pretrain == "contrastive":
        print(f"\n===== 对比学习预训练（无标签，{args.pretrain_steps} 步）=====",
              flush=True)
        pretrain_cfg = replace(cfg, family_align_weight=0.0,
                               train_steps=args.pretrain_steps,
                               temperature=args.pretrain_temp,
                               nce_weight=args.pretrain_nce_weight)
        encoder = SimpleCodonEncoder(input_dim=cfg.input_dim,
                                     codon_dim=cfg.codon_dim,
                                     hidden_dim=cfg.encoder_hidden)
        train_encoder(encoder, pretrain_cfg, data=data)
        enc_emb = _encoder_embeddings(encoder, data)
        fam, mem = discover_hierarchy(enc_emb.numpy(), cfg.num_families,
                                      cfg.members_per_family, args.seed)
        pretrain_quality = hierarchy_quality(fam, data.fam.numpy(),
                                             mem, data.mem.numpy())
        print(f"[预训练引导 0] NMI={pretrain_quality['nmi']:.3f} "
              f"纯度={pretrain_quality['purity']:.1%}", flush=True)
    else:
        fam, mem = discover_hierarchy(data.emb.numpy(), cfg.num_families,
                                      cfg.members_per_family, args.seed)
    print(f"\n===== 无监督层级发现（EM {args.em_iters} 轮）=====", flush=True)
    stages = []
    for it in range(args.em_iters + 1):
        q = hierarchy_quality(fam, data.fam.numpy(), mem, data.mem.numpy())
        stages.append({"iter": it, "quality": q})
        print(f"[层级 {it}] NMI={q['nmi']:.3f} ARI={q['ari']:.3f} "
              f"纯度={q['purity']:.1%} 成员NMI={q.get('member_nmi', 0):.3f} "
              f"族内真类一致={q.get('family_true_agreement', 0):.1%}",
              flush=True)
        if it == args.em_iters:
            break
        data_p = PseudoLabelData(data, fam, mem)
        encoder = _train_encoder_on(data_p, cfg)
        enc_emb = _encoder_embeddings(encoder, data)
        fam, mem = discover_hierarchy(enc_emb.numpy(), cfg.num_families,
                                      cfg.members_per_family, args.seed)

    # 3) 最终伪标签管线
    mapping, map_acc = majority_map(fam, data.fam.numpy())
    data_p = PseudoLabelData(data, fam, mem)
    print(f"\n===== 伪标签记忆管线（映射一致率 {map_acc:.1%}）=====", flush=True)
    pseudo_pipeline = run_pipeline(data_p, cfg, mapping, args.queries)
    t = pseudo_pipeline["temporal"]
    d = pseudo_pipeline["dual"]
    print(f"伪标签管线: 时序acc={t['acc']:.1%} 拒绝={t['reject_quality']:.1%} "
          f"内容NN={pseudo_pipeline['content_nn']:.1%}", flush=True)
    print(f"双标签评估: 伪家族召回={d['acc_pseudo']:.1%} "
          f"真类别召回(迁移)={d['acc_true']:.1%} "
          f"拒绝={d['reject_quality']:.1%}", flush=True)

    out = {
        "embed": args.embed, "em_iters": args.em_iters,
        "pretrain": args.pretrain,
        "pretrain_quality": (pretrain_quality if pretrain_quality is not None
                             else None),
        "baseline": {"temporal_acc": baseline["temporal"]["acc"],
                     "reject": baseline["temporal"]["reject_quality"],
                     "content_nn": baseline["content_nn"]},
        "stages": stages,
        "map_accuracy": map_acc,
        "unsupervised": {
            "temporal_acc_pseudo": t["acc"],
            "temporal_acc_true": d["acc_true"],
            "temporal_acc_pseudo_dual": d["acc_pseudo"],
            "reject": d["reject_quality"],
            "content_nn": pseudo_pipeline["content_nn"],
        },
    }
    save = Path(f"data/hierarchy_eval_{args.embed}_{args.pretrain}.json")
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
