"""里程碑 1：半真实数据评估 —— 20 Newsgroups 文本上跑时序回忆任务。

真实文本（TF-IDF + SVD）+ 借用标签（类别=家族，类别内聚类=成员），
复用完整管线，看真实分布下记忆系统相对基线的表现。

用法：python -m codon_memory.real_eval [--queries 300] [--train-steps 3000]
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict

from .config import Config
from .data_real import RealNewsgroupData
from .temporal import run_temporal_evaluation


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="半真实数据（20 Newsgroups）时序回忆评估")
    parser.add_argument("--queries", type=int, default=300, help="评估查询数")
    parser.add_argument("--train-steps", type=int, default=6000, help="编码器训练步数")
    parser.add_argument("--backbone-steps", type=int, default=6000, help="时序读出训练步数")
    parser.add_argument("--family-weight", type=float, default=8.0, help="家族对齐损失权重")
    parser.add_argument("--temperature", type=float, default=0.2, help="InfoNCE 温度")
    parser.add_argument("--cache", type=str, default="data", help="预处理缓存目录")
    parser.add_argument("--archive", type=str, default="data",
                        help="本地 20news-bydate 归档目录（含 train/test 子目录）")
    parser.add_argument("--embed", type=str, default="tfidf",
                        choices=["tfidf", "llm", "ollama", "api"],
                        help="文本嵌入方式：tfidf/llm/ollama/api(在线)")
    parser.add_argument("--embed-model", type=str, default="bge-m3",
                        help="Ollama 嵌入模型名（默认 bge-m3）")
    args = parser.parse_args(argv)

    cfg = Config(
        input_dim=256,
        num_families=20,
        members_per_family=4,
        train_steps=args.train_steps,
        backbone_steps=args.backbone_steps,
        family_align_weight=args.family_weight,
        temperature=args.temperature,
        print_every=400,
        verbose=False,
    )
    if args.embed == "llm":
        from .data_real import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()
        cfg.input_dim = embedder.dim
        data = RealNewsgroupData(members_per_family=cfg.members_per_family,
                                 cache_dir=args.cache, archive_dir=args.archive,
                                 embedder=embedder)
    elif args.embed == "ollama":
        from .data_real import OllamaEmbedder
        embedder = OllamaEmbedder(model_name=args.embed_model)
        cfg.input_dim = embedder.dim
        data = RealNewsgroupData(members_per_family=cfg.members_per_family,
                                 cache_dir=args.cache, archive_dir=args.archive,
                                 embedder=embedder)
    elif args.embed == "api":
        from .api_client import ApiEmbedder
        embedder = ApiEmbedder(model=args.embed_model)
        cfg.input_dim = embedder.dim
        data = RealNewsgroupData(members_per_family=cfg.members_per_family,
                                 cache_dir=args.cache, archive_dir=args.archive,
                                 embedder=embedder)
    else:
        data = RealNewsgroupData(input_dim=cfg.input_dim,
                                 members_per_family=cfg.members_per_family,
                                 cache_dir=args.cache, archive_dir=args.archive)
    print(f"真实数据就绪: {len(data.emb)} 篇文档, {data.num_families} 个类别(家族), "
          f"每类 {data.members_per_family} 个聚类(成员), 嵌入维度 {data.input_dim}\n")
    return run_temporal_evaluation(cfg, data=data, n_queries=args.queries)


if __name__ == "__main__":
    main()
