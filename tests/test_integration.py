"""端到端集成测试：小配置快速冒烟，验证主循环可运行且指标健全。"""

import asyncio

from codon_memory.config import Config
from codon_memory.demo import run_demo


def test_demo_tiny_run():
    cfg = Config(
        input_dim=32,
        num_families=4,
        members_per_family=2,
        codon_dim=16,
        encoder_hidden=32,
        backbone_hidden=16,
        train_steps=30,
        train_batch=16,
        backbone_steps=20,
        backbone_max_mem=12,
        max_work_mem=4,
        max_genome_size=16,
        total_steps=10,
        print_every=1000,
        verbose=False,
        seed=7,
    )
    metrics = asyncio.run(run_demo(cfg))
    assert metrics["genome_size"] <= cfg.max_genome_size
    assert metrics["episodic"] + metrics["semantic"] == metrics["genome_size"]
    assert metrics["semantic"] >= 0
    mr_hits, mr_total = metrics["member_recall"]
    assert mr_hits <= mr_total
    fr_hits, fr_total = metrics["family_recall"]
    assert fr_hits <= fr_total
    dh, dt = metrics["decision"]
    assert dh <= dt
    assert 0.0 <= metrics["coverage"] <= 1.0
