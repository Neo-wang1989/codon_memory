"""基线评估测试：小配置下验证四类基线结果健全。"""

from codon_memory.baseline import run_baselines
from codon_memory.config import Config


def test_baselines_tiny():
    cfg = Config(
        input_dim=16,
        num_families=4,
        members_per_family=2,
        codon_dim=8,
        encoder_hidden=16,
        backbone_hidden=8,
        train_steps=20,
        train_batch=16,
        backbone_steps=10,
        backbone_max_mem=8,
        max_work_mem=4,
        max_genome_size=16,
        total_steps=5,
        print_every=1000,
        verbose=False,
        seed=1,
    )
    res = run_baselines(cfg, n_queries=30, seed=7, verbose=False)

    # 随机基线应接近理论值 1/4
    assert abs(res["random"] - 0.25) < 0.35
    # 各准确率/覆盖率都在合法区间
    for key in ("memory", "nearest_neighbor"):
        assert 0.0 <= res[key]["acc"] <= 1.0
        assert 0.0 <= res[key]["coverage"] <= 1.0
        assert 0.0 <= res[key]["reject_quality"] <= 1.0
    assert 0.0 <= res["no_memory"] <= 1.0
