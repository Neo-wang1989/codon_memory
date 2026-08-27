"""时序回忆任务单元测试：缓冲构建、目标定位、REJECT 标签、训练评估健全性。"""

import torch

from codon_memory.config import Config
from codon_memory.data import SyntheticData
from codon_memory.memory import Codon
from codon_memory.model import SimpleCodonEncoder, train_encoder
from codon_memory.temporal import (TemporalRecallBackbone, _build_recall_query,
                                   build_recall_buffer, train_temporal_backbone)


def make_codon(ts, family, main=None, d=8):
    main = main if main is not None else torch.randn(d)
    return Codon(
        main_vec=main, comp_vec=torch.zeros(d),
        meta={"memory_type": "episodic", "timestamp": ts, "confidence": 0.9,
              "age": 0, "conflict_flag": False, "source": "sensor",
              "priority": 0.5, "family": family, "member": 0},
    )


def test_build_recall_buffer_orders_by_recency():
    codons = [make_codon(ts=i, family=i) for i in range(5)]
    buf, target = build_recall_buffer(codons, current_tick=5, k=2,
                                      max_mem=8, codon_dim=8)
    assert target is not None and target.meta["timestamp"] == 3
    # 第一行应为最近记忆 ts=4
    assert torch.allclose(buf[0, :8], codons[4].main_vec)


def test_build_recall_buffer_target_missing():
    codons = [make_codon(ts=i, family=i) for i in range(3)]
    buf, target = build_recall_buffer(codons, current_tick=3, k=5,
                                      max_mem=8, codon_dim=8)
    assert target is None


def test_build_recall_buffer_drop_target():
    codons = [make_codon(ts=i, family=i) for i in range(5)]
    buf, target = build_recall_buffer(codons, current_tick=5, k=2,
                                      max_mem=8, codon_dim=8, drop_target=True)
    assert target is None
    # 缓冲中不应再含 ts=3 的记忆
    assert not torch.allclose(buf[1, :8], codons[3].main_vec)


def test_recall_query_target_missing_when_dropped():
    cfg = Config(input_dim=16, num_families=4, members_per_family=2, codon_dim=8,
                 encoder_hidden=16, backbone_hidden=8, train_steps=20, train_batch=16,
                 backbone_steps=10, backbone_max_mem=8, max_work_mem=4,
                 max_genome_size=16, total_steps=5, print_every=1000, verbose=False,
                 seed=1, recall_k_max=3, recall_drop_prob=1.0)
    enc = SimpleCodonEncoder(cfg.input_dim, cfg.codon_dim, cfg.encoder_hidden)
    data = SyntheticData(cfg.input_dim, cfg.num_families,
                         cfg.members_per_family, cfg.obs_noise_std)
    buf, k, true_family, library = _build_recall_query(enc, data, cfg, P=6, drop_prob=1.0)
    assert true_family is None
    assert buf.shape == (cfg.max_work_mem, cfg.codon_dim + 2)
    assert library.shape[0] == 5   # 目标被“淘汰”，库中少一行
    assert 1 <= k <= cfg.recall_k_max


def test_temporal_tiny_training_and_eval():
    cfg = Config(input_dim=16, num_families=4, members_per_family=2, codon_dim=8,
                 encoder_hidden=16, backbone_hidden=16, train_steps=40, train_batch=16,
                 backbone_steps=40, backbone_max_mem=8, max_work_mem=4,
                 max_genome_size=16, total_steps=5, print_every=1000, verbose=False,
                 seed=2, recall_k_max=3, recall_drop_prob=0.2)
    enc = SimpleCodonEncoder(cfg.input_dim, cfg.codon_dim, cfg.encoder_hidden)
    train_encoder(enc, cfg)
    enc.eval()
    data = SyntheticData(cfg.input_dim, cfg.num_families,
                         cfg.members_per_family, cfg.obs_noise_std)
    bb = TemporalRecallBackbone(codon_dim=cfg.codon_dim,
                                out_dim=cfg.num_families,
                                hidden_dim=cfg.backbone_hidden,
                                max_mem=cfg.max_work_mem)
    report = train_temporal_backbone(bb, enc, data, cfg)
    assert 0.0 <= report["acc"] <= 1.0
    assert 0.0 <= report["reject_quality"] <= 1.0
    assert report["n_answerable"] + report["n_unanswerable"] > 0
