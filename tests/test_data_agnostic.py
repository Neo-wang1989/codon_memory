"""数据源抽象测试：非合成数据源（自定义适配器）也能训练编码器与时序读出。"""

import torch

from codon_memory.config import Config
from codon_memory.model import SimpleCodonEncoder, train_encoder
from codon_memory.temporal import TemporalRecallBackbone, train_temporal_backbone


class RandomLabelData:
    """最小真实数据代理：随机向量 + 标签，只实现数据源接口。"""
    def __init__(self, num_families=4, members_per_family=2, input_dim=16, n=200):
        self.num_families = num_families
        self.members_per_family = members_per_family
        self.input_dim = input_dim
        g = torch.Generator().manual_seed(0)
        self.emb = torch.randn(n, input_dim, generator=g)
        self.fam = torch.randint(0, num_families, (n,), generator=g)
        self.mem = torch.randint(0, members_per_family, (n,), generator=g)

    def sample_documents(self, n):
        idx = torch.randint(0, len(self.emb), (n,))
        return self.emb[idx], self.fam[idx], self.mem[idx]

    def sample_observation(self):
        obs, fam, mem = self.sample_documents(1)
        return obs[0], int(fam[0]), int(mem[0])

    def sample_pair_batch(self, batch_size, noise_std=None):
        noise_std = 0.05 if noise_std is None else noise_std
        obs, fam, mem = self.sample_documents(batch_size)
        return obs, obs + noise_std * torch.randn_like(obs), fam, mem

    def sample_related_pair(self, kind):
        f = torch.randint(0, self.num_families, (1,)).item()
        m = torch.randint(0, self.members_per_family, (1,)).item()
        if kind == "diff":
            a = self.emb[torch.randint(0, len(self.emb), (1,))[0]]
            b = self.emb[torch.randint(0, len(self.emb), (1,))[0]]
            return a, b
        m2 = m if kind == "member" else (m + 1) % self.members_per_family
        idx1 = torch.nonzero((self.fam == f) & (self.mem == m)).squeeze(1)
        idx2 = torch.nonzero((self.fam == f) & (self.mem == m2)).squeeze(1)
        return self.emb[idx1[torch.randint(0, len(idx1), (1,))[0]]], \
               self.emb[idx2[torch.randint(0, len(idx2), (1,))[0]]]


def test_train_encoder_with_custom_data_source():
    cfg = Config(input_dim=16, num_families=4, members_per_family=2, codon_dim=8,
                 encoder_hidden=16, backbone_hidden=8, train_steps=20, train_batch=16,
                 backbone_steps=10, backbone_max_mem=8, max_work_mem=4,
                 max_genome_size=16, total_steps=5, print_every=1000, verbose=False,
                 seed=1)
    data = RandomLabelData(num_families=4, members_per_family=2, input_dim=16)
    enc = SimpleCodonEncoder(cfg.input_dim, cfg.codon_dim, cfg.encoder_hidden)
    report = train_encoder(enc, cfg, data=data)
    assert report["data"] is data
    assert report["family_vecs"] is None
    assert 0.0 <= report["sim_family"] <= 1.0

    enc.eval()
    bb = TemporalRecallBackbone(codon_dim=cfg.codon_dim, out_dim=cfg.num_families,
                                hidden_dim=cfg.backbone_hidden, max_mem=cfg.max_work_mem)
    rep = train_temporal_backbone(bb, enc, data, cfg)
    assert 0.0 <= rep["acc"] <= 1.0
    assert 0.0 <= rep["reject_quality"] <= 1.0
