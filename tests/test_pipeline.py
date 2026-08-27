"""管线单元测试：转录自匹配排除、证据计算、拒绝决策。"""

import torch

from codon_memory.memory import Codon, VirtualDNAGenome
from codon_memory.data import mask_observation
from codon_memory.pipeline import (compute_evidence, decide_with_rejection,
                                   transcription)


def make_codon(ts=0, conf=0.9, main=None, family=0):
    d = 8
    main = main if main is not None else torch.randn(d)
    return Codon(
        main_vec=main, comp_vec=torch.randn(d),
        meta={"memory_type": "episodic", "timestamp": ts, "confidence": conf,
              "age": 0, "conflict_flag": False, "source": "sensor",
              "priority": 0.5, "family": family, "member": 0},
    )


def test_transcription_excludes_current_tick():
    g = VirtualDNAGenome(max_size=32, verbose=False)
    q = torch.randn(8)
    for ts in range(4):
        g.append_codon(make_codon(ts=ts))
    tr = transcription(g, q, max_work_memory_size=8, current_tick=3)
    assert all(c.meta["timestamp"] != 3 for c in tr)
    assert len(tr) == 3


def test_compute_evidence_weighted_sum():
    q = torch.randn(8)
    q = q / q.norm()
    # 正交基 r
    r = torch.randn(8)
    r = r - (r @ q) * q
    r = r / r.norm()
    c1 = make_codon(main=q.clone())                 # sim=1.0 -> 贡献 0.75
    c2 = make_codon(main=(-q).clone())              # sim=-1.0 -> 贡献 0
    c3 = make_codon(main=0.3 * q + 0.9539 * r)      # sim=0.3 -> 贡献 0.05
    evidence = compute_evidence(q, [c1, c2, c3], sim_threshold=0.25)
    assert abs(evidence - 0.80) < 1e-3


def test_compute_evidence_empty():
    q = torch.randn(8)
    assert compute_evidence(q, []) == 0.0


class FakeBackbone:
    def __call__(self, wm, q):
        return torch.tensor([-1.0, -1.0, 5.0])   # argmax = 2


def test_decide_rejects_low_evidence():
    assert decide_with_rejection(FakeBackbone(), torch.zeros(4), torch.zeros(4),
                                 0.05, min_support=0.10) is None


def test_decide_accepts_enough_evidence():
    assert decide_with_rejection(FakeBackbone(), torch.zeros(4), torch.zeros(4),
                                 0.20, min_support=0.10) == 2


def test_mask_observation_ratio():
    obs = torch.ones(1000)
    masked = mask_observation(obs, 0.5)
    kept = (masked > 0).sum().item()
    assert 400 <= kept <= 600          # 约 50% 维度保留
    assert masked.max() <= 1.0          # 其余置零


def test_mask_observation_zero_ratio_unchanged():
    obs = torch.randn(64)
    assert torch.equal(mask_observation(obs, 0.0), obs)
