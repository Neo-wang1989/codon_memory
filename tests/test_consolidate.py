"""记忆巩固单元测试：重组前置条件、家族级去重、冲突标记。"""

import torch

from codon_memory.memory import (Codon, VirtualDNAGenome, dna_repair,
                                 recombinase)


def make_episodic(family=0, ts=0, conf=0.9):
    d = 8
    return Codon(
        main_vec=torch.randn(d), comp_vec=torch.randn(d),
        meta={"memory_type": "episodic", "timestamp": ts, "confidence": conf,
              "age": 0, "conflict_flag": False, "source": "sensor",
              "priority": 0.5, "family": family, "member": ts % 2},
    )


def test_recombinase_requires_three_episodic():
    g = VirtualDNAGenome(max_size=32, verbose=False)
    for ts in range(2):
        g.append_codon(make_episodic(family=0, ts=ts))
    assert recombinase(g, current_tick=2) is None


def test_recombinase_creates_family_level_semantic():
    g = VirtualDNAGenome(max_size=32, verbose=False)
    for ts in range(3):
        g.append_codon(make_episodic(family=2, ts=ts))
    cod = recombinase(g, current_tick=3)
    assert cod is not None
    assert cod.meta["memory_type"] == "semantic"
    assert cod.meta["family"] == 2
    assert cod.meta["member"] is None
    assert cod.meta["timestamp"] == 3


def test_recombinase_dedup_per_family():
    g = VirtualDNAGenome(max_size=32, verbose=False)
    for ts in range(3):
        g.append_codon(make_episodic(family=2, ts=ts))
    cod = recombinase(g, current_tick=3)
    assert cod is not None
    g.append_codon(cod)
    # 同家族已有语义记忆 → 不再重复生成
    for ts in range(4, 8):
        g.append_codon(make_episodic(family=2, ts=ts))
    assert recombinase(g, current_tick=8) is None


def test_dna_repair_flags_conflict():
    g = VirtualDNAGenome(max_size=32, verbose=False)
    e1 = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
    e2 = torch.tensor([0, 1.0, 0, 0, 0, 0, 0, 0])
    c1 = make_episodic(family=0, ts=0)
    c2 = make_episodic(family=1, ts=1)
    c1.main_vec = e1
    c1.comp_vec = e2          # main_1 · comp_2 = 1.0 > 0.7 → 冲突
    c2.main_vec = e2
    c2.comp_vec = e1
    g.append_codon(c1)
    g.append_codon(c2)
    dna_repair(g, current_tick=2)
    assert c1.meta["conflict_flag"] is True
    assert c2.meta["conflict_flag"] is True


def test_dna_repair_updates_age():
    g = VirtualDNAGenome(max_size=32, verbose=False)
    c = make_episodic(family=0, ts=3)
    g.append_codon(c)
    dna_repair(g, current_tick=10)
    assert c.meta["age"] == 7
