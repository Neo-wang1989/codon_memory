"""记忆库单元测试：容量、均衡淘汰、检索排除、append-only 不变量。"""

import torch

from codon_memory.memory import Codon, VirtualDNAGenome


def make_codon(family=0, member=0, conf=0.9, ts=0, priority=0.5,
               memory_type="episodic", main=None, comp=None):
    d = 8
    main = main if main is not None else torch.randn(d)
    comp = comp if comp is not None else torch.randn(d)
    return Codon(
        main_vec=main, comp_vec=comp,
        meta={
            "memory_type": memory_type, "timestamp": ts, "confidence": conf,
            "age": 0, "conflict_flag": False, "source": "sensor",
            "priority": priority, "family": family, "member": member,
        },
    )


def test_capacity_never_exceeded():
    g = VirtualDNAGenome(max_size=16, verbose=False,
                         min_per_family=3, max_per_family=4)
    for i in range(100):
        g.append_codon(make_codon(family=i % 4, ts=i))
        assert len(g.codon_list) <= 16


def test_eviction_min_per_family():
    g = VirtualDNAGenome(max_size=16, verbose=False,
                         min_per_family=3, max_per_family=4)
    for i in range(60):
        g.append_codon(make_codon(family=i % 4, ts=i))
    counts: dict = {}
    for c in g.codon_list:
        counts[c.meta["family"]] = counts.get(c.meta["family"], 0) + 1
    for f in range(4):
        assert counts.get(f, 0) >= 3


def test_eviction_max_per_family():
    g = VirtualDNAGenome(max_size=16, verbose=False,
                         min_per_family=3, max_per_family=4)
    for i in range(60):
        g.append_codon(make_codon(family=i % 4, ts=i))
    counts: dict = {}
    for c in g.codon_list:
        counts[c.meta["family"]] = counts.get(c.meta["family"], 0) + 1
    for v in counts.values():
        assert v <= 4


def test_append_only_vectors_preserved():
    """淘汰只删除记忆，绝不修改保留记忆的向量对象。"""
    g = VirtualDNAGenome(max_size=8, verbose=False,
                         min_per_family=1, max_per_family=2)
    codons = [make_codon(family=i % 2, ts=i) for i in range(20)]
    original_ids = {(id(c), id(c.main_vec), id(c.comp_vec)) for c in codons}
    for c in codons:
        g.append_codon(c)
    for c in g.codon_list:
        assert (id(c), id(c.main_vec), id(c.comp_vec)) in original_ids


def test_retrieve_topk_excludes_timestamp():
    g = VirtualDNAGenome(max_size=32, verbose=False)
    q = torch.randn(8)
    q = q / q.norm()
    for ts in range(5):
        main = q * (1.0 + ts * 0.1)
        g.append_codon(make_codon(ts=ts, main=main))
    codons, sims = g.retrieve_topk(q, top_k=5, exclude_timestamp=3)
    assert all(c.meta["timestamp"] != 3 for c in codons)
    assert len(codons) == 4
    assert sims == sorted(sims, reverse=True)


def test_retrieve_returns_empty_on_empty_genome():
    g = VirtualDNAGenome(max_size=32, verbose=False)
    codons, sims = g.retrieve_topk(torch.randn(8), top_k=5)
    assert codons == [] and sims == []
