"""文本接口测试：写入/内容检索/时序回忆/淘汰/持久化。"""

import torch

from codon_memory.interface import CodonMemory, HashEmbedder


def test_hash_embedder_deterministic_dim():
    emb = HashEmbedder(dim=256)
    a = emb.embed(["python list comprehension"])
    b = emb.embed(["python list comprehension"])
    assert a.shape == (1, 256)
    assert torch.allclose(a, b)
    assert abs(a.norm().item() - 1.0) < 1e-5


def test_remember_and_stats():
    mem = CodonMemory(max_size=16)
    mid = mem.remember("用户住在上海")
    assert mid == "mem_1"
    assert mem.stats()["size"] == 1
    assert mem.stats()["total_remembered"] == 1


def test_recall_finds_related_text():
    mem = CodonMemory(max_size=16)
    mem.remember("python 列表推导式")
    mem.remember("周末去杭州爬山")
    hits = mem.recall("python 算法", top_k=2)
    assert hits and "列表推导" in hits[0].text


def test_recall_recent_exact_and_gate():
    mem = CodonMemory(max_size=16)
    mem.remember("第一句")
    mem.remember("第二句")
    hit0 = mem.recall_recent(0)      # 刚存的那条
    assert hit0 is not None and hit0.text == "第二句"
    hit1 = mem.recall_recent(1)      # 上一条
    assert hit1 is not None and hit1.text == "第一句"
    assert mem.recall_recent(2) is None   # 时间戳 0 从未存在
    assert mem.recall_recent(5) is None   # 从未存在


def test_recent_orders_newest_first():
    mem = CodonMemory(max_size=16)
    for t in ("a", "b", "c"):
        mem.remember(t)
    texts = [h.text for h in mem.recent(3)]
    assert texts == ["c", "b", "a"]


def test_eviction_oldest_first_and_recall_gate():
    mem = CodonMemory(max_size=3)
    for t in ("m1", "m2", "m3", "m4", "m5"):
        mem.remember(t)
    assert mem.stats()["size"] <= 3
    assert mem.recall_recent(0).text == "m5"
    assert mem.recall_recent(1).text == "m4"
    # 最旧记忆 m1（时间戳 1）已被淘汰 → 显式门控返回 None
    assert mem.recall_recent(4) is None


def test_save_load_roundtrip(tmp_path):
    mem = CodonMemory(max_size=16)
    mem.remember("保存前的内容")
    mem.remember("第二句")
    path = tmp_path / "mem.pt"
    mem.save(path)
    loaded = CodonMemory.load(path)
    assert loaded.stats()["size"] == 2
    assert loaded.recall_recent(0).text == "第二句"
    assert loaded.recall("保存前", top_k=1)[0].text == "保存前的内容"
