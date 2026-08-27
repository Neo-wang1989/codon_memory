"""本地记忆库（SQLite）测试：写入/检索/时序/遗忘淘汰/家族均衡/持久化。"""

from pathlib import Path

from codon_memory.interface import HashEmbedder
from codon_memory.local_store import LocalMemoryStore, MemoryLimits


def test_remember_stats_and_recall(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=16) as s:
        s.remember("python 列表推导式")
        s.remember("周末去杭州爬山")
        assert s.stats()["size"] == 2
        hits = s.recall("python 算法", top_k=2)
        assert hits and "列表推导" in hits[0].text


def test_recall_recent_gate_and_order(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=16) as s:
        s.remember("第一句")
        s.remember("第二句")
        assert s.recall_recent(0).text == "第二句"
        assert s.recall_recent(1).text == "第一句"
        assert s.recall_recent(5) is None
        assert [h.text for h in s.recent(2)] == ["第二句", "第一句"]


def test_forgetting_capacity_never_exceeded(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=5) as s:
        for i in range(30):
            s.remember(f"记忆{i}")
        assert s.stats()["size"] <= 5
        # 最旧记忆已被淘汰 → 显式门控返回 None
        assert s.recall_recent(29) is None
        assert s.recall_recent(0) is not None


def test_family_balanced_eviction(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=20,
                          min_per_family=2, max_per_family=8) as s:
        for i in range(60):
            s.remember(f"fam{i % 4} 记忆{i}", meta={"family": i % 4})
        assert s.stats()["size"] <= 20
        from collections import Counter
        counts = Counter()
        for h in s.recent(100):
            counts[h.meta["family"]] += 1
        for f in range(4):
            assert counts.get(f, 0) <= 8
            assert counts.get(f, 0) >= 2


def test_persistence_across_reopen(tmp_path):
    path = tmp_path / "m.db"
    s = LocalMemoryStore(path, max_size=16)
    s.remember("持久化内容")
    s.remember("第二条")
    s.close()
    s2 = LocalMemoryStore(path, max_size=16)
    assert s2.stats()["size"] == 2
    assert s2.recall_recent(0).text == "第二条"
    assert s2.recall("持久化", top_k=1)[0].text == "持久化内容"
    # tick 继续递增，不覆盖旧时间戳
    s2.remember("第三条")
    assert s2.recall_recent(1).text == "第二条"
    s2.close()


def test_consolidate_creates_semantic(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=32) as s:
        for i in range(4):
            s.remember(f"family2 内容{i}", meta={"family": 2})
        res = s.consolidate()
        assert res["semantic_created"] == 1
        sems = [h for h in s.recent(10) if h.meta["memory_type"] == "semantic"]
        assert len(sems) == 1
        # 语义原型是固化的永久记忆
        assert s.stats()["permanent"] >= 1
        # 去重：再巩固不会重复生成
        assert s.consolidate()["semantic_created"] == 0


def test_access_promotion_to_permanent(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=32,
                          promote_threshold=3) as s:
        s.remember("重要知识: 用户喜欢钓鱼")
        s.remember("无关内容甲")
        for _ in range(3):
            s.recall("钓鱼", top_k=1)
        assert s.stats()["permanent"] >= 1


def test_permanent_survives_eviction(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=4,
                          promote_threshold=2) as s:
        s.remember("永久记忆")
        for _ in range(2):
            s.recall("永久", top_k=1)
        assert s.stats()["permanent"] == 1
        for i in range(20):
            s.remember(f"临时{i}")
        assert s.stats()["size"] <= 4
        hits = s.recall("永久", top_k=1)
        assert hits and hits[0].text == "永久记忆"


def test_permanent_cap(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=100,
                          promote_threshold=2, max_permanent=3) as s:
        for i in range(10):
            s.remember(f"记忆{i}")
            for _ in range(2):
                s.recall(f"记忆{i}", top_k=1)
        assert s.stats()["permanent"] <= 3


def test_forget_removes_permanent(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=16,
                          promote_threshold=2) as s:
        mid = s.remember("要删除的永久")
        for _ in range(2):
            s.recall("永久", top_k=1)
        assert s.stats()["permanent"] >= 1
        assert s.forget(mid) is True
        assert s.stats()["size"] == 0


def test_frequent_access_survives_longer(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=3,
                          promote_threshold=100) as s:
        s.remember("被频繁使用")
        for _ in range(10):
            s.recall("频繁使用", top_k=1)
        for i in range(20):
            s.remember(f"新内容{i}")
        hits = s.recall("频繁使用", top_k=1)
        assert hits and hits[0].text == "被频繁使用"


def test_limits_json_roundtrip(tmp_path):
    limits = MemoryLimits(max_size=2048, max_permanent=50,
                          promote_threshold=7)
    path = tmp_path / "limits.json"
    limits.to_json(path)
    loaded = MemoryLimits.from_json(path)
    assert loaded == limits


def test_legacy_kwargs_still_work(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=16,
                          max_per_family=4) as s:
        assert s.limits.max_size == 16
        assert s.limits.max_per_family == 4


def test_set_limits_lower_capacity_evicts_immediately(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=20) as s:
        for i in range(20):
            s.remember(f"记忆{i}")
        assert s.stats()["size"] == 20
        s.set_limits(max_size=5)          # 下调 → 立即淘汰
        assert s.stats()["size"] <= 5


def test_set_limits_raise_capacity(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=5) as s:
        for i in range(8):
            s.remember(f"记忆{i}")
        assert s.stats()["size"] == 5
        s.set_limits(max_size=20)         # 硬件升级：扩容
        for i in range(8, 15):
            s.remember(f"记忆{i}")
        assert s.stats()["size"] == 12    # 5 + 7 条新记忆


def test_set_limits_lower_max_permanent_demotes(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=100,
                          promote_threshold=2, max_permanent=10) as s:
        for i in range(6):
            s.remember(f"记忆{i}")
            for _ in range(2):
                s.recall(f"记忆{i}", top_k=1)
        assert s.stats()["permanent"] >= 3
        s.set_limits(max_permanent=1)     # 下调永久上限 → 立即降级
        assert s.stats()["permanent"] <= 1


def test_set_limits_unknown_key_raises(tmp_path):
    with LocalMemoryStore(tmp_path / "m.db", max_size=8) as s:
        try:
            s.set_limits(not_a_limit=1)
            raise AssertionError("应抛出 KeyError")
        except KeyError:
            pass


def test_default_store_path_resolution():
    from codon_memory.local_store import PROJECT_ROOT, _resolve_store_path
    assert _resolve_store_path(None) == PROJECT_ROOT / "data" / "memory.db"
    assert _resolve_store_path("data/memory.db") == PROJECT_ROOT / "data" / "memory.db"
    assert _resolve_store_path(Path("x/m.db")) == PROJECT_ROOT / "x" / "m.db"


def test_limits_store_path_override(tmp_path):
    target = tmp_path / "cfg.db"
    limits = MemoryLimits(max_size=8, store_path=str(target))
    with LocalMemoryStore(limits=limits) as s:
        assert Path(s.path) == target
        s.remember("配置路径的内容")


def test_embedder_archived_and_mismatch_detected(tmp_path):
    path = tmp_path / "m.db"
    s = LocalMemoryStore(path, embedder=HashEmbedder(dim=64))
    s.remember("内容")
    s.close()
    # 同嵌入器重开 OK
    LocalMemoryStore(path, embedder=HashEmbedder(dim=64)).close()
    # 不同嵌入器且库非空 → 拒绝打开
    try:
        LocalMemoryStore(path, embedder=HashEmbedder(dim=128))
        raise AssertionError("应拒绝嵌入器不匹配")
    except ValueError:
        pass
    # 空库允许任意嵌入器（写入时会重新归档）
    empty = tmp_path / "empty.db"
    LocalMemoryStore(empty, embedder=HashEmbedder(dim=64)).close()
    LocalMemoryStore(empty, embedder=HashEmbedder(dim=128)).close()


def test_readonly_mode_recalls_without_writes(tmp_path):
    import pytest
    from codon_memory.interface import HashEmbedder
    from codon_memory.local_store import LocalMemoryStore, MemoryLimits
    emb = HashEmbedder(dim=256)
    db = tmp_path / "ro.db"
    w = LocalMemoryStore(db, embedder=emb, limits=MemoryLimits(max_size=16))
    w.remember("用户住在上海", source="user")
    w.close()

    ro = LocalMemoryStore(db, embedder=emb, readonly=True)
    hits = ro.recall("住在哪里", top_k=3)
    assert any("上海" in h.text for h in hits)
    with pytest.raises(RuntimeError, match="只读"):
        ro.remember("不许写")
    with pytest.raises(RuntimeError, match="只读"):
        ro.promote(hits[0].memory_id)
    ro.close()
