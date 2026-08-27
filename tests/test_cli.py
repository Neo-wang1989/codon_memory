"""CLI 测试：嵌入后端选择 + migrate-embedder 重建。"""

from codon_memory.facts import SemanticFactStore
from codon_memory.interface import HashEmbedder
from codon_memory.local_store import LocalMemoryStore, MemoryLimits


def test_cli_embedder_backend_selection(monkeypatch):
    import codon_memory.cli as cli
    # 默认 ollama → OllamaEmbedder（本机有 ollama 时）
    monkeypatch.delenv("CODON_MEMORY_EMBED", raising=False)
    emb = cli._cli_embedder()
    assert emb.__class__.__name__ in ("OllamaEmbedder", "HashEmbedder")
    # api → ApiEmbedder（缺少 key/base 会抛 ValueError，说明走在线路径）
    monkeypatch.setenv("CODON_MEMORY_EMBED", "api")
    try:
        cli._cli_embedder()
        raise AssertionError("应因缺少 API 配置而失败或需要 key")
    except ValueError:
        pass


def test_migrate_embedder_rebuilds_and_preserves(tmp_path, monkeypatch):
    import codon_memory.cli as cli
    db = tmp_path / "memory.db"
    monkeypatch.setattr(cli, "CANONICAL_DB", db)

    old_emb = HashEmbedder(dim=64)
    s = LocalMemoryStore(db, embedder=old_emb,
                         limits=MemoryLimits(max_size=16))
    s.remember("用户住在上海", source="user")
    s.remember("用户喜欢钓鱼", source="user")
    s.close()
    fs = SemanticFactStore(db, embedder=old_emb)
    fs.upsert("用户", "喜欢", "钓鱼", tick=1)
    fs.close()

    new_emb = HashEmbedder(dim=128)
    monkeypatch.setattr(cli, "_cli_embedder", lambda: new_emb)
    rc = cli._cmd_migrate(None)
    assert rc == 0

    s2 = LocalMemoryStore(db, embedder=new_emb, readonly=True)
    hits = s2.recall("住在哪里", top_k=5)
    assert any("上海" in h.text for h in hits)
    s2.close()
    fs2 = SemanticFactStore(db, embedder=new_emb)
    assert any(f.predicate == "喜欢" and f.object == "钓鱼"
               for f in fs2.facts_about("用户"))
    fs2.close()
    # 旧库已备份
    backups = [p for p in tmp_path.glob("memory.db.bak-*")
               if not p.name.endswith(("-wal", "-shm"))]
    assert len(backups) == 1
