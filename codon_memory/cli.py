"""统一命令行入口：python -m codon_memory [demo|agent|memory|doctor|version]。

安装后也可直接运行：codon-memory [demo|agent|memory|doctor]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Optional

from . import __version__

DESC = ("Codon 记忆系统：时序回忆通道 + 记忆生命周期治理的记忆中间件。"
        "命令：remember（记住一条事实）/ recall（按语义召回）/ demo / agent / "
        "memory / doctor。")

CANONICAL_DB = Path(os.environ.get("CODON_MEMORY_DB",
                                   r"E:\Python项目\data\memory.db"))


def _cli_embedder():
    """记忆 CLI 嵌入后端：CODON_MEMORY_EMBED=api 用在线 API，否则本地 Ollama bge-m3。
    注意：嵌入器与记忆库绑定——换后端必须先跑 migrate-embedder 重建向量。"""
    backend = os.environ.get("CODON_MEMORY_EMBED", "ollama").lower()
    if backend == "api":
        from .api_client import ApiEmbedder
        model = os.environ.get("LLM_EMBED_MODEL", "BAAI/bge-m3")
        return ApiEmbedder(model=model)
    try:
        from .data_real import OllamaEmbedder
        return OllamaEmbedder(model_name="bge-m3")
    except Exception:
        from .interface import HashEmbedder
        return HashEmbedder()


def _open_store(readonly: bool = False):
    from .local_store import LocalMemoryStore
    CANONICAL_DB.parent.mkdir(parents=True, exist_ok=True)
    return LocalMemoryStore(CANONICAL_DB, embedder=_cli_embedder(),
                            readonly=readonly)


def _cmd_remember(args) -> int:
    text = " ".join(args.text)
    if not text.strip():
        print("用法：codon-memory remember <要记住的内容>")
        return 2
    try:
        store = _open_store(readonly=False)
        mid = store.remember(text, source="user")
        print(f"已记住 [{mid}]: {text}")
        store.close()
        return 0
    except Exception as e:
        print(f"记住失败：{e}")
        print("提示：请在 E:\\Python项目 目录下运行本命令（该目录已受信任），"
              "或在 Codex 中把 E:\\Python项目 加入允许写入的目录。")
        return 1


def _cmd_recall(args) -> int:
    query = " ".join(args.text)
    if not query.strip():
        print("用法：codon-memory recall <查询> [--top N]")
        return 2
    try:
        store = _open_store(readonly=True)   # 只读：任意目录可查，不写 E:\
        hits = store.recall(query, top_k=args.top)
    except Exception:
        print("（记忆中暂无相关内容）")
        return 0
    if not hits:
        print("（记忆中暂无相关内容）")
    for h in hits:
        print(f"[{h.timestamp}] {h.text}")
    store.close()
    return 0


def _cmd_migrate(args) -> int:
    """切换嵌入后端：读旧库文本 → 备份旧库 → 用新嵌入器重建规范库。"""
    if not CANONICAL_DB.exists():
        print("规范库不存在，无需迁移。")
        return 0
    try:
        old = sqlite3.connect(f"file:{str(CANONICAL_DB).replace(chr(92), '/')}"
                              "?mode=ro", uri=True)
        texts = old.execute(
            "SELECT text, source FROM memories WHERE memory_type='episodic' "
            "ORDER BY timestamp").fetchall()
        has_facts = old.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='facts'"
            ).fetchone() is not None
        fact_rows = []
        if has_facts:
            fact_rows = old.execute(
                "SELECT fact_id, subject, predicate, object, confidence, "
                "mentions, first_tick, last_tick, source_turn, status, "
                "conflict_with, qualifier FROM facts").fetchall()
        old.close()
    except Exception as e:
        print(f"读取旧库失败：{e}")
        return 1

    backup = CANONICAL_DB.with_name(
        f"memory.db.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(CANONICAL_DB, backup)
    for suffix in ("-wal", "-shm"):
        p = Path(str(CANONICAL_DB) + suffix)
        if p.exists():
            shutil.copy2(p, Path(str(backup) + suffix))
    try:
        os.remove(CANONICAL_DB)
    except FileNotFoundError:
        pass

    from .local_store import LocalMemoryStore
    from .facts import SemanticFactStore
    store = LocalMemoryStore(CANONICAL_DB, embedder=_cli_embedder())
    for text, source in texts:
        store.remember(text, source=source or "user")
    store.close()
    if fact_rows:
        fs = SemanticFactStore(CANONICAL_DB, embedder=_cli_embedder())
        fs.close()
        conn = sqlite3.connect(CANONICAL_DB)
        conn.executemany(
            "INSERT OR REPLACE INTO facts (fact_id, subject, predicate, "
            "object, confidence, mentions, first_tick, last_tick, source_turn, "
            "status, conflict_with, qualifier) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", fact_rows)
        conn.commit()
        conn.close()
    print(f"迁移完成：{len(texts)} 条记忆、{len(fact_rows)} 条事实重建于 "
          f"{CANONICAL_DB}")
    print(f"旧库已备份：{backup}")
    return 0


def _doctor() -> int:
    """环境健康检查：核心依赖必须，其余可降级。"""
    checks = []

    def check(name, ok, detail="", mandatory=False):
        checks.append((name, ok, detail, mandatory))

    check("python", sys.version_info >= (3, 10), sys.version.split()[0], True)
    try:
        import torch
        check("torch", True, torch.__version__, True)
    except Exception as e:
        check("torch", False, str(e), True)
    try:
        import sklearn
        check("scikit-learn", True, sklearn.__version__, True)
    except Exception as e:
        check("scikit-learn", False, str(e), True)
    try:
        import faiss
        check("faiss", True, faiss.__version__)
    except Exception:
        check("faiss", False, "可选：pip install faiss-cpu（无则自动降级暴力检索）")
    try:
        import sentence_transformers
        check("sentence-transformers", True,
              sentence_transformers.__version__)
    except Exception:
        check("sentence-transformers", False,
              "可选：pip install sentence-transformers（MiniLM 嵌入）")
    try:
        import json
        import urllib.request
        with urllib.request.urlopen("http://localhost:11434/api/tags",
                                    timeout=3) as r:
            models = [m["name"] for m in
                      json.loads(r.read().decode()).get("models", [])]
        check("ollama", True, ", ".join(models[:6]))
    except Exception:
        check("ollama", False, "本地 Ollama 未运行（可选，嵌入/生成用）")
    import os
    has_key = bool(os.environ.get("LLM_API_KEY"))
    check("LLM_API_KEY", has_key,
          "已设置" if has_key else "未设置（可选，在线生成需要）")

    for name, ok, detail, _ in checks:
        print(f"[{'✓' if ok else '✗'}] {name:<20} {detail}")
    mandatory_bad = sum(1 for _, ok, _, md in checks if md and not ok)
    ok_n = sum(1 for _, ok, _, _ in checks if ok)
    print(f"\n{ok_n}/{len(checks)} 项就绪；核心依赖（python/torch/"
          "scikit-learn）"
          + ("缺失，请先安装" if mandatory_bad else "全部就绪，其余为可选增强"))
    return 1 if mandatory_bad else 0


def main(argv: Optional[list] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="codon-memory", description=DESC)
    parser.add_argument("--version", action="version",
                        version=f"codon-memory {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="命令")
    p_rem = sub.add_parser("remember", help="记住一条事实（写入规范记忆库）")
    p_rem.add_argument("text", nargs="+", help="要记住的内容")
    p_rec = sub.add_parser("recall", help="按语义召回记忆")
    p_rec.add_argument("text", nargs="+", help="查询内容")
    p_rec.add_argument("--top", type=int, default=5)
    sub.add_parser("migrate-embedder",
                   help="切换嵌入后端后重建规范库（自动备份旧库）")
    sub.add_parser("demo", help="合成时序回忆 Demo")
    sub.add_parser("agent", help="多会话记忆 Agent 演示（跨会话记忆）")
    sub.add_parser("memory", help="本地记忆库遗忘/固化演示")
    sub.add_parser("doctor", help="环境健康检查")
    args, rest = parser.parse_known_args(argv)
    cmd = args.command or "demo"
    if cmd == "doctor":
        return _doctor()
    if cmd == "remember":
        return _cmd_remember(args)
    if cmd == "recall":
        return _cmd_recall(args)
    if cmd == "migrate-embedder":
        return _cmd_migrate(args)
    if cmd == "agent":
        from .agent import main as m
    elif cmd == "memory":
        from .local_store import main as m
    else:
        from .demo import main as m
    m(rest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
