"""统一命令行入口：python -m codon_memory [demo|agent|memory|doctor|version]。

安装后也可直接运行：codon-memory [demo|agent|memory|doctor]
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from . import __version__

DESC = ("Codon 记忆系统：时序回忆通道 + 记忆生命周期治理的记忆中间件。"
        "命令：demo（合成时序回忆）/ agent（多会话记忆 Agent）/"
        "memory（本地记忆库治理演示）/ doctor（环境健康检查）。")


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
    sub.add_parser("demo", help="合成时序回忆 Demo")
    sub.add_parser("agent", help="多会话记忆 Agent 演示（跨会话记忆）")
    sub.add_parser("memory", help="本地记忆库遗忘/固化演示")
    sub.add_parser("doctor", help="环境健康检查")
    args, rest = parser.parse_known_args(argv)
    cmd = args.command or "demo"
    if cmd == "doctor":
        return _doctor()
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
