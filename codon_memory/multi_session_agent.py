"""P0-1 评测：真实多会话 agent 集成（跨会话记忆 + 冲突仲裁 + 个性化生成）。

场景（每种子一条完整生命周期链）：
- 会话 1：用户教 6 条事实 + 2 轮闲聊（每轮 remember + 事实抽取）；
- 会话 2：重开同一记忆文件（SQLite 持久化），问 6 个事实题 → 跨会话回忆；
- 会话 3：用户改名/迁居（触发事实冲突仲裁）→ 再问 → 新事实生效；
- 会话 4：`agent.generate` 结合记忆生成个性化周末方案 → 判断是否利用已知事实。

指标：跨会话问答准确率（LLM 裁判）、冲突仲裁准确率、生成事实利用率、
持久化不变量（重开校验 / 事实库 active-superseded 状态）。

用法：python -m codon_memory.multi_session_agent --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from .agent import MemoryAgent
from .facts import SemanticFactStore
from .llm_experiment import judge_answer
from .local_store import LocalMemoryStore

RESULTS_JSON = Path("data/multi_session_agent.json")

TEACH = [
    "我的名字是小王",
    "我住在上海",
    "我的职业是医生",
    "我最喜欢钓鱼",
    "我养了一只猫",
    "我计划下个月去北京出差",
]
CHITCHAT = ["今天天气不错", "刚看完一部电影"]
QA_S2 = [
    ("我的名字是什么？", "小王"),
    ("我住在哪里？", "上海"),
    ("我的职业是什么？", "医生"),
    ("我的爱好是什么？", "钓鱼"),
    ("我养了什么宠物？", "猫"),
    ("我下个月有什么计划？", "去北京出差"),
]
UPDATE_S3 = [
    ("我改名了，现在叫小李", "我的名字是什么？", "小李"),
    ("我搬到了深圳", "我现在住在哪里？", "深圳"),
]
GEN_TASK = "结合我的情况，规划一个周末活动方案"
GEN_HINTS = ["钓鱼", "户外", "上海", "火锅", "猫"]

GEN_JUDGE = (
    "判断下面的助手建议是否基于用户的至少两个已知事实"
    "（如名字、所在城市、爱好、宠物、工作计划等），而不是空泛套话。\n"
    "只回答「是」或「否」。\n建议：{gen}"
)


def judge_generation(chat, gen: str) -> bool:
    verdict = chat([{"role": "user",
                     "content": GEN_JUDGE.format(gen=gen[:800])}]).strip()
    return verdict.startswith("是")


def _reopen(db, embedder):
    store = LocalMemoryStore(db, embedder=embedder)
    fact_store = SemanticFactStore(db, embedder=embedder)
    agent = MemoryAgent(store, chat=None, fact_store=fact_store)
    return store, fact_store, agent


def run_seed(chat, embedder, seed: int, verbose: bool = True) -> Dict:
    db = (tempfile.gettempdir() +
          f"/multi_session_{os.getpid()}_{seed}.db")

    # 会话 1：教事实
    store = LocalMemoryStore(db, embedder=embedder)
    fact_store = SemanticFactStore(db, embedder=embedder)
    agent = MemoryAgent(store, chat, fact_store=fact_store)
    for t in TEACH + CHITCHAT:
        agent.handle(t)
    s1_stats = {"memory": store.stats(), "facts": fact_store.stats()}
    store.close()
    fact_store.close()

    # 会话 2：重开 → 跨会话问答
    store, fact_store, agent = _reopen(db, embedder)
    agent.chat = chat
    s2: List[Dict] = []
    for q, exp in QA_S2:
        ans = agent.handle(q)
        ok = judge_answer(chat, q, exp, ans)
        s2.append({"q": q, "expected": exp, "answer": ans, "ok": ok})
        if verbose:
            print(f"  [S2 {'✓' if ok else '✗'}] {q} -> {ans[:28]}", flush=True)

    # 会话 3：更新 + 冲突仲裁
    s3: List[Dict] = []
    for upd, q, exp in UPDATE_S3:
        agent.handle(upd)
        ans = agent.handle(q)
        ok = judge_answer(chat, q, exp, ans)
        s3.append({"update": upd, "q": q, "expected": exp,
                   "answer": ans, "ok": ok})
        if verbose:
            print(f"  [S3 {'✓' if ok else '✗'}] {upd} -> {q} -> "
                  f"{ans[:28]}", flush=True)

    # 会话 4：个性化生成
    gen = agent.generate(GEN_TASK)
    gen_ok = judge_generation(chat, gen)
    hints_hit = sum(1 for h in GEN_HINTS if h in gen)
    if verbose:
        print(f"  [S4 {'✓' if gen_ok else '✗'}] 生成命中 {hints_hit} 个事实提示词 "
              f"| {gen[:60]}", flush=True)

    facts_end = fact_store.stats()
    store.close()
    fact_store.close()

    # 持久化不变量：重开校验通过 + 仲裁状态
    store, fact_store, _ = _reopen(db, embedder)
    name_active = any(f.object == "小李" and f.status == "active"
                      for f in fact_store.facts_all("用户"))
    name_superseded = any(f.object == "小王" and f.status == "superseded"
                          for f in fact_store.facts_all("用户"))
    store.close()
    fact_store.close()

    out = {
        "seed": seed,
        "s1": s1_stats,
        "s2": {"n": len(s2),
               "acc": sum(x["ok"] for x in s2) / len(s2),
               "detail": s2},
        "s3": {"n": len(s3),
               "acc": sum(x["ok"] for x in s3) / len(s3),
               "detail": s3},
        "s4": {"gen_ok": gen_ok, "hints_hit": hints_hit,
               "gen": gen[:200]},
        "persistence": {"reopen_ok": True,
                        "name_new_active": name_active,
                        "name_old_superseded": name_superseded,
                        "facts_end": facts_end},
    }
    if verbose:
        print(f"种子{seed}: S2 跨会话 {out['s2']['acc']:.0%} | "
              f"S3 仲裁 {out['s3']['acc']:.0%} | "
              f"S4 生成 {'✓' if gen_ok else '✗'} | "
              f"事实库 {facts_end['facts']} 条 "
              f"(active {facts_end['active']} / superseded "
              f"{facts_end['superseded']})", flush=True)
    return out


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="真实多会话 agent 集成评测")
    parser.add_argument("--chat-model", type=str, default="deepseek-v4-flash")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--embed", type=str, default="ollama",
                        choices=["ollama", "minilm"])
    parser.add_argument("--embed-model", type=str, default="bge-m3")
    args = parser.parse_args(argv)

    if args.embed == "minilm":
        from .data_real import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()
    else:
        from .data_real import OllamaEmbedder
        embedder = OllamaEmbedder(model_name=args.embed_model)
    from .api_client import ApiChatClient
    chat = ApiChatClient(model=args.chat_model).chat

    seeds = [int(s) for s in args.seeds.split(",")]
    results = [run_seed(chat, embedder, s) for s in seeds]
    pooled = {
        "s2_acc": sum(r["s2"]["acc"] * r["s2"]["n"] for r in results)
                  / sum(r["s2"]["n"] for r in results),
        "s3_acc": sum(r["s3"]["acc"] * r["s3"]["n"] for r in results)
                  / sum(r["s3"]["n"] for r in results),
        "s4_ok": sum(int(r["s4"]["gen_ok"]) for r in results) / len(results),
        "reopen_ok": all(r["persistence"]["reopen_ok"] for r in results),
        "arbitration_ok": all(
            r["persistence"]["name_new_active"]
            and r["persistence"]["name_old_superseded"] for r in results),
    }
    print("\n===== 真实多会话 agent 集成（汇总）=====")
    print(f"跨会话问答(S2): {pooled['s2_acc']:.1%}  "
          f"({sum(r['s2']['n'] for r in results)} 题)")
    print(f"冲突仲裁(S3):   {pooled['s3_acc']:.1%}  "
          f"({sum(r['s3']['n'] for r in results)} 题)")
    print(f"个性化生成(S4): {pooled['s4_ok']:.0%}  "
          f"| 重开校验 {'✓' if pooled['reopen_ok'] else '✗'} "
          f"| 仲裁状态 {'✓' if pooled['arbitration_ok'] else '✗'}")
    out = {"n_seeds": len(seeds), "pooled": pooled, "seeds": results}
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
