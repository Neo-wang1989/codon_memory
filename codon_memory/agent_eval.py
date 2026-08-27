"""Agent 循环验证：时序/个性化场景下 记忆Agent vs RAG vs 完整上下文。

场景设计（对应路线图"agent 循环验证——差异化主战场"）：
1. 生成长对话（默认 120 轮用户消息）：前段散布 12 条个性化事实、
   末尾放置 4 条时序特例句、其余为闲聊填充——制造"事实跨越 100+ 轮"的距离；
2. 记忆 Agent 循环：每轮 remember 写入本地库（LocalMemoryStore，跨会话语义），
   个性化/时序语句经 LLM 抽取为结构化事实入 SemanticFactStore；
3. 三路回答同一批问题：
   - full：完整转录（120 轮原文）；
   - rag：hybrid 检索 top-5 轮次；
   - agent：MemoryAgent 上下文（内容召回 top-5 + 近期 3 条 + 事实召回 top-5）；
4. DeepSeek 裁判评分，按 个性化/时序 分组合计 + McNemar。

用法：python -m codon_memory.agent_eval --backend api
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

from .agent import MemoryAgent
from .data_real import OllamaEmbedder
from .facts import SemanticFactStore
from .llm_experiment import ask, judge_answer
from .local_store import LocalMemoryStore
from .locomo_experiment import mcnemar_p
from .retrieval import HybridRetriever

PERSONAL_FACTS = [
    "我住在上海。",
    "我的职业是医生。",
    "我最喜欢的颜色是蓝色。",
    "我养了一只猫。",
    "我上周去了杭州。",
    "我的生日在三月份。",
    "我最喜欢吃火锅。",
    "我的手机是小米。",
    "我最喜欢的运动是游泳。",
    "我在星辰科技工作。",
    "我的名字是小王。",
    "我计划下个月去北京出差。",
]
PERSONAL_QA = [
    ("用户住在哪个城市？", "上海"),
    ("用户的职业是什么？", "医生"),
    ("用户最喜欢的颜色是什么？", "蓝色"),
    ("用户养了什么宠物？", "猫"),
    ("用户上周去了哪里？", "杭州"),
    ("用户的生日在几月？", "三月份"),
    ("用户最喜欢的食物是什么？", "火锅"),
    ("用户的手机是什么品牌？", "小米"),
    ("用户最喜欢的运动是什么？", "游泳"),
    ("用户在哪里工作？", "星辰科技"),
    ("用户的名字是什么？", "小王"),
    ("用户下个月有什么计划？", "去北京出差"),
]
TEMPORAL_SPECIAL = {
    112: "我明天要去体检。",
    116: "我家的路由器坏了。",
    117: "我报名了一个马拉松。",
    118: "我刚买了一个新键盘。",
    119: "我明天要去拔牙。",
}
TEMPORAL_QA = [
    ("用户上一条消息说了什么？", "拔牙", 0),
    ("用户倒数第二条消息说了什么？", "新键盘", 1),
    ("用户倒数第三条消息说了什么？", "马拉松", 2),
    ("用户倒数第四条消息说了什么？", "路由器", 3),
    ("用户倒数第八条消息说了什么？", "体检", 7),
]
FILLERS = [
    "今天天气不错。",
    "刚吃完饭。",
    "下午要去开会。",
    "路上有点堵。",
    "昨晚睡得不错。",
    "最近工作有点忙。",
    "周末打算去公园。",
    "今天心情很好。",
    "刚看完一部电影。",
    "在听音乐。",
    "准备去健身。",
    "刚做完家务。",
    "在等一个快递。",
    "今天风有点大。",
    "刚给朋友发了消息。",
    "在喝咖啡。",
    "计划下周出差。",
    "今天状态不错。",
    "刚买了些水果。",
    "在看新闻。",
]
EVAL_JSON = Path("data/agent_eval.json")


def generate_agent_conversation(seed: int = 0, total: int = 120) -> List[str]:
    """生成 agent 循环对话：个性化事实散布前段，时序特例句在末尾。"""
    rng = random.Random(seed)
    fact_positions = [2 + i * 4 for i in range(len(PERSONAL_FACTS))]
    assert max(fact_positions) < total - 6
    special = {k: v for k, v in TEMPORAL_SPECIAL.items() if k < total}
    turns: List[str] = []
    fact_idx = 0
    for t in range(total):
        if t in special:
            turns.append(special[t])
        elif fact_idx < len(PERSONAL_FACTS) and t == fact_positions[fact_idx]:
            turns.append(PERSONAL_FACTS[fact_idx])
            fact_idx += 1
        else:
            turns.append(rng.choice(FILLERS))
    return turns


def build_agent(chat, embedder, with_facts: bool):
    """构造 agent 循环环境：本地库 + 事实库 + MemoryAgent。"""
    db_path = tempfile.gettempdir() + f"/agent_eval_{random.randint(0, 10**6)}.db"
    store = LocalMemoryStore(db_path, embedder=embedder)
    fact_store = SemanticFactStore(db_path, embedder=embedder) if with_facts else None
    agent = MemoryAgent(store, chat, fact_store=fact_store)
    return store, fact_store, agent


def remember_loop(agent: MemoryAgent, turns: List[str], with_facts: bool,
                  fact_positions: set) -> None:
    """Agent 主循环：每轮 remember，事实语句经 LLM 抽取入库。"""
    for i, text in enumerate(turns):
        agent.store.remember(text, source="user")
        if with_facts and i in fact_positions:
            agent._extract_and_store_facts(text)


def agent_context(agent: MemoryAgent, query: str, top_k: int = 5,
                  include_recent: int = 3, lag: int | None = None) -> str:
    """Agent 路由上下文：
    个性化题 → 事实（已核实）+ 内容召回 + 近期时序；
    时序题 → 精确时序通道 recall_recent(lag)（显式门控，无则不编造）。"""
    if lag is not None:
        hit = agent.store.recall_recent(lag)
        if hit is None:
            return "【记忆】\n（该时刻的记忆已被淘汰，无法回忆）"
        return (f"【记忆】\n【时序回忆】已定位到用户倒数第{lag + 1}条消息："
                f"{hit.text}")
    ctx = agent._build_context(query, top_k=top_k, include_recent=include_recent)
    return "【记忆】\n" + ctx


def run_eval(chat, embedder, seeds=(0, 1, 2), total=120,
             with_facts=True, verbose=True) -> Dict:
    results: Dict[str, List[bool]] = {"full": [], "rag": [], "agent": []}
    raw: Dict[str, List[str]] = {"full": [], "rag": [], "agent": []}
    cat: Dict[str, Dict[str, List[bool]]] = {
        "personal": {k: [] for k in results},
        "temporal": {k: [] for k in results},
    }
    meta: List[Tuple[str, str, str]] = []

    for seed in seeds:
        turns = generate_agent_conversation(seed, total)
        qa = [(q, a, None, "personal") for q, a in PERSONAL_QA] + \
             [(q, a, lag, "temporal") for q, a, lag in TEMPORAL_QA]
        fact_positions = set(range(2, 2 + 4 * len(PERSONAL_FACTS), 4))

        store, fact_store, agent = build_agent(chat, embedder, with_facts)
        remember_loop(agent, turns, with_facts, fact_positions)
        rtr = HybridRetriever(embedder)
        rtr.index(turns)
        full_ctx = "【完整对话记录】\n" + "\n".join(turns)

        if verbose:
            fstats = fact_store.stats() if fact_store else {"facts": 0}
            print(f"种子{seed}: {len(turns)} 轮, 事实库 {fstats['facts']} 条",
                  flush=True)

        for question, expected, lag, c in qa:
            ctx_full = full_ctx
            top5 = rtr.retrieve(question, top_k=5)
            ctx_rag = "【检索片段】\n" + "\n".join(turns[i] for i in top5)
            ctx_agent = agent_context(agent, question, lag=lag)
            meta.append((question, expected, c))
            for name, ctx in (("full", ctx_full), ("rag", ctx_rag),
                              ("agent", ctx_agent)):
                answer = ask(chat, ctx, question)
                results[name].append(False)
                raw[name].append(answer)
                cat[c][name].append(False)
                if verbose:
                    print(f"[{name:6s}|{c[:4]}] {question[:26]} -> "
                          f"{answer[:28]}", flush=True)

        store.close()
        if fact_store:
            fact_store.close()

    # 裁判评分
    judged: Dict[str, List[bool]] = {k: [] for k in results}
    cat_judged = {c: {k: [] for k in results} for c in cat}
    for idx, (question, expected, c) in enumerate(meta):
        for k in results:
            ok = judge_answer(chat, question, expected, raw[k][idx])
            judged[k].append(ok)
            cat_judged[c][k].append(ok)
    acc = {k: sum(v) / len(v) if v else 0.0 for k, v in judged.items()}
    if verbose:
        print("\n===== Agent 循环时序/个性化验证（LLM 裁判）=====")
        n = len(meta)
        print(f"总题数: {n}（个性化 {len(PERSONAL_QA)*len(seeds)} / "
              f"时序 {len(TEMPORAL_QA)*len(seeds)}）")
        for name in ("full", "rag", "agent"):
            pa = cat_judged["personal"][name]
            ta = cat_judged["temporal"][name]
            print(f"{name:<7} 总体 {acc[name]:.1%} | 个性化 "
                  f"{sum(pa)/len(pa):.1%} | 时序 {sum(ta)/len(ta):.1%}")
        print(f"McNemar: agent vs rag p="
              f"{mcnemar_p(judged['agent'], judged['rag']):.4f}, "
              f"agent vs full p="
              f"{mcnemar_p(judged['agent'], judged['full']):.4f}")
    out = {"acc": acc, "n": n, "cat": {c: {
        k: sum(v) / len(v) for k, v in cat_judged[c].items()}
        for c in cat}, "judged": judged}
    EVAL_JSON.parent.mkdir(parents=True, exist_ok=True)
    EVAL_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    return out


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="Agent 循环时序/个性化验证")
    parser.add_argument("--backend", type=str, default="api",
                        choices=["api"])
    parser.add_argument("--chat-model", type=str, default="deepseek-v4-flash")
    parser.add_argument("--total", type=int, default=120)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--no-facts", action="store_true",
                        help="关闭事实层（仅时序+内容通道）")
    args = parser.parse_args(argv)

    embedder = OllamaEmbedder(model_name="bge-m3")
    from .api_client import ApiChatClient
    chat = ApiChatClient(model=args.chat_model).chat
    return run_eval(chat, embedder,
                    seeds=tuple(int(s) for s in args.seeds.split(",")),
                    total=args.total,
                    with_facts=not args.no_facts)


if __name__ == "__main__":
    main()
