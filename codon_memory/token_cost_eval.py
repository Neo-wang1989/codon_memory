"""P0-2 评测：Token 成本实测 —— 三路（full/rag/agent）token×准确率成本收益表。

把"恒定上下文省 70-90%"从文档声称变成实测数字：
- 读路径：每道题 full（完整 120 轮转录）/ rag（hybrid top-5）/ agent
  （MemoryAgent 恒定上下文）的 prompt tokens × 准确率；
- 写路径：agent 侧每轮 remember（本地嵌入，零 API token）+ 事实语句 LLM 抽取；
- 生命周期：完整会话的总成本对比（full 每问全量 vs agent 写+读）。

用法：python -m codon_memory.token_cost_eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from .agent_eval import (PERSONAL_QA, TEMPORAL_QA, agent_context,
                         build_agent, generate_agent_conversation,
                         remember_loop)
from .data_real import OllamaEmbedder
from .llm_experiment import ask, judge_answer
from .retrieval import HybridRetriever

RESULTS_JSON = Path("data/token_cost_eval.json")


def run(chat_client, embedder, total: int = 120, verbose: bool = True) -> Dict:
    chat = chat_client.chat
    turns = generate_agent_conversation(0, total)
    qa = PERSONAL_QA + [(q, a) for q, a, _ in TEMPORAL_QA]

    # ---- 写路径：事实抽取（agent 记忆侧）----
    store, fact_store, agent = build_agent(chat, embedder, True)
    fact_positions = set(range(2, 2 + 4 * len(PERSONAL_QA), 4))
    before = dict(chat_client.usage_total)
    remember_loop(agent, turns, True, fact_positions)
    after = dict(chat_client.usage_total)
    write_cost = {k: after[k] - before[k] for k in before}

    rtr = HybridRetriever(embedder)
    rtr.index(turns)
    full_ctx = "【完整对话记录】\n" + "\n".join(turns)

    routes = ("full", "rag", "agent")
    prompt_cost: Dict[str, List[int]] = {k: [] for k in routes}
    completion_cost: Dict[str, List[int]] = {k: [] for k in routes}
    raw: Dict[str, List[str]] = {k: [] for k in routes}
    judged: Dict[str, List[bool]] = {k: [] for k in routes}
    judge_prompt = judge_completion = 0

    for question, expected in qa:
        top5 = rtr.retrieve(question, top_k=5)
        ctxs = {
            "full": full_ctx,
            "rag": "【检索片段】\n" + "\n".join(turns[i] for i in top5),
            "agent": agent_context(agent, question),
        }
        for name in routes:
            b = dict(chat_client.usage_total)
            ans = ask(chat, ctxs[name], question)
            a = dict(chat_client.usage_total)
            prompt_cost[name].append(a["prompt"] - b["prompt"])
            completion_cost[name].append(a["completion"] - b["completion"])
            raw[name].append(ans)
        for name in routes:
            b = dict(chat_client.usage_total)
            ok = judge_answer(chat, question, expected, raw[name][-1])
            a = dict(chat_client.usage_total)
            judge_prompt += a["prompt"] - b["prompt"]
            judge_completion += a["completion"] - b["completion"]
            judged[name].append(ok)

    n = len(qa)
    summary = {}
    for name in routes:
        acc = sum(judged[name]) / n
        p_total = sum(prompt_cost[name])
        p_avg = p_total / n
        per_correct = p_total / max(sum(judged[name]), 1)
        save_vs_full = 1.0 - p_avg / (sum(prompt_cost["full"]) / n)
        summary[name] = {
            "acc": acc,
            "prompt_per_query": p_avg,
            "prompt_total": p_total,
            "completion_total": sum(completion_cost[name]),
            "tokens_per_correct": per_correct,
            "save_vs_full": save_vs_full,
        }
    # 生命周期总成本
    lifecycle = {
        "full": {"prompt": summary["full"]["prompt_total"]},
        "agent": {"prompt": write_cost["prompt"]
                  + summary["agent"]["prompt_total"]},
    }
    lifecycle_save = (1.0 - lifecycle["agent"]["prompt"]
                      / lifecycle["full"]["prompt"])
    verdict = ("✓ 成立" if lifecycle_save >= 0.70 else
               f"部分成立（节省 {lifecycle_save:.0%}）")

    if verbose:
        print("\n===== Token 成本实测（120 轮对话 × 17 题）=====")
        print(f"{'路线':<7}{'准确率':<9}{'prompt/题':<12}"
              f"{'总 prompt':<12}{'每正确题':<12}{'省 vs full':<10}")
        for name in routes:
            s = summary[name]
            print(f"{name:<7}{s['acc']:.1%}    {s['prompt_per_query']:>7.0f}    "
                  f"{s['prompt_total']:>8.0f}    {s['tokens_per_correct']:>9.0f} "
                  f"   {s['save_vs_full']:.1%}")
        print(f"\n写路径（agent 抽取 {len(fact_positions)} 条事实语句）: "
              f"prompt {write_cost['prompt']} / "
              f"completion {write_cost['completion']}")
        print(f"裁判开销: prompt {judge_prompt} / completion {judge_completion}")
        print(f"生命周期总成本: full {lifecycle['full']['prompt']} vs "
              f"agent {lifecycle['agent']['prompt']} "
              f"→ 节省 {lifecycle_save:.0%}  | 70-90% 声称：{verdict}")

    out = {"total_turns": total, "n_questions": n,
           "full_context_chars": len(full_ctx),
           "summary": summary, "write_cost": write_cost,
           "judge_cost": {"prompt": judge_prompt,
                          "completion": judge_completion},
           "lifecycle": lifecycle,
           "lifecycle_save": lifecycle_save,
           "claim_70_90": lifecycle_save >= 0.70}
    save = Path(f"data/token_cost_eval_{total}.json")
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return out


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="Token 成本实测")
    parser.add_argument("--chat-model", type=str, default="deepseek-v4-flash")
    parser.add_argument("--total", type=int, default=120)
    args = parser.parse_args(argv)

    embedder = OllamaEmbedder(model_name="bge-m3")
    from .api_client import ApiChatClient
    client = ApiChatClient(model=args.chat_model)
    return run(client, embedder, total=args.total)


if __name__ == "__main__":
    main()
