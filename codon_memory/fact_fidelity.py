"""事实抽取保真度定向验证：否定/复合感受/比较/过去习惯/近期爱好 难句。

针对第 34 轮 LoCoMo 事实层评测暴露的三类漏抽：
- 否定式问句（"是否都顺利"→ 抽取层需要保留否定语义）；
- 复合感受（"excited and inspired" 被截断成 "excited"）；
- 比较/过去习惯/近期变化类陈述。

流程：每案例 抽取 → 事实库 → 事实上下文 → DeepSeek 回答 → LLM 裁判，
并在新提示词（EXTRACT_EN_PROMPT）与旧提示词之间做 A/B。

用法：python -m codon_memory.fact_fidelity
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from typing import Callable, Dict, List

from .data_real import OllamaEmbedder
from .facts import SemanticFactStore, extract_entity_facts
from .llm_experiment import ask, judge_answer
from .locomo_facts import EXTRACT_EN_PROMPT, fact_context

# 旧提示词 = 新提示词去掉三条新增规则（用于 A/B 对照，保证其余部分完全一致）
_NEW_LINES = [
    "- Keep compound feelings COMPLETE: \"excited and inspired\" must not be "
    "truncated to \"excited\";\n",
    "- Negation keeps its polarity in the object: \"Not all of my projects "
    "go smoothly.\" -> {\"subject\":\"Dave\",\"predicate\":\"car restoration "
    "projects go smoothly\",\"object\":\"not all, new project quite "
    "challenging\",\"qualifier\":\"\"}; \"I don't have a dog.\" -> "
    "{\"subject\":\"John\",\"predicate\":\"has/owns\",\"object\":\"no dog\","
    "\"qualifier\":\"\"};\n",
    "- Comparisons: \"Compared to X, I prefer Y.\" -> "
    "{\"subject\":\"Melanie\",\"predicate\":\"prefers over\","
    "\"object\":\"hiking over fishing\",\"qualifier\":\"\"};\n",
]
OLD_PROMPT = EXTRACT_EN_PROMPT
for _ln in _NEW_LINES:
    OLD_PROMPT = OLD_PROMPT.replace(_ln, "")

CASES = [
    {"name": "negation-smooth",
     "turns": ["Dave: Well, not all of my car restoration projects go "
               "smoothly. My new project is quite challenging."],
     "question": "Do all of Dave's car restoration projects go smoothly?",
     "expected": "No",
     "negation": True},
    {"name": "compound-feeling",
     "turns": ["John: I feel excited and inspired about starting the journey "
               "as a programming mentor."],
     "question": "What does John feel about starting the journey as a "
                 "programming mentor?",
     "expected": "excited and inspired"},
    {"name": "comparison",
     "turns": ["Melanie: Compared to fishing, I prefer hiking on weekends."],
     "question": "What does Melanie prefer over fishing?",
     "expected": "hiking"},
    {"name": "past-habit",
     "turns": ["Caroline: I used to go horseback riding with my dad every "
               "summer."],
     "question": "What activity did Caroline used to do with her dad?",
     "expected": "horseback riding"},
    {"name": "recent-hobby",
     "turns": ["James: Lately I've become interested in extreme sports. "
               "Just three days ago I was surfing."],
     "question": "What new hobby did James become interested in?",
     "expected": "extreme sports"},
]


def run_prompt(chat, embedder, prompt: str, verbose: bool = True) -> Dict:
    correct = 0
    detail = []
    for case in CASES:
        text = "\n".join(case["turns"])
        facts = extract_entity_facts(text, chat, max_tokens=1200, prompt=prompt)
        db = (tempfile.gettempdir() +
              f"/fid_{os.getpid()}_{abs(hash(prompt)) % 10**6}.db")
        fs = SemanticFactStore(db, embedder=embedder)
        for i, f in enumerate(facts):
            fs.upsert(f["subject"], f["predicate"], f["object"],
                      qualifier=f.get("qualifier", ""), tick=i)
        ctx = "【已知事实】\n" + fact_context(fs, case["question"], 8,
                                             fresh_facts=facts)
        answer = ask(chat, ctx, case["question"])
        ok = judge_answer(chat, case["question"], case["expected"], answer)
        neg_ok = None
        if case.get("negation"):
            neg_ok = any("not" in (f["object"] or "").lower() or
                         "not" in (f["predicate"] or "").lower() for f in facts)
        detail.append({"name": case["name"], "facts": len(facts),
                       "negation_fact": neg_ok, "answer": answer,
                       "judged": ok})
        correct += int(ok)
        if verbose:
            neg = f" 否定事实={'✓' if neg_ok else '✗'}" if neg_ok is not None else ""
            print(f"[{'✓' if ok else '✗'}] {case['name']:<18} "
                  f"事实{len(facts):>2}条{neg} | {case['question'][:28]} -> "
                  f"{answer[:32]}", flush=True)
        fs.close()
    return {"correct": correct, "total": len(CASES), "detail": detail}


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="事实抽取保真度定向验证")
    parser.add_argument("--chat-model", type=str, default="deepseek-v4-flash")
    args = parser.parse_args(argv)

    embedder = OllamaEmbedder(model_name="bge-m3")
    from .api_client import ApiChatClient
    chat = ApiChatClient(model=args.chat_model).chat

    print("===== 旧提示词（第 34 轮，无否定/复合/比较规则）=====")
    old = run_prompt(chat, embedder, OLD_PROMPT)
    print(f"旧: {old['correct']}/{old['total']}")
    print("\n===== 新提示词（+否定/复合感受/比较规则）=====")
    new = run_prompt(chat, embedder, EXTRACT_EN_PROMPT)
    print(f"新: {new['correct']}/{new['total']}")
    return {"old": old, "new": new}


if __name__ == "__main__":
    main()
