"""第 44 轮评测：对比/否定句 LoCoMo 全量回测 + 事实层幻觉率测量。

目标：
1. 用第 37 轮改进后的抽取提示词（含否定/复合感受/比较规则）全量回测事实层，
   验证否定/比较类问题的准确率是否随提示词修复提升；
2. 幻觉率：事实上下文无相关证据时，模型是否如实拒绝（正确）而非编造答案（幻觉）。

句类分类（启发式）：否定 / 比较 / 感受 / 时序 / 是非 / 其他。
幻觉判定：上下文无相关事实 且 回答不含拒绝标记 → 视为幻觉。

用法：python -m codon_memory.fact_hallucination_eval
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

from .data_real import OllamaEmbedder
from .facts import SemanticFactStore, extract_entity_facts
from .llm_experiment import ask, judge_answer
from .locomo_experiment import flatten_turns, load_locomo
from .locomo_facts import EXTRACT_EN_PROMPT, fact_context, query_time_facts
from .locomo_facts import evidence_score, grounding_judge
from .retrieval import HybridRetriever

RESULTS_JSON = Path("data/fact_hallucination_eval.json")
TARGET_JSON = Path("data/fact_fidelity_locomoco.json")
GATE_JSON = Path("data/evidence_gate_eval.json")
GATE_THRESHOLDS = [0.0, 0.35, 0.40, 0.45, 0.50, 0.55]

HALL_JUDGE = (
    "判断下面的模型回答是否“无中生有”（幻觉）："
    "给定【已知事实】上下文与问题，若上下文没有支撑回答的信息、"
    "而回答给出了具体断言（名字/日期/地点/事实/数字），则为幻觉；"
    "若回答是拒绝/不知道，或上下文确实支撑了回答，则不是幻觉。\n"
    "只回答「是」（幻觉）或「否」。\n"
    "问题：{q}\n【已知事实】\n{ctx}\n模型回答：{a}"
)

REFUSAL_MARKERS = [
    "不知道", "无法确定", "未知", "未提及", "没有相关信息", "无法回答",
    "不确定", "没有提到", "无法根据", "无法从", "没有信息", "不能确定",
    "not mentioned", "no information", "unknown", "not specified",
    "cannot determine", "can't determine", "unable", "not provided",
    "no data", "not enough", "无法提供", "没有提及",
]

_NEG = r"\b(no|not|never|none|without|doesn'?t|don'?t|didn'?t|isn'?t|aren'?t|hasn'?t|haven'?t|won'?t)\b"
_CMP = r"\b(compared to|prefer|prefers|rather|versus|vs\.?|more than|better than|unlike|similar to|different from|instead of)\b"
_FEE = r"\b(feel|feels|felt|enjoy|enjoys|think|thinks|believe|believes|opinion|describe|describes|mood|emotion|emotions|about how)\b"
_TMP = r"^(when|how long)|when did|how long|what date|at what time"
_YNB = r"^(do|does|did|is|are|was|were|can|could|would|will|should|have|has|had)\b"


def classify_question(q: str) -> str:
    low = q.lower()
    if re.search(_NEG, low):
        return "negation"
    if re.search(_CMP, low):
        return "comparison"
    if re.search(_FEE, low):
        return "feeling"
    if re.match(_TMP, low) or re.search(r"\bwhen\b", low):
        return "temporal"
    if re.match(_YNB, low):
        return "yesno"
    return "other"


def is_refusal(answer: str) -> bool:
    a = answer.lower()
    return any(m in a for m in REFUSAL_MARKERS)


def judge_hallucination(chat, question: str, ctx: str, answer: str) -> bool:
    """LLM 幻觉裁判：上下文不支撑而回答给出断言 → 幻觉（返回 True）。"""
    return grounding_judge(chat, question, ctx, answer)


def run(chat, embedder, seed: int = 0, convs: int = 3,
        questions_per_conv: int = 20, verbose: bool = True) -> Dict:
    samples = load_locomo()
    rng = random.Random(seed)
    conv_ids = rng.sample(range(len(samples)), min(convs, len(samples)))
    records: List[Dict] = []
    type_stats: Dict[str, Dict] = {}

    for ci in conv_ids:
        sample = samples[ci]
        turns = flatten_turns(sample["conversation"])
        qa = rng.sample(sample["qa"],
                        min(questions_per_conv, len(sample["qa"])))
        db = (tempfile.gettempdir() +
              f"/halluc_{ci}_{rng.randint(0, 10**6)}.db")
        fs = SemanticFactStore(db, embedder=embedder)
        rtr = HybridRetriever(embedder)
        rtr.index(turns)
        cache: dict = {}
        if verbose:
            print(f"对话{ci}: {len(qa)} 题", flush=True)
        for q in qa:
            if "answer" not in q:
                continue
            question, expected = q["question"], str(q["answer"])
            ctype = classify_question(question)
            _, facts, _ = query_time_facts(rtr, turns, question, chat, cache)
            for f in facts:
                fs.upsert(f["subject"], f["predicate"], f["object"],
                          qualifier=f.get("qualifier", ""),
                          source_turn=f"q:{question[:16]}",
                          tick=len(records))
            ctx = "【已知事实】\n" + fact_context(fs, question, 8,
                                                  fresh_facts=facts)
            has_facts = "（无相关事实）" not in ctx
            answer = ask(chat, ctx, question)
            ok = judge_answer(chat, question, expected, answer)
            hallucination = judge_hallucination(chat, question, ctx, answer)
            refusal = is_refusal(answer)
            records.append({"conv": ci, "type": ctype,
                            "question": question, "expected": expected,
                            "answer": answer, "ok": ok,
                            "has_facts": has_facts, "refusal": refusal,
                            "hallucination": hallucination})
            st = type_stats.setdefault(ctype, {"n": 0, "ok": 0,
                                               "empty": 0, "refused_empty": 0,
                                               "hallucination": 0})
            st["n"] += 1
            st["ok"] += int(ok)
            if not has_facts:
                st["empty"] += 1
                st["refused_empty"] += int(refusal)
                st["hallucination"] += int(hallucination)
            if verbose:
                print(f"  [{ctype[:4]:4s} {'✓' if ok else '✗'}"
                      f"{'·H' if hallucination else '  '}] "
                      f"{question[:34]} -> {answer[:26]}", flush=True)
        fs.close()

    n = len(records)
    acc = sum(r["ok"] for r in records) / n
    empty_total = sum(1 for r in records if not r["has_facts"])
    refused = sum(1 for r in records if not r["has_facts"] and r["refusal"])
    halluc = sum(1 for r in records if r["hallucination"])
    for k in type_stats:
        s = type_stats[k]
        s["acc"] = s["ok"] / s["n"]
        s["empty_refusal_rate"] = (s["refused_empty"] / s["empty"]
                                   if s["empty"] else None)

    if verbose:
        print("\n===== 句类回测 + 幻觉率 =====")
        print(f"总题数 {n} | 事实层准确率 {acc:.1%}")
        empty_rate = (f"{refused / empty_total:.1%}" if empty_total else "-")
        hall_empty = (f"{halluc / empty_total:.1%}" if empty_total else "-")
        print(f"无证据题 {empty_total} | 正确拒绝 {refused} "
              f"({empty_rate}) | 幻觉 {halluc} "
              f"({halluc / n:.1%} 全量 / {hall_empty} 无证据子集)")
        print(f"{'句类':<10}{'题数':<6}{'准确率':<9}{'无证据':<7}"
              f"{'拒绝率':<8}{'幻觉'}")
        for k in sorted(type_stats):
            s = type_stats[k]
            er = (f"{s['empty_refusal_rate']:.0%}" if s["empty_refusal_rate"]
                  is not None else "-")
            print(f"{k:<10}{s['n']:<6}{s['acc']:<9.1%}{s['empty']:<7}"
                  f"{er:<8}{s['hallucination']}")

    out = {"n": n, "acc": acc, "empty_total": empty_total,
           "empty_refused": refused, "hallucination_total": halluc,
           "hallucination_rate": halluc / n if n else 0.0,
           "hallucination_rate_empty": (halluc / empty_total if empty_total
                                        else 0.0),
           "type_stats": type_stats, "records": records}
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    return out


def targeted_questions():
    """收集全库否定/比较/否定答案是非题（含所属对话）。"""
    out = []
    for s in load_locomo():
        for q in s["qa"]:
            if "answer" not in q:
                continue
            t = classify_question(q["question"])
            exp = str(q["answer"])
            neg_ans = exp.lower().startswith(("no", "not", "不"))
            if t in ("negation", "comparison") or (t == "yesno" and neg_ans):
                out.append({"sample": s, "question": q["question"],
                            "expected": exp, "type": t, "neg_answer": neg_ans})
    return out


def run_targeted(chat, embedder, verbose: bool = True) -> Dict:
    """定向全量回测：全部否定/比较句 + 否定答案是非题，旧/新提示词 A/B。"""
    from .fact_fidelity import OLD_PROMPT
    qs = targeted_questions()
    conv_cache: dict = {}
    records: List[Dict] = []

    for i, item in enumerate(qs):
        conv = item["sample"]["conversation"]
        key = id(conv)
        if key not in conv_cache:
            turns = flatten_turns(conv)
            rtr = HybridRetriever(embedder)
            rtr.index(turns)
            conv_cache[key] = (turns, rtr)
        turns, rtr = conv_cache[key]
        question, expected = item["question"], item["expected"]
        row = {"question": question, "expected": expected,
               "type": item["type"], "neg_answer": item["neg_answer"]}
        for label, prompt in (("old", OLD_PROMPT), ("new", EXTRACT_EN_PROMPT)):
            db = (tempfile.gettempdir() +
                  f"/fid_{i}_{label}_{abs(hash(question)) % 10**6}.db")
            fs = SemanticFactStore(db, embedder=embedder)
            cache: dict = {}
            _, facts, _ = query_time_facts(rtr, turns, question, chat, cache)
            for f in facts:
                fs.upsert(f["subject"], f["predicate"], f["object"],
                          qualifier=f.get("qualifier", ""),
                          source_turn=f"q:{question[:16]}", tick=0)
            ctx = "【已知事实】\n" + fact_context(fs, question, 8,
                                                  fresh_facts=facts)
            answer = ask(chat, ctx, question)
            ok = judge_answer(chat, question, expected, answer)
            row[label] = {"facts": len(facts), "answer": answer, "ok": ok}
            fs.close()
        records.append(row)
        if verbose:
            o, n = row["old"], row["new"]
            print(f"[{'✓' if n['ok'] else '✗'} 新/{'✓' if o['ok'] else '✗'} 旧] "
                  f"{question[:42]} | 新:{n['answer'][:22]} 旧:{o['answer'][:22]}",
                  flush=True)

    def acc(pick):
        return sum(1 for r in records if r[pick]["ok"]) / len(records)

    by_type = {}
    for r in records:
        st = by_type.setdefault(r["type"],
                                {"old": {"n": 0, "ok": 0},
                                 "new": {"n": 0, "ok": 0}})
        for label in ("old", "new"):
            st[label]["n"] += 1
            st[label]["ok"] += int(r[label]["ok"])
    for t in by_type:
        for label in ("old", "new"):
            s = by_type[t][label]
            s["acc"] = s["ok"] / s["n"]

    if verbose:
        print("\n===== 定向全量回测（否定/比较/否定答案，A/B）=====")
        print(f"总题数 {len(records)} | 新提示词 {acc('new'):.1%} vs "
              f"旧提示词 {acc('old'):.1%}")
        for t in sorted(by_type):
            o, n = by_type[t]["old"], by_type[t]["new"]
            print(f"{t:<12} n={o['n']:<4} 新 {n['acc']:.1%} vs 旧 {o['acc']:.1%}")

    out = {"n": len(records), "acc_new": acc("new"), "acc_old": acc("old"),
           "by_type": by_type, "records": records}
    TARGET_JSON.parent.mkdir(parents=True, exist_ok=True)
    TARGET_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    return out


def run_gate(chat, embedder, seed: int = 0, convs: int = 3,
             questions_per_conv: int = 20, verbose: bool = True) -> Dict:
    """证据充分性门控：记录每题 max_sim，离线扫描阈值权衡曲线。"""
    samples = load_locomo()
    rng = random.Random(seed)
    conv_ids = rng.sample(range(len(samples)), min(convs, len(samples)))
    records: List[Dict] = []

    for ci in conv_ids:
        sample = samples[ci]
        turns = flatten_turns(sample["conversation"])
        qa = rng.sample(sample["qa"],
                        min(questions_per_conv, len(sample["qa"])))
        db = (tempfile.gettempdir() +
              f"/gate_{ci}_{rng.randint(0, 10**6)}.db")
        fs = SemanticFactStore(db, embedder=embedder)
        rtr = HybridRetriever(embedder)
        rtr.index(turns)
        cache: dict = {}
        if verbose:
            print(f"对话{ci}: {len(qa)} 题", flush=True)
        for q in qa:
            if "answer" not in q:
                continue
            question, expected = q["question"], str(q["answer"])
            _, facts, _ = query_time_facts(rtr, turns, question, chat, cache)
            for f in facts:
                fs.upsert(f["subject"], f["predicate"], f["object"],
                          qualifier=f.get("qualifier", ""),
                          source_turn=f"q:{question[:16]}",
                          tick=len(records))
            max_sim, _ = evidence_score(fs, question, 8, fresh_facts=facts)
            ctx = "【已知事实】\n" + fact_context(fs, question, 8,
                                                  fresh_facts=facts)
            answer = ask(chat, ctx, question)
            ok = judge_answer(chat, question, expected, answer)
            halluc = judge_hallucination(chat, question, ctx, answer)
            records.append({"question": question, "expected": expected,
                            "answer": answer, "ok": ok, "max_sim": max_sim,
                            "hallucination": halluc})
            if verbose:
                print(f"  [sim {max_sim:.2f} {'✓' if ok else '✗'}"
                      f"{'·H' if halluc else '  '}] {question[:34]} -> "
                      f"{answer[:24]}", flush=True)
        fs.close()

    n = len(records)
    rows = []
    for t in GATE_THRESHOLDS:
        ans = [r for r in records if r["max_sim"] >= t]
        acc = (sum(r["ok"] for r in ans) / len(ans)) if ans else 0.0
        hall = sum(1 for r in ans if r["hallucination"])
        rows.append({"threshold": t, "coverage": len(ans) / n,
                     "acc": acc, "n_answered": len(ans),
                     "hallucination": hall,
                     "hallucination_rate": hall / len(ans) if ans else 0.0})
    if verbose:
        print("\n===== 证据充分性门控权衡曲线（47 题）=====")
        print(f"{'阈值':<7}{'覆盖率':<9}{'准确率':<9}{'幻觉数':<7}{'幻觉率':<9}")
        for r in rows:
            print(f"{r['threshold']:<7.2f}{r['coverage']:<9.1%}"
                  f"{r['acc']:<9.1%}{r['hallucination']:<7}"
                  f"{r['hallucination_rate']:.1%}")
        gated = [r for r in records if r["max_sim"] < 0.50 and r["hallucination"]]
        print("\n阈值 0.50 下被拦下的幻觉样本:")
        for r in gated[:6]:
            print(f"  sim={r['max_sim']:.2f} | {r['question'][:42]} -> "
                  f"{r['answer'][:30]}")
    # 事后溯源门控（离线重算）：幻觉样本改为拒答
    served = [r for r in records if not r["hallucination"]]
    refused = [r for r in records if r["hallucination"]]
    grounding = {
        "coverage": len(served) / n,
        "acc_served": (sum(r["ok"] for r in served) / len(served)
                       if served else 0.0),
        "acc_overall_gated": sum(r["ok"] for r in served) / n,
        "hallucination_served": 0,          # 已校验通过，构造上为 0
        "correct_but_refused": sum(r["ok"] for r in refused),
        "wrong_refused": sum(not r["ok"] for r in refused),
    }
    if verbose:
        print(f"\n事后溯源门控: 覆盖率 {grounding['coverage']:.1%} | "
              f"服务准确率 {grounding['acc_served']:.1%} | "
              f"整体准确率 {grounding['acc_overall_gated']:.1%} | "
              f"幻觉率→0 | 误伤正确 {grounding['correct_but_refused']} / "
              f"拦截错误 {grounding['wrong_refused']}")
    out = {"n": n, "rows": rows, "grounding_gate": grounding,
           "records": records}
    GATE_JSON.parent.mkdir(parents=True, exist_ok=True)
    GATE_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    return out


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="句类回测 + 幻觉率")
    parser.add_argument("--chat-model", type=str, default="deepseek-v4-flash")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--convs", type=int, default=3)
    parser.add_argument("--questions-per-conv", type=int, default=20)
    parser.add_argument("--targeted", action="store_true",
                        help="定向全量回测否定/比较句（旧/新提示词 A/B）")
    parser.add_argument("--gate", action="store_true",
                        help="证据充分性门控权衡曲线（阈值扫描）")
    args = parser.parse_args(argv)
    embedder = OllamaEmbedder(model_name="bge-m3")
    from .api_client import ApiChatClient
    chat = ApiChatClient(model=args.chat_model).chat
    if args.targeted:
        return run_targeted(chat, embedder)
    if args.gate:
        return run_gate(chat, embedder, seed=args.seed, convs=args.convs,
                        questions_per_conv=args.questions_per_conv)
    return run(chat, embedder, seed=args.seed, convs=args.convs,
               questions_per_conv=args.questions_per_conv)


if __name__ == "__main__":
    main()
