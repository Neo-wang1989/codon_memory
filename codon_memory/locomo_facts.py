"""LoCoMo 已知事实问答评测：事实层 vs RAG vs 完整上下文。

流程（查询时抽取，与 RAG 同证据来源，保证公平）：
1. 每道问题先用 hybrid 检索 top-3 轮次（与 RAG 完全相同）；
2. 从这些轮次用 LLM 抽取人物事实 → 写入该对话的事实库
   （按轮次组合缓存，避免重复抽取）；
3. 事实库 recall_facts 按语义 + 置信度召回 top-5 → 作为事实层上下文；
4. 同一问题 × 3 路回答：full(50k 截断) / rag(top-3 原文) / fact(抽取后召回)；
5. DeepSeek 裁判评分 + McNemar。

用法：python -m codon_memory.locomo_facts --backend api
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from .data_real import OllamaEmbedder
from .facts import SemanticFactStore, extract_entity_facts
from .llm_experiment import ask, judge_answer
from .locomo_experiment import flatten_turns, load_locomo, mcnemar_p
from .retrieval import HybridRetriever
import torch

EXTRACT_EN_PROMPT = """From the following dialogue, extract ALL definite facts about people, output a JSON array. Each item format: {"subject":"person name","predicate":"normalized predicate","object":"value","qualifier":"time or context"}
Requirements:
- Use each person's real name as subject (e.g. Caroline, John, Mel);
- Normalize predicates, including actions and reasons (e.g. "works as", "lives in", "likes", "has/owns", "went to", "birthday in", "paid", "plays", "recommends", "adopted", "plans", "signed up for", "left job", "became interested in", "joined", "visited", "reason for ...");
- Keep object values as complete phrases in the original language, including reasons and motivations;
- Put time information in qualifier (e.g. "2021", "last week");
- Treat first-person statements as definite facts about the speaker (e.g. "I'm into X" -> likes X; "I used to play X" -> used to play X; "I'm learning X" -> learning X). Attribute them to the speaker's name from the "Speaker: text" prefix;
- A turn may mix questions and statements: extract facts from the statements even if the turn is mostly questions;
- Feelings, opinions, and descriptions stated as facts ARE extractable (e.g. "I feel excited about X" -> feels excited about X; "performing live fuels my soul" -> performing live fuels my soul; "adding electronic elements gives my songs a fresh vibe" -> adding electronic elements gives songs a fresh vibe);
- Keep compound feelings COMPLETE: "excited and inspired" must not be truncated to "excited";
- Negation keeps its polarity in the object: "Not all of my projects go smoothly." -> {"subject":"Dave","predicate":"car restoration projects go smoothly","object":"not all, new project quite challenging","qualifier":""}; "I don't have a dog." -> {"subject":"John","predicate":"has/owns","object":"no dog","qualifier":""};
- Comparisons: "Compared to X, I prefer Y." -> {"subject":"Melanie","predicate":"prefers over","object":"hiking over fishing","qualifier":""};
- No greetings, guesses, or questions;
- Output each fact exactly once; do not repeat yourself;
- Output a compact JSON array only, no other text.
Examples:
- "John left his IT job to focus on things that align with his values." -> {"subject":"John","predicate":"left job","object":"IT job to focus on things that align with his values","qualifier":"recently"}
- "James signed up for a cooking class because he wanted to learn something new." -> {"subject":"James","predicate":"signed up for","object":"cooking class because he wanted to learn something new","qualifier":""}
- "James became interested in extreme sports on 9 July." -> {"subject":"James","predicate":"became interested in","object":"extreme sports","qualifier":"9 July"}
- "John: Cool! I'm into electronic and rock music." -> {"subject":"John","predicate":"likes","object":"electronic and rock music","qualifier":""}
- "Performing live fuels Calvin's soul." -> {"subject":"Calvin","predicate":"feels fueled by","object":"performing live","qualifier":""}
Dialogue:
{text}
Output JSON array only."""

RAW_JSONL = Path("data/locomo_facts_raw.jsonl")
EVAL_JSON = Path("data/locomo_facts_eval.json")
RETRIEVE_K = 5   # rag 与 fact 共享的检索窗口（证据同源，保证公平）


def fact_context(fs: SemanticFactStore, question: str, top_k: int = 5,
                 fresh_facts: Optional[List[dict]] = None) -> str:
    """事实上下文：优先本题新抽取的事实（本轮检索证据），再用库召回补足。
    fresh_facts 去重保序，避免累计库召回把当前证据挤出 top-k。"""
    seen = set()
    lines = []
    for d in fresh_facts or []:
        key = (d["subject"], d["predicate"], d["object"],
               d.get("qualifier", ""))
        if key in seen:
            continue
        seen.add(key)
        obj = d["object"] + (f" ({d['qualifier']})"
                             if d.get("qualifier") else "")
        lines.append(f"【事实】{d['subject']} {d['predicate']} {obj}")
    for f in fs.recall_facts_en(question, top_k=top_k):
        key = (f.subject, f.predicate, f.object, f.qualifier)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"【事实】{f.text_en()}（置信度{f.confidence:.0%}）")
    return "\n".join(lines) if lines else "（无相关事实）"


def evidence_score(fs: SemanticFactStore, question: str, top_k: int = 8,
                   fresh_facts: Optional[List[dict]] = None):
    """证据充分性评分：问题与（本题新抽取 + 库召回）事实的最大余弦相似度。
    返回 (max_sim, 参与评分的事实列表)。无事实/无嵌入器时返回 (0.0, [])。"""
    if fs.embedder is None:
        return 0.0, []
    qv = fs.embedder.embed([question])[0]
    texts: List[str] = []
    for d in fresh_facts or []:
        obj = d["object"] + (f" ({d['qualifier']})" if d.get("qualifier") else "")
        texts.append(f"{d['subject']} {d['predicate']} {obj}")
    texts += [f.text_en() for f in fs.recall_facts_en(question, top_k=top_k)]
    if not texts:
        return 0.0, []
    fvs = fs.embedder.embed(texts)
    sims = torch.cosine_similarity(fvs, qv.unsqueeze(0), dim=-1)
    return float(sims.max().item()), texts


REFUSAL_EVIDENCE = "（证据不足，无法确定）"

HALL_JUDGE = (
    "判断下面的模型回答是否“无中生有”（幻觉）："
    "给定【已知事实】上下文与问题，若上下文没有支撑回答的信息、"
    "而回答给出了具体断言（名字/日期/地点/事实/数字），则为幻觉；"
    "若回答是拒绝/不知道，或上下文确实支撑了回答，则不是幻觉。\n"
    "只回答「是」（幻觉）或「否」。\n"
    "问题：{q}\n【已知事实】\n{ctx}\n模型回答：{a}"
)


def gated_answer(chat, fs, question, threshold: float = 0.45,
                 top_k: int = 8,
                 fresh_facts: Optional[List[dict]] = None):
    """证据充分性门控回答：相似度低于阈值直接拒绝（不调用 LLM），
    通过则用完整事实上下文回答。返回 (answer, max_sim, answered)。"""
    max_sim, _ = evidence_score(fs, question, top_k, fresh_facts)
    if max_sim < threshold:
        return REFUSAL_EVIDENCE, max_sim, False
    ctx = "【已知事实】\n" + fact_context(fs, question, top_k,
                                          fresh_facts=fresh_facts)
    return ask(chat, ctx, question), max_sim, True


def grounding_judge(chat, question: str, ctx: str, answer: str) -> bool:
    """溯源裁判：回答是否被事实上下文支撑（True=无中生有/幻觉）。"""
    verdict = chat([{"role": "user",
                     "content": HALL_JUDGE.format(q=question, ctx=ctx[:1200],
                                                   a=answer[:300])}]).strip()
    return verdict.startswith("是")


def grounded_answer(chat, fs, question, top_k: int = 8,
                    fresh_facts: Optional[List[dict]] = None):
    """证据充分性门控（事后溯源）：先回答，再用溯源裁判校验，
    不支撑则改为拒答。返回 (最终回答, 原始回答, 是否被拦截)。"""
    ctx = "【已知事实】\n" + fact_context(fs, question, top_k,
                                          fresh_facts=fresh_facts)
    answer = ask(chat, ctx, question)
    if grounding_judge(chat, question, ctx, answer):
        return REFUSAL_EVIDENCE, answer, True
    return answer, answer, False


def fact_coverage(fs: SemanticFactStore, question: str, expected: str,
                  top_k: int = 10) -> bool:
    """事实层是否命中标准答案（评估抽取覆盖率的诊断指标）。"""
    norm = lambda s: "".join(ch for ch in str(s).lower() if ch.isalnum())
    e = norm(expected)
    if not e:
        return False
    for f in fs.recall_facts(question, top_k=top_k):
        if e in norm(f.object) or e in norm(f.qualifier):
            return True
    return False


def query_time_facts(rtr: HybridRetriever, turns: List[str], question: str,
                     chat, cache: dict, max_tokens: int = 1200):
    """查询时抽取：与 RAG 相同的 top-3 轮次 → LLM 抽取事实（按轮次组合缓存）。"""
    top = tuple(sorted(rtr.retrieve(question, top_k=RETRIEVE_K)))
    miss = top not in cache
    if miss:
        text = "\n".join(turns[i] for i in top)
        cache[top] = extract_entity_facts(text, chat, max_tokens=max_tokens,
                                          prompt=EXTRACT_EN_PROMPT)
    return top, cache[top], miss


def run_eval(samples, chat, embedder, seed=0, convs=3,
             questions_per_conv=20, char_budget=50000,
             top_k_fact=8, verbose=True) -> Dict:
    rng = random.Random(seed)
    conv_ids = rng.sample(range(len(samples)), min(convs, len(samples)))
    results: Dict[str, List[bool]] = {"full": [], "rag": [], "fact": []}
    raw: Dict[str, List[str]] = {k: [] for k in results}
    meta: List[tuple] = []
    cover_total = cover_hits = 0
    extract_calls = 0

    RAW_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW_JSONL, "w", encoding="utf-8") as rlog:
        for ci in conv_ids:
            sample = samples[ci]
            turns = flatten_turns(sample["conversation"])
            qa = rng.sample(sample["qa"],
                            min(questions_per_conv, len(sample["qa"])))
            db_path = (tempfile.gettempdir() +
                       f"/locomo_facts_{ci}_{rng.randint(0, 10**6)}.db")
            fs = SemanticFactStore(db_path, embedder=embedder)
            rtr = HybridRetriever(embedder)
            rtr.index(turns)
            full_ctx = "【完整对话记录】\n" + "\n".join(turns)
            if len(full_ctx) > char_budget:
                full_ctx = full_ctx[:char_budget] + "\n（对话过长已截断）"
            cache: dict = {}
            if verbose:
                print(f"对话{ci}: {len(turns)} 轮, {len(qa)} 题", flush=True)

            for q in qa:
                if "answer" not in q:
                    continue
                question, expected = q["question"], str(q["answer"])
                top3 = rtr.retrieve(question, top_k=RETRIEVE_K)
                top_set, facts, miss = query_time_facts(
                    rtr, turns, question, chat, cache)
                extract_calls += int(miss)
                for f in facts:
                    fs.upsert(f["subject"], f["predicate"], f["object"],
                              qualifier=f.get("qualifier", ""),
                              source_turn=f"q:{question[:20]}",
                              tick=len(meta))
                cover_total += 1
                cover_hits += int(fact_coverage(fs, question, expected))
                ctx_rag = "【检索片段】\n" + "\n".join(turns[i] for i in top3)
                ctx_fact = "【已知事实】\n" + fact_context(
                    fs, question, top_k_fact, fresh_facts=facts)
                meta.append((question, expected))
                row = {"conv": ci, "question": question, "expected": expected}
                for name, ctx in (("full", full_ctx), ("rag", ctx_rag),
                                  ("fact", ctx_fact)):
                    answer = ask(chat, ctx, question)
                    raw[name].append(answer)
                    results[name].append(False)   # 占位，统一用裁判
                    row[name] = answer
                    if verbose:
                        print(f"[{name:7s}] {question[:36]} -> {answer[:30]}",
                              flush=True)
                rlog.write(json.dumps(row, ensure_ascii=False) + "\n")
                rlog.flush()

    # 裁判评分
    judged: Dict[str, List[bool]] = {k: [] for k in results}
    for idx, (question, expected) in enumerate(meta):
        for k in results:
            judged[k].append(judge_answer(chat, question, expected,
                                          raw[k][idx]))
    acc = {k: sum(v) / len(v) if v else 0.0 for k, v in judged.items()}
    if verbose:
        print("\n===== LoCoMo 已知事实问答（LLM 裁判）=====")
        n = len(meta)
        print(f"总问题数: {n}, 事实抽取调用: {extract_calls}")
        print(f"事实层答案命中率(覆盖率): {cover_hits}/{cover_total} = "
              f"{cover_hits/cover_total:.1%}")
        for name in ("full", "rag", "fact"):
            print(f"{name:<9} 准确率 = {acc[name]:.1%}  "
                  f"({sum(judged[name])}/{n})")
        print(f"McNemar: fact vs rag p="
              f"{mcnemar_p(judged['fact'], judged['rag']):.4f}, "
              f"fact vs full p="
              f"{mcnemar_p(judged['fact'], judged['full']):.4f}")
    out = {"acc": acc, "n": len(meta),
           "coverage": cover_hits / cover_total,
           "extract_calls": extract_calls, "judged": judged}
    EVAL_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    return out


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="LoCoMo 事实层评测")
    parser.add_argument("--backend", type=str, default="api",
                        choices=["api"])
    parser.add_argument("--chat-model", type=str, default="deepseek-v4-flash")
    parser.add_argument("--convs", type=int, default=3)
    parser.add_argument("--questions-per-conv", type=int, default=20)
    parser.add_argument("--char-budget", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    samples = load_locomo()
    embedder = OllamaEmbedder(model_name="bge-m3")
    from .api_client import ApiChatClient
    chat = ApiChatClient(model=args.chat_model).chat
    return run_eval(samples, chat, embedder, seed=args.seed,
                    convs=args.convs,
                    questions_per_conv=args.questions_per_conv,
                    char_budget=args.char_budget)


if __name__ == "__main__":
    main()
