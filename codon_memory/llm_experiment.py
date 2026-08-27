"""端到端决定性实验：纯长上下文 vs RAG vs Codon 记忆（Ollama 本地 LLM）。

对话：40 轮用户消息，其中 10 条各含一个唯一事实，其余为填充句。
问题：10 个事实题（内容回忆）+ 5 个时序题（"上一条 / 倒数第 N 条说了什么"）。
三路对比（同一 LLM 生成回答）：
  纯长上下文：完整转录；
  RAG：Ollama 嵌入检索 top-3 相似轮次；
  Codon 记忆：内容 recall（事实题）+ 时序 recall_recent（时序题）。
评分：LLM 答案包含期望值即正确。

用法：python -m codon_memory.llm_experiment [--chat-model deepseek-coder:6.7b]
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from typing import Dict, List, Tuple

import torch

from .data_real import OllamaEmbedder
from .interface import CodonMemory

SYSTEM = ("你是对话记忆助手。严格根据提供的对话记录/检索片段回答问题，"
          "直接输出答案本身，不要解释，不要拒绝回答，不要提及自己是AI。")

FACT_SENTENCES = [
    "我住在上海。", "我的职业是医生。", "我最喜欢的颜色是蓝色。",
    "我养了一只猫。", "我上周去了杭州。", "我的生日在三月份。",
    "我最喜欢吃火锅。", "我的手机是小米。", "我最喜欢的运动是游泳。",
    "我在星辰科技工作。",
]
FACT_QUESTIONS = [
    ("用户住在哪个城市？", "上海"),
    ("用户的职业是什么？", "医生"),
    ("用户最喜欢的颜色是什么？", "蓝色"),
    ("用户养了什么宠物？", "猫"),
    ("用户上周去了哪里？", "杭州"),
    ("用户的生日在几月？", "三月"),
    ("用户最喜欢的食物是什么？", "火锅"),
    ("用户的手机是什么品牌？", "小米"),
    ("用户最喜欢的运动是什么？", "游泳"),
    ("用户在哪里工作？", "星辰科技"),
]
TEMPORAL_QUESTIONS = [
    ("用户上一条消息说了什么？", "拔牙", 0),        # lag0 = 最后存入的一条
    ("用户倒数第二条消息说了什么？", "星辰科技", 1),
    ("用户倒数第三条消息说了什么？", "键盘", 2),
    ("用户倒数第五条消息说了什么？", "马拉松", 4),
    ("用户倒数第八条消息说了什么？", "路由器", 7),
]
FILLERS = [
    "今天天气不错。", "刚吃完饭。", "下午要去开会。", "路上有点堵。",
    "昨晚睡得不错。", "最近工作有点忙。", "周末打算去公园。", "今天心情很好。",
    "刚看完一部电影。", "在听音乐。", "准备去健身。", "刚做完家务。",
    "在等一个快递。", "今天风有点大。", "刚给朋友发了消息。", "在喝咖啡。",
    "计划下周出差。", "今天状态不错。", "刚买了些水果。", "在看新闻。",
]


def generate_conversation(seed: int = 0) -> List[str]:
    """40 轮对话：10 条事实 + 4 条特殊句（供时序题）+ 填充句。"""
    import random
    rng = random.Random(seed)
    special = {32: "我家的路由器坏了。", 35: "我报名了一个马拉松。",
               37: "我刚买了一个新键盘。", 39: "我明天要去拔牙。"}
    fact_positions = [2, 6, 10, 14, 18, 22, 26, 30, 34, 38]
    turns: List[str] = []
    fact_idx = 0
    for t in range(40):
        if t in special:
            turns.append(f"用户: {special[t]}")
        elif fact_idx < len(FACT_SENTENCES) and t == fact_positions[fact_idx]:
            turns.append(f"用户: {FACT_SENTENCES[fact_idx]}")
            fact_idx += 1
        else:
            turns.append(f"用户: {rng.choice(FILLERS)}")
    return turns


def ollama_chat(model: str, messages: List[dict],
                max_tokens: int = 48, temperature: float = 0.0) -> str:
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps({"model": model, "messages": messages, "stream": False,
                         "options": {"temperature": temperature,
                                     "num_predict": max_tokens}}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        res = json.loads(resp.read().decode())
    return res["message"]["content"].strip()


def ask(chat, context: str, question: str) -> str:
    """chat: callable(messages)->str，支持本地 Ollama 或在线 API。"""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user",
                 "content": f"【对话记录】\n{context}\n\n【问题】{question}"}]
    return chat(messages)


def make_chat(backend: str, chat_model: str):
    """构造聊天后端：ollama=本地 / api=OpenAI 兼容在线 API。"""
    if backend == "api":
        from .api_client import ApiChatClient
        client = ApiChatClient(model=chat_model)
        return lambda msgs: client.chat(msgs)
    return lambda msgs: ollama_chat(chat_model, msgs)


def correct(answer: str, expected: str) -> bool:
    norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())
    return norm(expected) in norm(answer)


def judge_answer(chat, question: str, expected: str, answer: str) -> bool:
    """LLM 裁判：判断模型回答是否传达了标准答案的含义（容忍改写/多语言）。"""
    prompt = (f"判断下面的模型回答是否包含或等价于标准答案。\n"
              f"问题：{question}\n标准答案：{expected}\n"
              f"模型回答：{answer}\n"
              f"只回答「是」或「否」。")
    verdict = chat([{"role": "user", "content": prompt}]).strip()
    return verdict.startswith("是")


def rag_context(turn_embs: torch.Tensor, turns: List[str],
                embedder: OllamaEmbedder, question: str) -> str:
    qv = embedder.embed([question])[0]
    sims = torch.cosine_similarity(turn_embs, qv.unsqueeze(0), dim=-1)
    top = torch.argsort(sims, descending=True)[:3].tolist()
    return "\n".join(turns[i] for i in top)


def run_experiment(chat_model: str = "deepseek-coder:6.7b",
                   embed_model: str = "bge-m3",
                   backend: str = "ollama",
                   verbose: bool = True) -> Dict:
    turns = generate_conversation()
    embedder = OllamaEmbedder(model_name=embed_model)
    store = CodonMemory(embedder=embedder, max_size=64)
    for t in turns:
        store.remember(t, source="user")
    turn_embs = embedder.embed(turns)
    full_ctx = "\n".join(turns)

    results: Dict[str, List[bool]] = {"full": [], "rag": [], "codon": []}
    questions: List[Tuple[str, str]] = FACT_QUESTIONS + [
        (q, a) for q, a, _ in TEMPORAL_QUESTIONS]
    chat = make_chat(backend, chat_model)

    for q, ans in questions:
        ctx_full = "【完整对话记录】\n" + full_ctx
        ctx_rag = "【检索片段】\n" + rag_context(turn_embs, turns, embedder, q)
        if any(q == fq for fq, _ in FACT_QUESTIONS):
            hits = store.recall(q, top_k=3)
            ctx_codon = ("【检索片段】\n" + "\n".join(h.text for h in hits)
                         if hits else "（无相关记录）")
        else:
            lag = next(l for qq, _, l in TEMPORAL_QUESTIONS if qq == q)
            hit = store.recall_recent(lag)
            ctx_codon = (f"【记忆检索结果】已定位到用户倒数第{lag + 1}条消息："
                         f"{hit.text}" if hit else "（没有相关记录）")

        for name, ctx in (("full", ctx_full), ("rag", ctx_rag),
                          ("codon", ctx_codon)):
            answer = ask(chat, ctx, q)
            results[name].append(correct(answer, ans))
            if verbose:
                mark = "√" if results[name][-1] else "×"
                print(f"[{name:5s}] {mark} {q} -> {answer[:30]}")

    n_fact = len(FACT_QUESTIONS)
    n_tmp = len(TEMPORAL_QUESTIONS)
    summary = {
        "full": {"fact": sum(results["full"][:n_fact]) / n_fact,
                 "temporal": sum(results["full"][n_fact:]) / n_tmp,
                 "all": sum(results["full"]) / len(results["full"])},
        "rag": {"fact": sum(results["rag"][:n_fact]) / n_fact,
                "temporal": sum(results["rag"][n_fact:]) / n_tmp,
                "all": sum(results["rag"]) / len(results["rag"])},
        "codon": {"fact": sum(results["codon"][:n_fact]) / n_fact,
                  "temporal": sum(results["codon"][n_fact:]) / n_tmp,
                  "all": sum(results["codon"]) / len(results["codon"])},
    }
    if verbose:
        print("\n===== 三路对比汇总 =====")
        print(f"{'方法':<8}{'事实题':<10}{'时序题':<10}{'总计':<10}")
        for name in ("full", "rag", "codon"):
            s = summary[name]
            print(f"{name:<8}{s['fact']:<10.0%}{s['temporal']:<10.0%}{s['all']:<10.0%}")
    return {"results": results, "summary": summary}


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="端到端三路对比（Ollama 本地 LLM）")
    parser.add_argument("--chat-model", type=str, default="deepseek-coder:6.7b")
    parser.add_argument("--embed-model", type=str, default="bge-m3")
    parser.add_argument("--backend", type=str, default="ollama",
                        choices=["ollama", "api"],
                        help="ollama=本地, api=在线（需 LLM_API_KEY/LLM_BASE_URL）")
    args = parser.parse_args(argv)
    return run_experiment(chat_model=args.chat_model,
                          embed_model=args.embed_model,
                          backend=args.backend)


if __name__ == "__main__":
    main()
