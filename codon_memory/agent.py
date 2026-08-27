"""MemoryAgent：把记忆系统挂载到 LLM agent（跨会话持久记忆）。

流程：用户输入 → 写入记忆库 → 检索相关记忆（内容召回 + 近期）→
注入上下文 → LLM 回答。重开会话时记忆从持久化存储恢复。

用法::

    from codon_memory.agent import MemoryAgent
    from codon_memory.local_store import LocalMemoryStore
    from codon_memory.data_real import OllamaEmbedder
    from codon_memory.api_client import ApiChatClient

    store = LocalMemoryStore("data/agent_memory.db",
                             embedder=OllamaEmbedder())
    agent = MemoryAgent(store, ApiChatClient().chat)
    print(agent.handle("你的名字是小王"))        # 会话1 写入
    store.close()
    # ... 重开 ...
    store = LocalMemoryStore("data/agent_memory.db", embedder=OllamaEmbedder())
    agent = MemoryAgent(store, ApiChatClient().chat)
    print(agent.handle("你的名字是什么？"))       # 会话2 应回答：小王
"""

from __future__ import annotations

from typing import Callable, List, Optional

DEFAULT_SYSTEM = (
    "你是记忆型助手。结合【记忆】中的内容回答用户；"
    "其中【事实（已核实）】为已验证的结构化事实，优先于【记忆】原文片段，"
    "两者冲突时以事实为准；"
    "若记忆中确实没有相关信息，就如实说明不知道。直接回答，不要解释。"
)
GENERATION_SYSTEM = (
    "你是记忆型创作助手。根据【记忆】中的既有信息生成新的内容"
    "（如总结、建议、方案、续写）。关键事实必须来自记忆，不凭空编造；"
    "若记忆不足，说明缺少哪些信息。直接输出生成内容。"
)


class MemoryAgent:
    """记忆型 Agent：写记忆 + 检索 + 注入 + LLM 回答。"""

    def __init__(self, store, chat: Callable[[List[dict]], str],
                 fact_store=None, system_prompt: Optional[str] = None):
        self.store = store
        self.chat = chat
        self.fact_store = fact_store
        self.system = system_prompt or DEFAULT_SYSTEM

    def _extract_and_store_facts(self, user_text: str) -> List[str]:
        """把用户输入抽取为结构化事实（佐证/仲裁后入库）。"""
        if self.fact_store is None:
            return []
        tick = self.store.stats()["tick"]
        return self.fact_store.add_turn(user_text, source_turn=f"mem_{tick}",
                                        tick=tick, chat=self.chat)

    def _build_context(self, query: str, top_k: int, include_recent: int) -> str:
        hits = self.store.recall(query, top_k=top_k)
        recent = self.store.recent(include_recent)
        seen, lines = set(), []
        for h in hits + recent:
            if h.text in seen:
                continue
            seen.add(h.text)
            lines.append(h.text)
        mem_ctx = "\n".join(lines) if lines else ""
        fact_ctx = ""
        if self.fact_store is not None:
            facts = self.fact_store.recall_facts(query, top_k=5)
            if facts:
                fact_lines = [f"【事实（已核实）】{f.text()}（置信度{f.confidence:.0%}）"
                              for f in facts]
                fact_ctx = "\n".join(fact_lines)
        # 事实权威化：已核实事实在前，原文片段在后
        if fact_ctx:
            return fact_ctx + (("\n" + mem_ctx) if mem_ctx else "")
        return mem_ctx if mem_ctx else "（暂无记忆）"

    def handle(self, user_text: str, top_k: int = 5,
               include_recent: int = 3) -> str:
        """处理一条用户消息：先记住，再检索相关记忆并回答。"""
        self.store.remember(user_text, source="user")
        self._extract_and_store_facts(user_text)
        if self.fact_store is not None:
            # 每次交互 = 时间流逝：未佐证的事实按衰减系数降置信度
            self.fact_store.decay(self.store.stats()["tick"])
        ctx = self._build_context(user_text, top_k, include_recent)

        messages = [
            {"role": "system", "content": self.system},
            {"role": "user",
             "content": f"【记忆】\n{ctx}\n\n【用户】{user_text}"},
        ]
        return self.chat(messages)

    def generate(self, task: str, top_k: int = 8,
                 include_recent: int = 5) -> str:
        """根据以往记忆生成新内容：检索相关记忆并注入，让 LLM 综合生成。
        适用于总结、个性化建议、方案规划、续写等生成型任务。"""
        ctx = self._build_context(task, top_k, include_recent)
        messages = [
            {"role": "system", "content": GENERATION_SYSTEM},
            {"role": "user",
             "content": f"【记忆】\n{ctx}\n\n【任务】{task}"},
        ]
        return self.chat(messages)


def main(argv=None) -> None:
    """演示跨会话记忆：会话1教名字，重开会话2提问。"""
    import os
    import sys
    import tempfile

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    from .api_client import ApiChatClient
    from .data_real import OllamaEmbedder
    from .facts import SemanticFactStore
    from .local_store import LocalMemoryStore

    path = tempfile.gettempdir() + f"/agent_memory_{os.getpid()}.db"
    embedder = OllamaEmbedder(model_name="bge-m3")
    chat = ApiChatClient().chat

    print("===== 会话 1 =====")
    store = LocalMemoryStore(path, embedder=embedder)
    fact_store = SemanticFactStore(path, embedder=embedder)
    agent = MemoryAgent(store, chat, fact_store=fact_store)
    for turn in ("我的名字是小王", "我喜欢钓鱼", "我住在上海", "周末喜欢户外活动"):
        print(f"用户: {turn}")
        print("助手:", agent.handle(turn))
    print("事实库:", fact_store.stats())
    store.close()
    fact_store.close()

    print("\n===== 重开会话 2（同一记忆文件）=====")
    store = LocalMemoryStore(path, embedder=embedder)
    fact_store = SemanticFactStore(path, embedder=embedder)
    agent = MemoryAgent(store, chat, fact_store=fact_store)
    print("用户: 我的名字是李四（改名了）")
    print("助手:", agent.handle("我的名字是李四（改名了）"))
    print("用户: 我的名字是什么？")
    print("助手:", agent.handle("我的名字是什么？"))
    print("\n用户: 结合我的情况，规划一个周末活动方案")
    print("助手:", agent.generate("结合我的情况，规划一个周末活动方案"))
    print("\n记忆统计:", store.stats())
    print("事实库:", fact_store.stats())
    print("事实明细:")
    for f in fact_store.facts_all("用户"):
        print(f"  [{f.status}] {f.text()}（提及{f.mentions}次, 置信度{f.confidence:.0%}）")
    # 演示事实衰减：20 轮闲聊（不产生事实）后，未佐证事实置信度下降
    for i in range(20):
        store.remember(f"闲聊：今天天气不错{i}")
    fact_store.decay(store.stats()["tick"])
    print("\n20 轮闲聊后（事实未被重新佐证）:")
    for f in fact_store.facts_all("用户"):
        print(f"  [{f.status}] {f.text()}（提及{f.mentions}次, 置信度{f.confidence:.0%}）")
    # 重新佐证一条 → 置信度恢复
    agent.handle("我还是最喜欢钓鱼")
    print("\n重新佐证'喜欢钓鱼'后:")
    for f in fact_store.facts_all("用户"):
        if f.predicate == "喜欢" and f.object == "钓鱼":
            print(f"  {f.text()}（提及{f.mentions}次, 置信度{f.confidence:.0%}）")
    store.close()
    fact_store.close()


if __name__ == "__main__":
    main()
