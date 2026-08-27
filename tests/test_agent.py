"""MemoryAgent 测试：跨会话记忆（教名字 → 重开 → 提问）。"""

from codon_memory.agent import MemoryAgent
from codon_memory.interface import HashEmbedder
from codon_memory.local_store import LocalMemoryStore


class FakeChat:
    """记录最后一次消息并依次返回预设答案。"""
    def __init__(self, answers):
        self.answers = list(answers)
        self.last = None

    def __call__(self, messages):
        self.last = messages
        return self.answers.pop(0) if self.answers else "OK"


def test_agent_remembers_across_sessions(tmp_path):
    path = tmp_path / "agent.db"
    chat = FakeChat(["好的，我记住了", "小王"])

    # 会话 1：教名字
    s1 = LocalMemoryStore(path, embedder=HashEmbedder(dim=256))
    a1 = MemoryAgent(s1, chat)
    assert a1.handle("你的名字是小王") == "好的，我记住了"
    s1.close()

    # 会话 2：重开同一记忆文件，提问
    s2 = LocalMemoryStore(path, embedder=HashEmbedder(dim=256))
    a2 = MemoryAgent(s2, chat)
    answer = a2.handle("你的名字是什么？")
    # 注入给 LLM 的记忆上下文必须包含之前教过的内容
    assert "小王" in chat.last[1]["content"]
    assert answer == "小王"
    s2.close()


def test_agent_generates_from_memory(tmp_path):
    path = tmp_path / "gen.db"
    chat = FakeChat(["好的", "好的", "根据记忆生成的方案"])
    s = LocalMemoryStore(path, embedder=HashEmbedder(dim=256))
    agent = MemoryAgent(s, chat)
    agent.handle("用户喜欢钓鱼")
    agent.handle("用户住在上海")
    result = agent.generate("规划一个周末活动方案")
    # 生成提示中必须包含记忆内容
    assert "钓鱼" in chat.last[1]["content"]
    assert "上海" in chat.last[1]["content"]
    assert result == "根据记忆生成的方案"
    s.close()


class RoutingChat:
    """按提示词分流：抽取提示返回 JSON，回答提示返回答案。"""
    def __init__(self, extract, answers):
        self.extract = list(extract)
        self.answers = list(answers)
        self.last = None

    def __call__(self, messages):
        self.last = messages
        content = messages[-1]["content"]
        if "只输出 JSON" in content:
            return self.extract.pop(0)
        return self.answers.pop(0)


def test_agent_facts_conflict_resolution(tmp_path):
    from codon_memory.facts import SemanticFactStore
    path = tmp_path / "facts_agent.db"
    chat = RoutingChat(
        extract=['[{"subject":"用户","predicate":"名字","object":"小王"}]',
                 '[{"subject":"用户","predicate":"名字","object":"李四"}]',
                 "[]"],
        answers=["好的", "好的", "李四"])
    s = LocalMemoryStore(path, embedder=HashEmbedder(dim=256))
    fs = SemanticFactStore(path)          # 与记忆同一文件
    a = MemoryAgent(s, chat, fact_store=fs)
    a.handle("我的名字是小王")
    a.handle("我的名字是李四")            # 触发冲突仲裁（新胜）
    ans = a.handle("我的名字是什么？")
    # 事实库：李四 active，小王 superseded
    assert any(f.object == "李四" and f.status == "active"
               for f in fs.facts_about("用户"))
    assert any(f.object == "小王" and f.status == "superseded"
               for f in fs.facts_all("用户"))
    # 注入上下文包含事实李四
    assert "李四" in chat.last[1]["content"]
    # 事实权威化：已核实事实排在最前（先于原文片段）
    content = chat.last[1]["content"]
    assert "【事实（已核实）】用户的名字是李四" in content
    assert content.index("【事实（已核实）】") < content.index("我的名字是小王")
    assert ans == "李四"
    s.close()
    fs.close()


def test_agent_multi_session_lifecycle_chain(tmp_path):
    """真实多会话链（无 API）：教事实 → 重开问答 → 改名仲裁 → 生成。
    验证 SQLite 持久化 + 事实库状态跨会话保持一致。"""
    from codon_memory.facts import SemanticFactStore
    path = tmp_path / "lifecycle.db"
    embedder = HashEmbedder(dim=256)
    chat = RoutingChat(
        extract=[
            '[{"subject":"用户","predicate":"名字","object":"小王"}]',
            '[{"subject":"用户","predicate":"住在","object":"上海"}]',
            "[]",                       # 闲聊
            "[]",                       # 会话2提问（无新事实）
            '[{"subject":"用户","predicate":"名字","object":"小李"}]',
            "[]",                       # 会话3提问（无新事实）
        ],
        answers=["记住了", "记住了", "好的", "小王", "李四",
                 "小李", "根据记忆的方案"])

    # 会话 1：教 2 条事实 + 1 轮闲聊
    s1 = LocalMemoryStore(path, embedder=embedder)
    fs1 = SemanticFactStore(path, embedder=embedder)
    a1 = MemoryAgent(s1, chat, fact_store=fs1)
    a1.handle("我的名字是小王")
    a1.handle("我住在上海")
    a1.handle("今天天气不错")
    s1.close()
    fs1.close()

    # 会话 2：重开 → 跨会话提问
    s2 = LocalMemoryStore(path, embedder=embedder)
    fs2 = SemanticFactStore(path, embedder=embedder)
    a2 = MemoryAgent(s2, chat, fact_store=fs2)
    ans_name = a2.handle("我的名字是什么？")
    assert "小王" in chat.last[1]["content"]
    assert ans_name == "小王"

    # 会话 3：改名 → 冲突仲裁（新胜）→ 再问
    a2.handle("我的名字是李四")
    ans_new = a2.handle("我的名字是什么？")
    assert ans_new == "小李"
    assert any(f.object == "小李" and f.status == "active"
               for f in fs2.facts_all("用户"))
    assert any(f.object == "小王" and f.status == "superseded"
               for f in fs2.facts_all("用户"))

    # 会话 4：个性化生成（上下文含记忆事实）
    gen = a2.generate("规划一个周末活动方案")
    assert "钓鱼" in chat.last[1]["content"] or "上海" in chat.last[1]["content"]
    assert gen == "根据记忆的方案"
    s2.close()
    fs2.close()

    # 最终持久化校验：重开后状态不丢
    s3 = LocalMemoryStore(path, embedder=embedder)
    fs3 = SemanticFactStore(path, embedder=embedder)
    assert s3.stats()["tick"] == 6
    assert any(f.object == "小李" and f.status == "active"
               for f in fs3.facts_all("用户"))
    s3.close()
    fs3.close()
