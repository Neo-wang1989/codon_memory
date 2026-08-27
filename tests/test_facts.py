"""精准语义记忆测试：事实抽取、佐证累积、冲突仲裁、查询。"""

from codon_memory.facts import SemanticFactStore, extract_facts


def test_extract_facts_parses_json_fence():
    chat = lambda msgs: ('```json\n'
                         '[{"subject":"用户","predicate":"名字","object":"小王"}]\n'
                         '```')
    facts = extract_facts("我的名字是小王", chat)
    assert len(facts) == 1
    assert facts[0]["object"] == "小王"


def test_upsert_corroboration(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db")
    fid1 = fs.upsert("用户", "名字", "小王", tick=1)
    fid2 = fs.upsert("用户", "名字", "小王", tick=2)
    assert fid1 == fid2                      # 同一事实，佐证而非新建
    fact = fs.facts_about("用户")[0]
    assert fact.mentions == 2
    assert abs(fact.confidence - 0.6) < 1e-9
    fs.close()


def test_conflict_new_wins_on_tie(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db")
    fs.upsert("用户", "名字", "小王", tick=1)
    fs.upsert("用户", "名字", "李四", tick=2)   # 各佐证1次 → 新胜
    active = {f.object for f in fs.recall_facts("名字", top_k=10)}
    assert "李四" in active and "小王" not in active
    fs.close()


def test_conflict_old_wins_when_more_corroborated(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db")
    fs.upsert("用户", "名字", "小王", tick=1)
    fs.upsert("用户", "名字", "小王", tick=2)   # 旧事实佐证2次
    fs.upsert("用户", "名字", "李四", tick=3)   # 新事实仅1次 → 旧胜
    active = {f.object for f in fs.recall_facts("名字", top_k=10)}
    assert "小王" in active and "李四" not in active
    fs.close()


def test_conflict_llm_arbitration(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db", use_llm_arbitration=True)
    fs.chat = lambda msgs: '{"winner":"new","reason":"用户已改名"}'
    fs.upsert("用户", "名字", "小王", tick=1)
    fs.upsert("用户", "名字", "李四", tick=2)
    active = {f.object for f in fs.recall_facts("名字", top_k=10)}
    assert "李四" in active and "小王" not in active
    fs.close()


def test_recall_facts_active_only_and_stats(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db")
    fs.upsert("用户", "喜欢", "钓鱼", tick=1)
    fs.upsert("用户", "住在", "上海", tick=2)
    fs.upsert("用户", "名字", "小王", tick=3)
    fs.upsert("用户", "名字", "李四", tick=4)   # 小王被 superseded
    hits = fs.recall_facts("我的名字", top_k=10)
    assert all(f.status == "active" for f in hits)
    assert any(f.object == "李四" for f in hits)
    assert not any(f.object == "小王" for f in hits)
    stats = fs.stats()
    assert stats["active"] == 3 and stats["superseded"] == 1
    fs.close()


def test_qualifier_distinguishes_contexts(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db")
    fs.upsert("用户", "喜欢", "钓鱼", tick=1)
    fs.upsert("用户", "喜欢", "户外活动", qualifier="周末", tick=2)
    active = {f.object for f in fs.recall_facts("喜欢", top_k=10)}
    assert active == {"钓鱼", "户外活动"}       # 不同限定并存，不构成冲突
    assert fs.stats()["superseded"] == 0
    fs.close()


def test_same_qualifier_conflicts(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db")
    fs.upsert("用户", "名字", "小王", qualifier="一般", tick=1)
    fs.upsert("用户", "名字", "李四", qualifier="一般", tick=2)   # 同限定 → 冲突
    active = {f.object for f in fs.recall_facts("名字", top_k=10)}
    assert active == {"李四"}
    fs.close()


def test_predicate_normalization(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db")
    fs.upsert("用户", "爱好", "钓鱼", tick=1)
    fs.upsert("用户", "喜欢", "钓鱼", tick=2)    # "爱好"归一为"喜欢" → 佐证同一事实
    facts = fs.facts_about("用户")
    assert len(facts) == 1
    assert facts[0].predicate == "喜欢"
    assert facts[0].mentions == 2
    fs.close()


def test_annotation_qualifier_normalized_and_identity_conflicts(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db")
    fs.upsert("用户", "名字", "小王", tick=1)
    # “改名后”类注释被清为无限定 → 与旧名字构成冲突
    fs.upsert("用户", "名字", "李四", qualifier="改名后", tick=2)
    active = {f.object for f in fs.recall_facts("名字", top_k=10)}
    assert active == {"李四"}
    assert fs.stats()["superseded"] == 1
    fs.close()


def test_identity_predicate_conflicts_regardless_of_qualifier(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db")
    fs.upsert("用户", "名字", "小王", qualifier="一般", tick=1)
    fs.upsert("用户", "名字", "李四", qualifier="现在", tick=2)
    active = {f.object for f in fs.recall_facts("名字", top_k=10)}
    assert active == {"李四"}      # 身份类谓词：限定不同也冲突
    fs.close()


def test_decay_reduces_confidence(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db")
    fs.upsert("用户", "喜欢", "钓鱼", tick=1)          # conf 0.5
    fs.decay(tick=30)                                 # 29 个 tick 未佐证
    fact = fs.facts_about("用户")[0]
    assert fact.confidence < 0.5
    assert fact.confidence >= fs.confidence_floor
    fs.close()


def test_corroboration_recovers_confidence(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db")
    fs.upsert("用户", "喜欢", "钓鱼", tick=1)
    fs.decay(tick=50)
    assert fs.facts_about("用户")[0].confidence < 0.4
    fs.upsert("用户", "喜欢", "钓鱼", tick=50)         # 重新佐证 → 恢复基准
    fact = fs.facts_about("用户")[0]
    assert fact.mentions == 2
    assert abs(fact.confidence - 0.6) < 1e-9
    fs.close()


def test_confidence_converges_and_caps(tmp_path):
    fs = SemanticFactStore(tmp_path / "f.db")
    for i in range(1, 7):
        fs.upsert("用户", "喜欢", "钓鱼", tick=i)
    fact = fs.facts_about("用户")[0]
    assert fact.mentions == 6
    assert abs(fact.confidence - 0.95) < 1e-9         # 0.5+0.1×5 封顶
    fs.close()


def test_evidence_gate_blocks_unsupported_and_passes_supported(tmp_path):
    from codon_memory.facts import SemanticFactStore
    from codon_memory.interface import HashEmbedder
    from codon_memory.locomo_facts import (REFUSAL_EVIDENCE, evidence_score,
                                           gated_answer)
    emb = HashEmbedder(dim=256)
    fs = SemanticFactStore(tmp_path / "gate.db", embedder=emb)
    fs.upsert("用户", "住在", "上海", tick=0)
    sim_hi, _ = evidence_score(fs, "用户住在哪个城市？")
    sim_lo, _ = evidence_score(fs, "用户最喜欢的运动是什么？")
    assert sim_hi > sim_lo
    threshold = (sim_hi + sim_lo) / 2

    calls = []

    def chat(messages):
        calls.append(messages)
        return "上海"

    ans_lo, _, answered = gated_answer(chat, fs, "用户最喜欢的运动是什么？",
                                       threshold=threshold)
    assert not answered
    assert ans_lo == REFUSAL_EVIDENCE
    assert len(calls) == 0            # 门控拦截时不调用 LLM
    ans_hi, _, answered2 = gated_answer(chat, fs, "用户住在哪个城市？",
                                        threshold=threshold)
    assert answered2
    assert ans_hi == "上海"
    assert len(calls) == 1
