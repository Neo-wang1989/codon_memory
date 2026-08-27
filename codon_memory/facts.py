"""精准语义记忆：事实抽取 + 佐证累积 + 冲突仲裁（SQLite 事实库）。

设计：
- 事实 = (subject, predicate, object)，结构化存储，可溯源到来源轮次；
- 佐证：同一事实多次出现 → mentions 累积、置信度上升（0.5 + 0.1×(提及-1)，封顶 0.95）；
- 冲突：同 subject+predicate 不同 object → LLM 仲裁（佐证多者/时间新者优先），
  败者标记 superseded 保留可追溯，胜者 active；
- 查询：recall_facts 按相关性 + 置信度返回 active 事实；facts_about 按实体精确查询。
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import torch

EXTRACT_PROMPT = """从下面这段用户的话中抽取关于用户（说话者）的确定事实，输出 JSON 数组。
每条格式：{"subject":"用户","predicate":"规范谓词","object":"值","qualifier":"上下文限定"}
要求：
- 第一人称"我/我的/我们"统一归一化为主语 "用户"；
- 第二人称"你/你的"（用户对助手说话）归一化为主语 "助手"；
- 谓词使用规范词表：名字、住在、喜欢、职业是、工作在、年龄是、有、计划等；
  同义表达归一到同一谓词（如 爱好/偏好 → 喜欢，姓名/叫 → 名字，居住/家在 → 住在）；
  注意区分：职业是（职业，如 医生）vs 工作在（工作地点，如 在星辰科技工作 → 工作在 星辰科技）；
- 否定句保留否定语义到 object（如 "我没有养狗" → object "没有养狗"；
  "不是所有项目都顺利" → object "不是所有都顺利"）；
- 感受/情绪类陈述保留完整词组（如 "开心又激动" 不要截断成 "开心"）；
- 比较句用 更喜欢/胜过（如 "与钓鱼相比我更喜欢徒步" → 更喜欢 徒步 胜过 钓鱼）；
- 若事实只在特定上下文成立，用 qualifier 注明（如 周末、工作中、一般；无限定则空字符串）；
- 只抽取确定陈述（名字、住址、喜好、职业、家庭成员、计划等），
  不抽取寒暄、问题、情绪、推测；
- 没有事实就输出 []。
用户的话：{text}
只输出 JSON 数组，不要其他文字。"""

ARBITRATE_PROMPT = """用户前后提供了两条矛盾的事实：
旧事实：{old}
新事实：{new}
判断哪条正确（新事实通常更新，但若旧事实被多次佐证而新事实仅一次，需谨慎）。
只输出 JSON：{{"winner": "old" 或 "new", "reason": "一句话理由"}}"""

ENTITY_EXTRACT_PROMPT = """从下面的长对话中抽取关于人物的确定事实，输出 JSON 数组。
每条：{"subject":"人物本名","predicate":"规范谓词","object":"值","qualifier":"时间或上下文"}
要求：
- subject 用人物本名（如 James、John）；
- 谓词规范：职业、工作在（工作地点）、住在、喜欢、养、上周去、生日在、付费、
  弹奏/玩、推荐、收养、计划、报名等；"在X工作"是工作地点，谓词用"工作在"，
  不要与"职业"混淆；
- 时间信息放 qualifier（如 "2021"、"去年"）；
- 只抽确定事实，不抽寒暄、情绪、推测；
- 输出紧凑 JSON（不要缩进换行），尽量完整。
对话如下：
{text}
只输出 JSON 数组。"""

PREDICATE_NORMALIZATION = {
    "姓名": "名字", "叫": "名字", "名字是": "名字",
    "偏好": "喜欢", "爱好": "喜欢", "喜爱": "喜欢",
    "居住": "住在", "居住于": "住在", "家在": "住在", "居住地": "住在",
    "职业": "职业是", "工作": "工作在",
    "年龄": "年龄是",
}
IDENTITY_PREDICATES = {"名字", "生日", "出生地", "国籍", "性别", "婚姻状况"}
ANNOTATION_MARKERS = ("改名", "现在", "目前", "以前", "后来", "已经", "刚刚")


def normalize_predicate(predicate: str) -> str:
    """同义谓词归一到规范词表。"""
    p = (predicate or "").strip()
    if p in PREDICATE_NORMALIZATION:
        return PREDICATE_NORMALIZATION[p]
    if p.endswith("是") and p[:-1] in PREDICATE_NORMALIZATION:
        return PREDICATE_NORMALIZATION[p[:-1]]
    return p


def normalize_qualifier(qualifier: str) -> str:
    """清理限定语：只保留上下文类限定（周末/工作时等），丢弃“改名后”类注释。"""
    q = (qualifier or "").strip()
    return "" if any(m in q for m in ANNOTATION_MARKERS) else q


@dataclass
class Fact:
    subject: str
    predicate: str
    object: str
    confidence: float = 0.5
    mentions: int = 1
    first_tick: int = 0
    last_tick: int = 0
    source_turn: str = ""
    status: str = "active"
    conflict_with: str = ""
    fact_id: str = ""
    qualifier: str = ""

    def text(self) -> str:
        base = f"{self.subject}的{self.predicate}是{self.object}"
        return f"{base}（{self.qualifier}）" if self.qualifier else base

    def text_en(self) -> str:
        """英文渲染（与多语言/原文问答评测对齐，避免中文模板稀释语义相似度）。"""
        base = f"{self.subject} {self.predicate} {self.object}"
        return f"{base} ({self.qualifier})" if self.qualifier else base


def extract_facts(text: str, chat: Callable[[List[dict]], str]) -> List[dict]:
    """用 LLM 从一句话中抽取事实（JSON 数组，容忍围栏/杂文本）。"""
    try:
        out = chat([{"role": "user",
                     "content": EXTRACT_PROMPT.replace("{text}", text)}],
                   thinking={"type": "disabled"})
    except TypeError:
        out = chat([{"role": "user",
                     "content": EXTRACT_PROMPT.replace("{text}", text)}])
    m = re.search(r"\[.*\]", out, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [d for d in data
            if isinstance(d, dict) and d.get("subject") and d.get("predicate")
            and d.get("object")]


def _parse_arbitration(out: str) -> Optional[str]:
    m = re.search(r"\"winner\"\s*:\s*\"(\w+)\"", out)
    return m.group(1) if m else None


def parse_facts_json(out: str) -> List[dict]:
    """容错解析 LLM 输出：先试整体 JSON 数组，失败则逐个对象解析。"""
    m = re.search(r"\[.*\]", out, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, list):
                out_list = []
                seen = set()
                for d in data:
                    if not (isinstance(d, dict) and d.get("subject")
                            and d.get("predicate") and d.get("object")):
                        continue
                    key = (d["subject"], d["predicate"], d["object"],
                           d.get("qualifier", ""))
                    if key in seen:
                        continue
                    seen.add(key)
                    out_list.append(d)
                    if len(out_list) >= 50:
                        break
                return out_list
        except json.JSONDecodeError:
            pass
    facts = []
    seen = set()
    for obj in re.finditer(r"\{[^{}]*\}", out):
        try:
            d = json.loads(obj.group(0))
        except json.JSONDecodeError:
            continue
        if (isinstance(d, dict) and d.get("subject")
                and d.get("predicate") and d.get("object")):
            key = (d["subject"], d["predicate"], d["object"],
                   d.get("qualifier", ""))
            if key in seen:
                continue
            seen.add(key)
            facts.append(d)
            if len(facts) >= 50:      # 防 LLM 重复刷屏撑爆输出
                break
    return facts


def extract_entity_facts(text: str, chat: Callable[[List[dict]], str],
                         max_tokens: int = 4000,
                         prompt: str = ENTITY_EXTRACT_PROMPT) -> List[dict]:
    """从长对话批量抽取人物事实（输出可能被截断 → 容错逐对象解析）。
    prompt 可替换为评测专用的英文抽取指令。"""
    messages = [{"role": "user",
                 "content": prompt.replace("{text}", text)}]
    try:
        out = chat(messages, max_tokens=max_tokens,
                   thinking={"type": "disabled"})
    except TypeError:
        try:
            out = chat(messages, max_tokens=max_tokens)
        except TypeError:
            out = chat(messages)
    return parse_facts_json(out)


class SemanticFactStore:
    """事实库：可与其他表共用同一 SQLite 文件（与记忆同文件归档）。"""

    def __init__(self, path: str | Path, embedder=None,
                 chat: Optional[Callable[[List[dict]], str]] = None,
                 use_llm_arbitration: bool = True,
                 decay_factor: float = 0.98,
                 confidence_floor: float = 0.3):
        self.path = str(path)
        self.embedder = embedder
        self.chat = chat
        self.use_llm_arbitration = use_llm_arbitration
        self.decay_factor = decay_factor
        self.confidence_floor = confidence_floor
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS facts (
                fact_id TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.5,
                mentions INTEGER NOT NULL DEFAULT 1,
                first_tick INTEGER NOT NULL,
                last_tick INTEGER NOT NULL,
                source_turn TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                conflict_with TEXT NOT NULL DEFAULT '',
                qualifier TEXT NOT NULL DEFAULT ''
            )
        """)
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_spo "
            "ON facts(subject, predicate, object)")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_status "
            "ON facts(status)")
        # 老库迁移：补 qualifier 列
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(facts)")}
        if "qualifier" not in cols:
            self._conn.execute(
                "ALTER TABLE facts ADD COLUMN qualifier TEXT NOT NULL DEFAULT ''")
        self._conn.commit()

    def add_turn(self, text: str, source_turn: str, tick: int,
                 chat: Optional[Callable[[List[dict]], str]] = None) -> List[str]:
        """从一句对话抽取事实并入库存证/仲裁，返回事实 id 列表。"""
        extractor = chat or self.chat
        if extractor is None:
            return []
        ids = []
        for f in extract_facts(text, extractor):
            ids.append(self.upsert(f["subject"], f["predicate"], f["object"],
                                   qualifier=f.get("qualifier", ""),
                                   source_turn=source_turn, tick=tick))
        return ids

    def upsert(self, subject: str, predicate: str, object: str,
               qualifier: str = "", source_turn: str = "", tick: int = 0) -> str:
        """佐证累积 / 冲突仲裁 / 新增，返回 fact_id。
        限定语不同（如 一般 vs 周末）视为不同上下文的事实，不构成冲突。"""
        predicate = normalize_predicate(predicate)
        qualifier = normalize_qualifier(qualifier)
        with self._lock:
            # 1) 同一事实已存在 → 佐证
            row = self._conn.execute(
                "SELECT fact_id, mentions, source_turn FROM facts "
                "WHERE subject=? AND predicate=? AND object=? AND qualifier=? "
                "AND status='active'",
                (subject, predicate, object, qualifier)).fetchone()
            if row:
                fid, mentions = row[0], row[1] + 1
                conf = self._base_confidence(mentions)
                src = f"{row[2]}+{source_turn}" if row[2] else source_turn
                self._conn.execute(
                    "UPDATE facts SET mentions=?, confidence=?, last_tick=?, "
                    "source_turn=? WHERE fact_id=?",
                    (mentions, conf, tick, src, fid))
                self._conn.commit()
                return fid

            # 2) 同 subject+predicate 不同 object → 冲突仲裁
            conflict = self._conn.execute(
                "SELECT fact_id, object, mentions, last_tick, qualifier FROM facts "
                "WHERE subject=? AND predicate=? AND object<>? AND status='active' "
                "AND (?=1 OR (qualifier=? OR (qualifier='' AND ?='')))",
                (subject, predicate, object,
                 1 if predicate in IDENTITY_PREDICATES else 0,
                 qualifier, qualifier)).fetchone()
            if conflict:
                return self._resolve_conflict(
                    subject, predicate, object, qualifier, conflict,
                    source_turn, tick)

            # 3) 全新事实
            fid = f"fact_{tick}_{abs(hash((subject, predicate, object))) % 10**8}"
            while self._conn.execute(
                    "SELECT 1 FROM facts WHERE fact_id=?", (fid,)).fetchone():
                fid += "_x"          # hash 碰撞兜底：追加后缀保证唯一
            self._conn.execute(
                "INSERT INTO facts (fact_id, subject, predicate, object, qualifier, "
                "confidence, mentions, first_tick, last_tick, source_turn, "
                "status, conflict_with) VALUES (?,?,?,?,?,0.5,1,?,?,?,'active','')",
                (fid, subject, predicate, object, qualifier, tick, tick, source_turn))
            self._conn.commit()
            return fid

    def _base_confidence(self, mentions: int) -> float:
        """基准置信度：0.5 + 0.1×(提及次数−1)，封顶 0.95。"""
        return min(0.95, 0.5 + 0.1 * (mentions - 1))

    def decay(self, tick: int) -> int:
        """事实衰减：长期未佐证的事实置信度按时间指数下降（有下限）。
        重新佐证会恢复基准置信度。返回受影响的事实数。"""
        rows = self._conn.execute(
            "SELECT fact_id, mentions, last_tick, confidence FROM facts "
            "WHERE status='active'").fetchall()
        updated = 0
        with self._lock:
            for fid, mentions, last_tick, _conf in rows:
                elapsed = max(0, tick - last_tick)
                new_conf = max(self.confidence_floor,
                               self._base_confidence(mentions)
                               * (self.decay_factor ** elapsed))
                self._conn.execute(
                    "UPDATE facts SET confidence=? WHERE fact_id=?",
                    (new_conf, fid))
                updated += 1
            self._conn.commit()
        return updated

    def _resolve_conflict(self, subject, predicate, object,
                          qualifier, conflict, source_turn, tick) -> str:
        old_fid, old_object, old_mentions, old_tick, old_qualifier = conflict
        new_fid = f"fact_{tick}_{abs(hash((subject, predicate, object))) % 10**8}"
        while self._conn.execute(
                "SELECT 1 FROM facts WHERE fact_id=?", (new_fid,)).fetchone():
            new_fid += "_x"          # hash 碰撞兜底：追加后缀保证唯一
        self._conn.execute(
            "INSERT INTO facts (fact_id, subject, predicate, object, qualifier, "
            "confidence, mentions, first_tick, last_tick, source_turn, "
            "status, conflict_with) VALUES (?,?,?,?,?,0.5,1,?,?,?,'active','')",
            (new_fid, subject, predicate, object, qualifier, tick, tick, source_turn))

        winner = "new"
        if self.use_llm_arbitration and self.chat is not None:
            old_text = f"{subject}的{predicate}是{old_object}"
            new_text = f"{subject}的{predicate}是{object}"
            try:
                out = self.chat([{"role": "user",
                                  "content": ARBITRATE_PROMPT.format(
                                      old=old_text, new=new_text)}],
                                thinking={"type": "disabled"})
            except TypeError:
                out = self.chat([{"role": "user",
                                  "content": ARBITRATE_PROMPT.format(
                                      old=old_text, new=new_text)}])
            winner = _parse_arbitration(out) or "new"
        else:
            # 确定性兜底：佐证多者胜；平局取新（时间优先）
            if old_mentions > 1:
                winner = "old"
        # 败者 superseded，双向记录冲突
        loser_fid = old_fid if winner == "new" else new_fid
        winner_fid = new_fid if winner == "new" else old_fid
        self._conn.execute(
            "UPDATE facts SET status='superseded', conflict_with=? "
            "WHERE fact_id=?", (winner_fid, loser_fid))
        self._conn.commit()
        return new_fid

    # ---------------- 查询 ----------------
    def recall_facts(self, query: str, top_k: int = 5) -> List[Fact]:
        """按相关性 + 置信度返回 active 事实。"""
        rows = self._conn.execute(
            "SELECT fact_id, subject, predicate, object, confidence, mentions, "
            "first_tick, last_tick, source_turn, status, conflict_with, qualifier "
            "FROM facts WHERE status='active'").fetchall()
        facts = [self._make_fact(r) for r in rows]
        if not facts:
            return []
        scores = [self._score(query, f) for f in facts]
        order = sorted(range(len(facts)), key=lambda i: scores[i], reverse=True)
        return [facts[i] for i in order[:top_k]]

    def recall_facts_en(self, query: str, top_k: int = 5) -> List[Fact]:
        """英文渲染召回：与 recall_facts 相同逻辑，但用 text_en 参与语义评分。"""
        rows = self._conn.execute(
            "SELECT fact_id, subject, predicate, object, confidence, mentions, "
            "first_tick, last_tick, source_turn, status, conflict_with, qualifier "
            "FROM facts WHERE status='active'").fetchall()
        facts = [self._make_fact(r) for r in rows]
        if not facts:
            return []
        if self.embedder is not None:
            qv = self.embedder.embed([query])[0]
            fvs = self.embedder.embed([f.text_en() for f in facts])
            sims = torch.cosine_similarity(fvs, qv.unsqueeze(0), dim=-1)
            scores = [float(s) + 0.4 * f.confidence
                      for s, f in zip(sims, facts)]
        else:
            scores = [self._score(query, f) for f in facts]
        order = sorted(range(len(facts)), key=lambda i: scores[i],
                       reverse=True)
        return [facts[i] for i in order[:top_k]]

    def facts_about(self, subject: str) -> List[Fact]:
        rows = self._conn.execute(
            "SELECT fact_id, subject, predicate, object, confidence, mentions, "
            "first_tick, last_tick, source_turn, status, conflict_with, qualifier "
            "FROM facts WHERE subject=? AND status='active'", (subject,)).fetchall()
        return [self._make_fact(r) for r in rows]

    def facts_all(self, subject: Optional[str] = None) -> List[Fact]:
        """全量事实（含 superseded），供审计/仲裁回溯。"""
        sql = ("SELECT fact_id, subject, predicate, object, confidence, mentions, "
               "first_tick, last_tick, source_turn, status, conflict_with, qualifier "
               "FROM facts")
        args: tuple = ()
        if subject is not None:
            sql += " WHERE subject=?"
            args = (subject,)
        sql += " ORDER BY last_tick"
        return [self._make_fact(r) for r in self._conn.execute(sql, args).fetchall()]

    def stats(self) -> dict:
        total = int(self._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0])
        active = int(self._conn.execute(
            "SELECT COUNT(*) FROM facts WHERE status='active'").fetchone()[0])
        conflicted = int(self._conn.execute(
            "SELECT COUNT(*) FROM facts WHERE status='superseded'").fetchone()[0])
        return {"facts": total, "active": active, "superseded": conflicted}

    def close(self) -> None:
        self._conn.close()

    # ---------------- 内部 ----------------
    def _score(self, query: str, f: Fact) -> float:
        if self.embedder is not None:
            qv = self.embedder.embed([query])[0]
            fv = self.embedder.embed([f.text()])[0]
            sim = float(torch.cosine_similarity(qv.unsqueeze(0),
                                                fv.unsqueeze(0)).item())
            return sim + 0.4 * f.confidence
        # 词法兜底：谓词命中 + 实体/值字符重合
        s = 0.0
        if f.predicate and f.predicate in query:
            s += 0.5
        if f.subject == "用户" and "我" in query:
            s += 0.3
        if f.subject in query:
            s += 0.3
        qset = set(query)
        s += 0.3 * len(qset & set(f.object)) / max(len(qset), 1)
        return s + 0.2 * f.confidence

    def _make_fact(self, r) -> Fact:
        return Fact(fact_id=r[0], subject=r[1], predicate=r[2], object=r[3],
                    confidence=r[4], mentions=r[5], first_tick=r[6],
                    last_tick=r[7], source_turn=r[8], status=r[9],
                    conflict_with=r[10], qualifier=r[11])
