"""本地持久化记忆库（SQLite）：单文件、增量写入、遗忘淘汰 + 永久记忆。

设计要点：
- 向量与元数据同表存 BLOB，单文件全事务，规避双文件一致性问题；
- **遗忘淘汰**：容量上限 + 强度衰减（置信度 + 0.5×优先级 − 0.002×年龄）
  + 家族均衡（每族保底/上限），保证数据不会无限扩大；
- **使用频率 → 永久记忆**：访问达阈值自动"固化"为永久记忆（免于淘汰），
  设永久上限并自动降级最弱永久记忆，数据依然有界；
- **可配置上限接口**：所有上限/权重集中在 :class:`MemoryLimits`，
  支持 JSON 持久化与运行时 ``set_limits()`` 热调整（下调立即触发淘汰/降级），
  方便硬件资源升级后调参；
- 显式门控：``recall_recent`` 目标被淘汰/不存在时返回 None（不编造）；
- 接口与 :class:`codon_memory.interface.CodonMemory` 兼容。

路径与归档：
- 默认路径 ``data/memory.db``（项目根下，可用 ``MemoryLimits.store_path`` 或构造参数覆盖）；
- 嵌入器配置（类型/模型/维度）随记忆一起归档进 SQLite meta 表，
  重开时校验一致性——嵌入器不匹配且库非空时拒绝打开，防止检索空间错乱。

用法::

    from codon_memory.local_store import LocalMemoryStore, MemoryLimits
    store = LocalMemoryStore()                          # 默认 data/memory.db
    store = LocalMemoryStore(limits=MemoryLimits(max_size=1024,
                                                 store_path="data/mem.db"))
    store.remember("用户住在上海")
    store.close()
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .interface import HashEmbedder, RecallHit, TextEmbedder
try:
    from .ann import FAISS_AVAILABLE, FaissIndex
except Exception:                       # pragma: no cover
    FAISS_AVAILABLE = False
    FaissIndex = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORE_PATH = PROJECT_ROOT / "data" / "memory.db"
_SELECT = ("memory_id, text, source, memory_type, family, timestamp, "
           "confidence, priority, access_count, permanent, last_access, vec")


def _resolve_store_path(path: str | Path | None) -> Path:
    """路径解析：绝对路径直接用；相对路径相对项目根解析，保证落位稳定。"""
    if path is None:
        return DEFAULT_STORE_PATH
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def embedder_identity(embedder) -> dict:
    """提取嵌入器身份（类型/模型/维度），用于记忆文件归档与一致性校验。"""
    cls = type(embedder).__name__
    if cls == "HashEmbedder":
        model = f"ngram{embedder.ngram}"
    elif cls == "OllamaEmbedder":
        model = embedder.model_name
    elif cls == "SentenceTransformerEmbedder":
        model = embedder.model_name
    elif cls == "ApiEmbedder":
        model = embedder.model
    else:
        model = (getattr(embedder, "model_name", None)
                 or getattr(embedder, "model", None) or "")
    dim = int(getattr(embedder, "dim", 0))
    return {"type": cls, "model": str(model), "dim": dim,
            "identity": f"{cls}|{model}|{dim}"}


@dataclass
class MemoryLimits:
    """本地记忆库的上限与权重配置（可 JSON 持久化、运行时热调整）。"""
    store_path: str = "data/memory.db"      # 记忆库文件路径（可被构造参数覆盖）
    max_size: int = 1024                    # 记忆总量上限（硬件升级可调大）
    min_per_family: int = 2                 # 每家族保底条数
    max_per_family: int = 8                 # 每家族上限条数
    max_permanent: Optional[int] = None     # 永久记忆上限（None=自动 max(8, max_size//10)）
    access_bonus: float = 0.05              # 每次访问的强度加成
    access_cap: int = 20                    # 访问计数计入强度的上限
    promote_threshold: int = 5              # 访问达此阈值固化为永久
    min_similarity: float = 0.0             # 检索相似度下限

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8-sig")

    @classmethod
    def from_json(cls, path: str | Path) -> "MemoryLimits":
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class _Row:
    memory_id: str
    text: str
    source: str
    memory_type: str
    family: Optional[int]
    timestamp: int
    confidence: float
    priority: float
    access_count: int
    permanent: int
    last_access: int
    vec: torch.Tensor


class LocalMemoryStore:
    """SQLite 本地记忆库（带遗忘淘汰与永久记忆，容量有界）。"""

    def __init__(self, path: str | Path | None = None,
                 embedder: Optional[TextEmbedder] = None,
                 encoder=None,
                 limits: Optional[MemoryLimits] = None,
                 hierarchy=None,
                 ann: bool = True,
                 ann_threshold: int = 20000,
                 readonly: bool = False,
                 **legacy_kwargs):
        # 路径优先级：显式 path > limits.store_path > 默认 data/memory.db
        if limits is None:
            limits = MemoryLimits(**legacy_kwargs)
        if path is None:
            path = limits.store_path
        self.path = str(_resolve_store_path(path))
        self.embedder = embedder or HashEmbedder()
        self.encoder = encoder
        self.limits = limits
        self.hierarchy = hierarchy
        self.ann_threshold = ann_threshold
        self.readonly = readonly
        self._tick = 0
        self._lock = threading.Lock()

        if self.readonly:
            uri = "file:" + str(self.path).replace("\\", "/") + "?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True,
                                         check_same_thread=False)
        else:
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT '',
                    memory_type TEXT NOT NULL DEFAULT 'episodic',
                    family INTEGER,
                    member INTEGER,
                    timestamp INTEGER NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.9,
                    priority REAL NOT NULL DEFAULT 1.0,
                    age INTEGER NOT NULL DEFAULT 0,
                    conflict_flag INTEGER NOT NULL DEFAULT 0,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    last_access INTEGER NOT NULL DEFAULT 0,
                    permanent INTEGER NOT NULL DEFAULT 0,
                    vec BLOB
                )
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY, value INTEGER
                )
            """)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ts ON memories(timestamp)")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_fam ON memories(family)")
            self._conn.commit()
            self._migrate()
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key='tick'").fetchone()
        self._tick = int(row[0]) if row and row[0] is not None else 0
        if not self.readonly:
            self._sync_embedder_identity(self.embedder)
            self._sync_hierarchy(self.hierarchy)
        self._init_ann(ann)

    def _init_ann(self, enabled: bool) -> None:
        """初始化 FAISS 索引（打开库时从 SQLite 行重建，十万级 <1s）。"""
        self.ann_index = None
        self._ann_seq = 0
        self._ann_id_to_mem: Dict[int, str] = {}
        self._ann_mem_to_id: Dict[str, int] = {}
        if not enabled or not FAISS_AVAILABLE or self.embedder is None:
            return
        try:
            self.ann_index = FaissIndex(self.embedder.dim)
            rows = self._fetch_all()
            if rows:
                vecs = torch.stack([r.vec for r in rows]).numpy()
                ids = list(range(len(rows)))
                self.ann_index.rebuild(ids, vecs)
                for rid, row in zip(ids, rows):
                    self._ann_id_to_mem[rid] = row.memory_id
                    self._ann_mem_to_id[row.memory_id] = rid
                self._ann_seq = len(rows)
        except Exception:
            self.ann_index = None          # 索引失败降级暴力检索

    def _ann_add(self, memory_id: str, vec) -> None:
        if self.ann_index is None:
            return
        rid = self._ann_seq
        self._ann_seq += 1
        v = np.asarray(vec.detach().cpu().numpy(), dtype=np.float32).reshape(1, -1)
        self.ann_index.add([rid], v)
        self._ann_id_to_mem[rid] = memory_id
        self._ann_mem_to_id[memory_id] = rid

    def _sync_hierarchy(self, hierarchy) -> None:
        """层级锚点归档：与记忆文件绑定（指纹校验 + 路径存档）。
        打开时若未传入锚点但文件有存档，则自动加载。"""
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key='hierarchy'").fetchone()
        if hierarchy is not None:
            fp = hierarchy.fingerprint()
            if row:
                saved = json.loads(row[0])
                if self._count() > 0 and saved.get("fp") != fp:
                    raise ValueError(
                        f"层级锚点与记忆文件不匹配：文件记录 {saved.get('fp')[:8]}，"
                        f"当前 {fp[:8]}。请使用当初写入的锚点。")
            else:
                from .hierarchy import HierarchyAnchors
                path = PROJECT_ROOT / "data" / f"hierarchy_anchors_{fp[:8]}.npz"
                hierarchy.save(path)
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) "
                    "VALUES ('hierarchy', ?)",
                    (json.dumps({"path": str(path), "fp": fp}),))
                self._conn.commit()
            self.hierarchy = hierarchy
        elif row:
            saved = json.loads(row[0])
            path = Path(saved["path"])
            if not path.exists():
                raise ValueError(
                    f"记忆文件登记了层级锚点 {path}，但文件缺失；"
                    f"请提供该锚点或删除记忆文件重建。")
            from .hierarchy import HierarchyAnchors
            self.hierarchy = HierarchyAnchors.load(path)
            if self.hierarchy.fingerprint() != saved["fp"]:
                raise ValueError("层级锚点文件被篡改或损坏（指纹不一致）。")

    def _sync_embedder_identity(self, embedder) -> None:
        """把嵌入器配置归档进 meta 表；重开时校验一致性，防止检索空间错乱。"""
        ident = embedder_identity(embedder)
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key='embedder'").fetchone()
        if row:
            saved = json.loads(row[0])
            if self._count() > 0 and saved.get("identity") != ident["identity"]:
                raise ValueError(
                    f"嵌入器与记忆文件不匹配：文件记录 {saved.get('identity')}，"
                    f"当前 {ident['identity']}。请使用当初写入的嵌入器，"
                    f"或删除记忆文件重建。")
        else:
            self._conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedder', ?)",
                (json.dumps(ident),))
            self._conn.commit()

    def _migrate(self) -> None:
        """老库补列：access_count / last_access / permanent。"""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(memories)")}
        for col, ddl in (
            ("access_count", "INTEGER NOT NULL DEFAULT 0"),
            ("last_access", "INTEGER NOT NULL DEFAULT 0"),
            ("permanent", "INTEGER NOT NULL DEFAULT 0"),
        ):
            if col not in cols:
                self._conn.execute(f"ALTER TABLE memories ADD COLUMN {col} {ddl}")
        self._conn.commit()

    # ---------------- 可配置接口 ----------------
    def set_limits(self, **updates) -> dict:
        """运行时调整上限/权重，立即生效。
        下调容量/家族上限/永久上限会立刻触发淘汰或降级。"""
        if self.readonly:
            raise RuntimeError("只读模式下不允许调整上限")
        with self._lock:
            for key, value in updates.items():
                if not hasattr(self.limits, key):
                    raise KeyError(f"未知上限配置: {key}")
                setattr(self.limits, key, value)
            self._enforce_family_caps()
            self._promote_eligible()
            self._evict()
            return self.stats()

    def limits_info(self) -> dict:
        """当前生效的上限/权重配置。"""
        return asdict(self.limits)

    def save_limits(self, path: str | Path) -> None:
        """把当前上限配置持久化到 JSON（便于硬件升级后复用/迁移）。"""
        self.limits.to_json(path)

    # ---------------- 写入 ----------------
    def remember(self, text: str, source: str = "user",
                 meta: Optional[dict] = None) -> str:
        """存入一条记忆（触发遗忘淘汰），返回 memory_id。"""
        if self.readonly:
            raise RuntimeError("只读模式下不允许写入记忆")
        with self._lock:
            self._tick += 1
            tick = self._tick
            m = meta or {}
            obs = self.embedder.embed([text])[0]
            if m.get("family") is None and self.hierarchy is not None:
                fam, mem = self.hierarchy.assign(obs.unsqueeze(0))
                m = {**m, "family": int(fam[0]), "member": int(mem[0])}
            if self.encoder is not None:
                main, _ = self.encoder(obs.unsqueeze(0))
                main = main[0]
            else:
                main = F.normalize(obs, dim=-1)
            memory_id = f"mem_{tick}"
            self._conn.execute(
                "INSERT INTO memories (memory_id, text, source, memory_type, "
                "family, member, timestamp, confidence, priority, age, "
                "conflict_flag, vec) VALUES (?,?,?,?,?,?,?,?,?,0,0,?)",
                (memory_id, text, source, m.get("memory_type", "episodic"),
                 m.get("family"), m.get("member"), tick,
                 float(m.get("confidence", 0.9)), float(m.get("priority", 1.0)),
                 main.numpy().tobytes()),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('tick', ?)",
                (tick,))
            self._conn.commit()
            self._ann_add(memory_id, main)
            self._evict()
            return memory_id

    # ---------------- 读取 ----------------
    def recall(self, query: str, top_k: int = 5,
               min_similarity: Optional[float] = None) -> List[RecallHit]:
        """内容检索：与查询语义最相近的记忆。"""
        threshold = (self.limits.min_similarity
                     if min_similarity is None else min_similarity)
        q = self.embedder.embed([query])[0]
        if self.encoder is not None:
            q, _ = self.encoder(q.unsqueeze(0))
            q = q[0]
        with self._lock:
            if (self.ann_index is not None
                    and self.ann_index.size >= self.ann_threshold):
                q_np = q.detach().cpu().numpy().astype(np.float32)
                n_cand = min(self.ann_index.size, max(top_k * 8, 64))
                ids, sims = self.ann_index.search(q_np, n_cand)
                hits = []
                for rid, s in zip(ids.tolist(), sims.tolist()):
                    if s < threshold:
                        continue
                    mid = self._ann_id_to_mem.get(int(rid))
                    if mid is None:
                        continue
                    row = self._conn.execute(
                        f"SELECT {_SELECT} FROM memories WHERE memory_id=?",
                        (mid,)).fetchone()
                    if row is None:
                        continue
                    hits.append(self._row_to_hit(self._make_row(row), s))
                    if len(hits) >= top_k:
                        break
                self._bump_access([h.memory_id for h in hits])
                return hits
            rows = self._fetch_all()
            if not rows:
                return []
            mat = torch.stack([r.vec for r in rows])
            sims = torch.cosine_similarity(mat, q.unsqueeze(0), dim=-1)
            hits = []
            for i in torch.argsort(sims, descending=True)[:top_k].tolist():
                s = sims[i].item()
                if s < threshold:
                    continue
                hits.append(self._row_to_hit(rows[i], s))
            # 使用频率：被检索命中的记忆累积访问计数（可固化为永久记忆）
            self._bump_access([h.memory_id for h in hits])
            return hits

    def recent(self, k: int = 5) -> List[RecallHit]:
        """最近 k 条记忆（时间通道，供上下文注入）。"""
        rows = self._conn.execute(
            f"SELECT {_SELECT} FROM memories ORDER BY timestamp DESC LIMIT ?",
            (k,)).fetchall()
        return [self._row_to_hit(self._make_row(r), 1.0) for r in rows]

    def recall_recent(self, lag: int = 1) -> Optional[RecallHit]:
        """精确时序回忆：lag 步前那条记忆。
        被淘汰/不存在时返回 None（显式门控，不编造）。"""
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_SELECT} FROM memories WHERE timestamp = ?",
                (self._tick - lag,)).fetchone()
            if row is None:
                return None
            hit = self._row_to_hit(self._make_row(row), 1.0)
            self._bump_access([hit.memory_id])
            return hit

    # ---------------- 遗忘淘汰（核心） ----------------
    def _evict(self) -> None:
        """容量有界：家族上限 + 全局最弱淘汰；永久记忆免于淘汰。"""
        self._enforce_family_caps()
        rows = self._fetch_all()
        while self._count() > self.limits.max_size:
            protected = set()
            if self.limits.min_per_family and self.limits.min_per_family > 0:
                fam_rows: Dict[Optional[int], List[_Row]] = {}
                for r in rows:
                    fam_rows.setdefault(r.family, []).append(r)
                for items in fam_rows.values():
                    evictable = [it for it in items if not it.permanent]
                    evictable.sort(key=self._strength, reverse=True)
                    protected.update(
                        item.memory_id
                        for item in evictable[:self.limits.min_per_family])
            candidates = [r for r in rows
                          if r.memory_id not in protected and not r.permanent]
            if not candidates:
                # 极端情况：全部受保护/永久 → 降级最弱永久后删除，保证容量有界
                weakest_perm = min(
                    [r for r in rows if r.permanent],
                    key=self._strength, default=None)
                if weakest_perm is not None:
                    self._conn.execute(
                        "UPDATE memories SET permanent=0 WHERE memory_id=?",
                        (weakest_perm.memory_id,))
                    self._conn.commit()
                    candidates = [r for r in rows
                                  if r.memory_id == weakest_perm.memory_id]
            if not candidates:
                break
            weakest = min(candidates, key=self._strength)
            self._delete_ids([weakest.memory_id])
            rows = [r for r in rows if r.memory_id != weakest.memory_id]

    def _enforce_family_caps(self) -> None:
        """每家族不超过 max_per_family 条（永久优先保留，极端时也裁永久）。"""
        if not (self.limits.max_per_family and self.limits.max_per_family > 0):
            return
        rows = self._fetch_all()
        fam_rows: Dict[Optional[int], List[_Row]] = {}
        for r in rows:
            fam_rows.setdefault(r.family, []).append(r)
        for fam, items in fam_rows.items():
            if fam is None:
                continue   # 无家族标签的记忆不施加家族上限
            over = len(items) - self.limits.max_per_family
            if over <= 0:
                continue
            evictable = [it for it in items if not it.permanent]
            evictable.sort(key=self._strength, reverse=True)
            to_delete = [item.memory_id for item in evictable[-over:]]
            remaining = over - len(to_delete)
            if remaining > 0:   # 非永久不够，裁最弱永久
                perms = sorted([it for it in items if it.permanent],
                               key=self._strength, reverse=True)
                to_delete.extend(item.memory_id for item in perms[-remaining:])
            self._delete_ids(to_delete)

    def _strength(self, r: _Row) -> float:
        """记忆强度：置信度 + 0.5×优先级 + 访问加成 − 0.002×年龄。
        经常被使用（访问计数高）的记忆更强、更难被淘汰。"""
        age = max(0, self._tick - r.timestamp)
        return (r.confidence + 0.5 * r.priority
                + self.limits.access_bonus
                * min(r.access_count, self.limits.access_cap)
                - 0.002 * age)

    # ---------------- 巩固 ----------------
    def consolidate(self) -> dict:
        """刷新年龄；有家族标签时生成家族语义原型（每族至多一条，默认为永久）。"""
        if self.readonly:
            raise RuntimeError("只读模式下不允许巩固")
        with self._lock:
            self._conn.execute(
                "UPDATE memories SET age = ? - timestamp", (self._tick,))
            rows = self._fetch_all()
            fam_rows: Dict[int, List[_Row]] = {}
            for r in rows:
                if r.family is not None and r.memory_type == "episodic":
                    fam_rows.setdefault(r.family, []).append(r)
            semantic = 0
            for fam, items in fam_rows.items():
                if len(items) < 3:
                    continue
                if any(r.memory_type == "semantic" and r.family == fam
                       for r in rows):
                    continue
                avg = F.normalize(
                    torch.mean(torch.stack([r.vec for r in items]), dim=0), dim=-1)
                mid = f"sem_{fam}_{self._tick}"
                conf = sum(r.confidence for r in items) / len(items)
                self._conn.execute(
                    "INSERT INTO memories (memory_id, text, source, memory_type, "
                    "family, member, timestamp, confidence, priority, age, "
                    "conflict_flag, access_count, last_access, permanent, vec) "
                    "VALUES (?,?,?,?,?,?,?,?,?,0,0,0,0,1,?)",
                    (mid, f"[语义原型] family={fam}", "recombination", "semantic",
                     fam, None, self._tick, conf, 0.6, avg.numpy().tobytes()),
                )
                self._ann_add(mid, avg)
                semantic += 1
            self._conn.commit()
            self._promote_eligible()
            self._evict()
            return {"semantic_created": semantic,
                    "size": self._count(),
                    "tick": self._tick}

    # ---------------- 永久记忆（固化） ----------------
    def promote(self, memory_id: str) -> bool:
        """手动把一条记忆标记为永久（agent/LLM 可显式固化重要记忆）。"""
        if self.readonly:
            raise RuntimeError("只读模式下不允许固化")
        with self._lock:
            cur = self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE memory_id=?", (memory_id,))
            if cur.fetchone()[0] == 0:
                return False
            self._conn.execute(
                "UPDATE memories SET access_count = MAX(access_count, ?), "
                "permanent=1 WHERE memory_id=?",
                (self.limits.promote_threshold, memory_id))
            self._conn.commit()
            self._promote_eligible()
            return True

    def forget(self, memory_id: str) -> bool:
        """显式删除一条记忆（永久记忆也可删）。"""
        if self.readonly:
            raise RuntimeError("只读模式下不允许删除")
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM memories WHERE memory_id=?", (memory_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ---------------- 统计 / 生命周期 ----------------
    def stats(self) -> dict:
        perm = int(self._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE permanent=1").fetchone()[0])
        return {"size": self._count(),
                "max_size": self.limits.max_size,
                "tick": self._tick,
                "total_remembered": self._tick,
                "permanent": perm,
                "max_permanent": self._max_permanent()}

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------------- 内部 ----------------
    def _count(self) -> int:
        return int(self._conn.execute(
            "SELECT COUNT(*) FROM memories").fetchone()[0])

    def _fetch_all(self) -> List[_Row]:
        return [self._make_row(r) for r in self._conn.execute(
            f"SELECT {_SELECT} FROM memories ORDER BY timestamp").fetchall()]

    def _make_row(self, r) -> _Row:
        return _Row(
            memory_id=r[0], text=r[1], source=r[2], memory_type=r[3],
            family=r[4], timestamp=int(r[5]), confidence=float(r[6]),
            priority=float(r[7]), access_count=int(r[8]),
            permanent=int(r[9]), last_access=int(r[10]),
            vec=torch.from_numpy(np.frombuffer(r[11], dtype="float32").copy()),
        )

    def _max_permanent(self) -> int:
        """永久记忆上限：显式指定或自动 = max(8, max_size // 10)。"""
        if self.limits.max_permanent is not None:
            return max(1, self.limits.max_permanent)
        return max(8, self.limits.max_size // 10)

    def _bump_access(self, ids: List[str]) -> None:
        """累加访问计数并刷新最近访问时间，达到阈值自动固化。"""
        if not ids or self.readonly:
            return
        for mid in ids:
            self._conn.execute(
                "UPDATE memories SET access_count = access_count + 1, "
                "last_access = ? WHERE memory_id = ?", (self._tick, mid))
        self._conn.commit()
        self._promote_eligible()

    def _promote_eligible(self) -> None:
        """访问达阈值的记忆固化为永久；超出上限则降级最弱的永久记忆。"""
        cap = self._max_permanent()
        self._conn.execute(
            "UPDATE memories SET permanent=1 "
            "WHERE permanent=0 AND access_count >= ?",
            (self.limits.promote_threshold,))
        while True:
            cnt = int(self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE permanent=1").fetchone()[0])
            if cnt <= cap:
                break
            weak = self._conn.execute(
                "SELECT memory_id FROM memories WHERE permanent=1 "
                "ORDER BY access_count ASC, last_access ASC LIMIT 1").fetchone()
            if weak is None:
                break
            self._conn.execute(
                "UPDATE memories SET permanent=0 WHERE memory_id=?",
                (weak[0],))
        self._conn.commit()

    def _delete_ids(self, ids: List[str]) -> None:
        if not ids:
            return
        if self.ann_index is not None:
            rid_to_del = [self._ann_mem_to_id[mid] for mid in ids
                          if mid in self._ann_mem_to_id]
            self.ann_index.remove(rid_to_del)
            for mid in ids:
                self._ann_mem_to_id.pop(mid, None)
            for rid in rid_to_del:
                self._ann_id_to_mem.pop(rid, None)
        placeholders = ",".join("?" * len(ids))
        self._conn.execute(
            f"DELETE FROM memories WHERE memory_id IN ({placeholders})", ids)
        self._conn.commit()

    def _row_to_hit(self, r: _Row, similarity: float) -> RecallHit:
        return RecallHit(
            text=r.text, memory_id=r.memory_id, timestamp=r.timestamp,
            similarity=similarity, source=r.source,
            meta={"memory_type": r.memory_type, "family": r.family},
        )


def main(argv=None) -> None:
    """演示遗忘淘汰与可配置上限：小容量下持续写入，观察容量有界与固化。"""
    import argparse
    import os
    import sys
    import tempfile

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="本地记忆库遗忘淘汰演示")
    parser.add_argument("--path", type=str,
                        default=tempfile.gettempdir()
                        + f"/memory_demo_{os.getpid()}.db")
    parser.add_argument("--max-size", type=int, default=5)
    parser.add_argument("--config", type=str, default=None,
                        help="MemoryLimits JSON 配置文件")
    args = parser.parse_args(argv)

    limits = (MemoryLimits.from_json(args.config)
              if args.config else MemoryLimits(max_size=args.max_size))
    limits.promote_threshold = 3
    store = LocalMemoryStore(args.path, limits=limits)
    print("上限配置:", store.limits_info())
    for i in range(15):
        store.remember(f"第{i}条记忆: 关于主题{i % 3}的内容")
    for _ in range(4):
        store.recall("主题2 内容", top_k=2)
    for i in range(15, 40):
        store.remember(f"第{i}条记忆: 灌水内容{i % 5}")
    print("===== 本地记忆库演示（容量有界 + 固化） =====")
    print("统计:", store.stats())
    print("库内记忆:")
    for h in store.recent(store.limits.max_size):
        print(f"  t{h.timestamp}: {h.text}")
    print("永久记忆数:", store.stats()["permanent"])
    print("回忆'主题2'(固化后仍可检索):",
          [h.text for h in store.recall("主题2 内容", top_k=2)])
    # 演示热调整：模拟硬件升级，容量翻倍并保存配置
    store.set_limits(max_size=10)
    cfg_path = tempfile.gettempdir() + "/memory_limits.json"
    store.save_limits(cfg_path)
    print("热调整后统计:", store.stats())
    print("配置已保存:", cfg_path)
    store.close()


if __name__ == "__main__":
    main()
