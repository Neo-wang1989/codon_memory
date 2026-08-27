"""里程碑 2：无监督层级发现 —— 用聚类伪标签替代人工家族标签。

目标：让"家族"不再依赖人工标注（20 Newsgroups 的类别），而是从文本嵌入中
无监督地发现两级结构（家族 + 家族内成员），再以伪标签驱动编码器家族对齐训练
与家族均衡记忆库，使整个记忆管线脱离人工标签。

模块组成：
- discover_hierarchy: 两层级聚类（家族 kmeans/agglomerative + 族内成员 kmeans）；
- hierarchy_quality / purity: 与真标签对照的层级质量（仅诊断用，管线本身不依赖）；
- majority_map: 伪家族 → 多数真类别映射（语义迁移评估）；
- PseudoLabelData: RealNewsgroupData 的伪标签包装，采样接口不变，真标签保留。

用法：python -m codon_memory.hierarchy_eval --embed tfidf --em-iters 2
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def _as_np(emb) -> np.ndarray:
    if isinstance(emb, torch.Tensor):
        return emb.detach().cpu().numpy()
    return np.asarray(emb)


def discover_hierarchy(emb, n_families: int = 20,
                       members_per_family: int = 4, seed: int = 0,
                       method: str = "kmeans") -> Tuple[np.ndarray, np.ndarray]:
    """两层级聚类发现 (家族, 成员) 伪标签。
    家族层：MiniBatchKMeans（可扩展，18k 文档秒级）或 agglomerative（小数据层级树）；
    成员层：家族内 MiniBatchKMeans（样本不足时取模兜底）。"""
    X = _as_np(emb)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    if method == "agglomerative":
        fam = AgglomerativeClustering(n_clusters=n_families,
                                      linkage="ward").fit_predict(X)
    else:
        fam = MiniBatchKMeans(n_clusters=n_families, random_state=seed,
                              batch_size=min(1024, len(X)),
                              n_init=3).fit_predict(X)
    mem = np.zeros(len(X), dtype=np.int64)
    for f in range(n_families):
        idx = np.where(fam == f)[0]
        if len(idx) < members_per_family:
            mem[idx] = np.arange(len(idx)) % members_per_family
        else:
            km = MiniBatchKMeans(n_clusters=members_per_family,
                                 random_state=seed,
                                 batch_size=min(512, len(idx)), n_init=3)
            mem[idx] = km.fit_predict(X[idx])
    return fam.astype(np.int64), mem.astype(np.int64)


def purity(pred, true) -> float:
    """聚类纯度：每个簇多数类样本占比（按样本加权）。"""
    pred = np.asarray(pred)
    true = np.asarray(true)
    total = 0.0
    for c in np.unique(pred):
        mask = pred == c
        if mask.sum() == 0:
            continue
        _, counts = np.unique(true[mask], return_counts=True)
        total += float(counts.max())
    return total / len(pred)


def hierarchy_quality(fam_pred, fam_true, mem_pred=None,
                      mem_true=None) -> Dict:
    """伪层级 vs 真标签的质量（诊断指标，管线运行不依赖）。"""
    fp = np.asarray(fam_pred)
    ft = np.asarray(fam_true)
    out: Dict = {
        "nmi": float(normalized_mutual_info_score(ft, fp)),
        "ari": float(adjusted_rand_score(ft, fp)),
        "purity": purity(fp, ft),
    }
    if mem_pred is not None and mem_true is not None:
        out["member_nmi"] = float(
            normalized_mutual_info_score(np.asarray(mem_true),
                                         np.asarray(mem_pred)))
        # 层级一致性：伪家族内文档对中，同真类别的比例（层级是否保留语义结构）
        same_fam = fp.reshape(-1, 1) == fp.reshape(1, -1)
        same_true = ft.reshape(-1, 1) == ft.reshape(1, -1)
        n = same_fam.sum()
        out["family_true_agreement"] = float(
            (same_fam & same_true).sum() / n) if n else 0.0
    return out


def majority_map(fam_pred, fam_true) -> Tuple[Dict[int, int], float]:
    """伪家族 → 多数真类别 映射；返回 (映射, 映射后一致率)。"""
    pred = np.asarray(fam_pred)
    true = np.asarray(fam_true)
    mapping: Dict[int, int] = {}
    for c in np.unique(pred):
        vals, counts = np.unique(true[pred == c], return_counts=True)
        mapping[int(c)] = int(vals[np.argmax(counts)])
    acc = sum(1 for p, t in zip(pred, true)
              if mapping[int(p)] == int(t)) / len(pred)
    return mapping, acc


class HierarchyAnchors:
    """无监督层级锚点：在线为新文本分配伪家族/成员（可持久化归档）。

    fit 在语料嵌入上训练两层级 kmeans（家族层 + 各族成员层），
    assign 对任意新嵌入预测 (家族, 成员)，供 LocalMemoryStore 在写入时
    自动打上无监督家族标签，从而驱动家族均衡淘汰/语义原型/固化。
    """

    def __init__(self, fam_centers: Optional[np.ndarray] = None,
                 mem_centers: Optional[np.ndarray] = None,
                 n_families: int = 0, members_per_family: int = 0,
                 seed: int = 0):
        self.fam_centers = (np.asarray(fam_centers, dtype=np.float32)
                            if fam_centers is not None else None)
        self.mem_centers = (np.asarray(mem_centers, dtype=np.float32)
                            if mem_centers is not None else None)
        self.n_families = n_families
        self.members_per_family = members_per_family
        self.seed = seed

    @classmethod
    def fit(cls, emb, n_families: int = 20, members_per_family: int = 4,
            seed: int = 0, method: str = "kmeans") -> "HierarchyAnchors":
        X = _as_np(emb)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        fam_kmeans = MiniBatchKMeans(
            n_clusters=n_families, random_state=seed,
            batch_size=min(1024, len(X)), n_init=3)
        fam_kmeans.fit(X)
        fam = fam_kmeans.predict(X)
        mem_centers = np.zeros((n_families, members_per_family, X.shape[1]),
                               dtype=np.float32)
        for f in range(n_families):
            idx = np.where(fam == f)[0]
            if len(idx) < members_per_family * 2:
                continue
            km = MiniBatchKMeans(n_clusters=members_per_family,
                                 random_state=seed,
                                 batch_size=min(512, len(idx)), n_init=3)
            km.fit(X[idx])
            mem_centers[f] = np.asarray(km.cluster_centers_, dtype=np.float32)
        return cls(fam_centers=fam_kmeans.cluster_centers_,
                   mem_centers=mem_centers,
                   n_families=n_families,
                   members_per_family=members_per_family, seed=seed)

    def assign(self, emb) -> Tuple[np.ndarray, np.ndarray]:
        """预测 (家族, 成员) 伪标签（批式）。"""
        X = _as_np(emb)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        fam_sim = X @ self.fam_centers.T
        fam = np.argmax(fam_sim, axis=1).astype(np.int64)
        mem = np.zeros(len(X), dtype=np.int64)
        for f in range(self.n_families):
            idx = np.where(fam == f)[0]
            if len(idx) == 0:
                continue
            centers = self.mem_centers[f]
            if np.all(centers == 0):
                mem[idx] = np.arange(len(idx)) % self.members_per_family
            else:
                sim = X[idx] @ centers.T
                mem[idx] = np.argmax(sim, axis=1).astype(np.int64)
        return fam, mem

    def fingerprint(self) -> str:
        """层级锚点指纹（家族中心 + 各族成员中心），用于记忆文件归档校验。"""
        import hashlib
        if self.fam_centers is None:
            return ""
        return hashlib.sha1(self.fam_centers.tobytes()
                            + self.mem_centers.tobytes()).hexdigest()

    def save(self, path: str | Path) -> None:
        """持久化到 npz（家族中心 + 各族成员中心 + 维度配置）。"""
        np.savez(path, fam_centers=self.fam_centers,
                 mem_centers=self.mem_centers,
                 n_families=np.array([self.n_families]),
                 members_per_family=np.array([self.members_per_family]),
                 seed=np.array([self.seed]))

    @classmethod
    def load(cls, path: str | Path) -> "HierarchyAnchors":
        d = np.load(path, allow_pickle=True)
        n_fam = int(d["n_families"][0])
        mpf = int(d["members_per_family"][0])
        seed = int(d["seed"][0])
        return cls(fam_centers=np.asarray(d["fam_centers"], dtype=np.float32),
                   mem_centers=np.asarray(d["mem_centers"], dtype=np.float32),
                   n_families=n_fam, members_per_family=mpf, seed=seed)


class PseudoLabelData:
    """无监督伪标签包装：保持 RealNewsgroupData 的采样接口，但返回伪家族/成员。
    真标签保留在 fam_true/mem_true 供层级质量与语义迁移评估。"""

    def __init__(self, base, fam_pseudo: np.ndarray,
                 mem_pseudo: np.ndarray):
        self.emb = base.emb
        self.input_dim = base.input_dim
        self.noise_std = base.noise_std
        self.categories = getattr(base, "categories", [])
        self.fam_true = base.fam
        self.mem_true = base.mem
        self.fam = torch.as_tensor(fam_pseudo, dtype=torch.long)
        self.mem = torch.as_tensor(mem_pseudo, dtype=torch.long)
        self.num_families = int(self.fam.max()) + 1
        self.members_per_family = base.members_per_family
        self.bucket_indices: dict = {}
        for f in range(self.num_families):
            for m in range(self.members_per_family):
                self.bucket_indices[(f, m)] = torch.nonzero(
                    (self.fam == f) & (self.mem == m),
                    as_tuple=False).squeeze(1)

    # ---- 统一数据源接口（与 RealNewsgroupData 一致）----
    def sample_documents(self, n: int):
        idx = torch.randint(0, len(self.emb), (n,))
        return self.emb[idx], self.fam[idx], self.mem[idx]

    def sample_documents_with_idx(self, n: int):
        """采样并返回文档下标（供真标签迁移评估使用）。"""
        idx = torch.randint(0, len(self.emb), (n,))
        return self.emb[idx], self.fam[idx], self.mem[idx], idx

    def sample_documents_by_family(self, family_ids: torch.Tensor):
        obs_list, mem_list = [], []
        for f in family_ids.tolist():
            idx = torch.nonzero(self.fam == f).squeeze(1)
            i = idx[torch.randint(0, len(idx), (1,))[0]]
            obs_list.append(self.emb[i])
            mem_list.append(self.mem[i])
        return torch.stack(obs_list), torch.stack(mem_list)

    def sample_observation(self):
        obs, fam, mem = self.sample_documents(1)
        return obs[0], int(fam[0]), int(mem[0])

    def sample_pair_batch(self, batch_size: int,
                          noise_std: float | None = None):
        noise_std = self.noise_std if noise_std is None else noise_std
        obs, fam, mem = self.sample_documents(batch_size)
        obs_b = obs + noise_std * torch.randn_like(obs)
        return obs, obs_b, fam, mem

    def sample_related_pair(self, kind: str):
        f = torch.randint(0, self.num_families, (1,)).item()
        m = torch.randint(0, self.members_per_family, (1,)).item()
        if kind == "member":
            idx = self.bucket_indices[(f, m)]
            if len(idx) < 2:
                kind = "family"
            else:
                i = idx[torch.randint(0, len(idx), (2,))]
                return self.emb[i[0]], self.emb[i[1]]
        if kind == "family":
            m2 = (m + 1) % self.members_per_family
            idx1 = self.bucket_indices[(f, m)]
            idx2 = self.bucket_indices[(f, m2)]
            if len(idx1) == 0 or len(idx2) == 0:
                i = torch.randint(0, len(self.emb), (2,))
                return self.emb[i[0]], self.emb[i[1]]
            return self.emb[idx1[torch.randint(0, len(idx1), (1,))][0]], \
                   self.emb[idx2[torch.randint(0, len(idx2), (1,))][0]]
        f2 = (f + 1) % self.num_families
        m2 = torch.randint(0, self.members_per_family, (1,)).item()
        idx1 = self.bucket_indices[(f, m)]
        idx2 = self.bucket_indices[(f2, m2)]
        if len(idx1) == 0 or len(idx2) == 0:
            i = torch.randint(0, len(self.emb), (2,))
            return self.emb[i[0]], self.emb[i[1]]
        return self.emb[idx1[torch.randint(0, len(idx1), (1,))][0]], \
               self.emb[idx2[torch.randint(0, len(idx2), (1,))][0]]
