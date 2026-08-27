"""真实文本数据适配器：20 Newsgroups → TF-IDF → SVD(256) → 家族=类别, 成员=类别内聚类。

实现与 SyntheticData 相同的采样接口，可无缝接入编码器/时序训练。
预处理结果缓存到 data/ 目录，二次运行无需重新下载。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.datasets import fetch_20newsgroups
from sklearn.datasets import load_files
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import Optional, Sequence


class SentenceTransformerEmbedder:
    """LLM 文本嵌入（TextEmbedder 协议）：接入任意 SentenceTransformer 模型。
    依赖仅在实例化时导入，避免包级硬依赖。"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2",
                 device: Optional[str] = None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        get_dim = getattr(self.model, "get_embedding_dimension",
                          self.model.get_sentence_embedding_dimension)
        self.dim = int(get_dim())
        self.model_name = model_name

    def embed(self, texts: Sequence[str]) -> torch.Tensor:
        vecs = self.model.encode(list(texts), normalize_embeddings=True,
                                 batch_size=64, show_progress_bar=False)
        return torch.from_numpy(np.asarray(vecs)).float()


class OllamaEmbedder:
    """Ollama 本地嵌入（TextEmbedder 协议）：调用 /api/embed。
    需先 `ollama pull nomic-embed-text`（或任意 embedding 能力模型）。"""

    def __init__(self, model_name: str = "nomic-embed-text",
                 base_url: str = "http://localhost:11434",
                 batch_size: int = 64):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.dim = 0
        _ = self.embed(["probe"])   # 探测维度

    def embed(self, texts: Sequence[str]) -> torch.Tensor:
        import json
        import urllib.request
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i:i + self.batch_size])
            req = urllib.request.Request(
                self.base_url + "/api/embed",
                data=json.dumps({"model": self.model_name,
                                 "input": batch}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                res = json.loads(resp.read().decode())
            out.extend(res["embeddings"])
        arr = np.asarray(out, dtype=np.float32)
        self.dim = arr.shape[1]
        return torch.from_numpy(arr)


def _slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name)[:40]


class RealNewsgroupData:
    """20 个新闻组类别作为"家族"，类别内 KMeans 聚类作为"成员"。"""

    def __init__(self, input_dim: int = 256, max_features: int = 5000,
                 members_per_family: int = 4, noise_std: float = 0.05,
                 cache_dir: str = "data", archive_dir: str | None = None,
                 seed: int = 0, embedder=None):
        self.embedder = embedder
        self.input_dim = embedder.dim if embedder is not None else input_dim
        self.max_features = max_features
        self.members_per_family = members_per_family
        self.noise_std = noise_std
        self.seed = seed
        self.archive_dir = Path(archive_dir) if archive_dir else None

        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        if self.embedder is not None:
            cache_path = cache_dir / (
                f"newsgroups_llm_{_slug(self.embedder.model_name)}_"
                f"{members_per_family}.npz")
        else:
            cache_path = cache_dir / (
                f"newsgroups_{input_dim}_{max_features}_{members_per_family}.npz")
        if cache_path.exists():
            arr = np.load(cache_path, allow_pickle=True)
            self.emb = torch.from_numpy(arr["emb"]).float()
            self.fam = torch.from_numpy(arr["fam"]).long()
            self.mem = torch.from_numpy(arr["mem"]).long()
            self.categories = list(arr["categories"])
        else:
            self._build(cache_path)

        self.num_families = int(self.fam.max().item()) + 1
        # 桶索引：每个 (家族, 成员) 的文档下标，供 sample_related_pair 使用
        self.bucket_indices: dict = {}
        for f in range(len(self.categories)):
            for m in range(self.members_per_family):
                self.bucket_indices[(f, m)] = torch.nonzero(
                    (self.fam == f) & (self.mem == m), as_tuple=False).squeeze(1)

    def _build(self, cache_path: Path):
        rng = np.random.RandomState(self.seed)
        if self.archive_dir is not None:
            train = load_files(str(self.archive_dir / "20news-bydate-train"),
                               shuffle=False, encoding="utf-8", decode_error="ignore")
            test = load_files(str(self.archive_dir / "20news-bydate-test"),
                              shuffle=False, encoding="utf-8", decode_error="ignore")
            categories = sorted(set(train.target_names) | set(test.target_names))
            index = {c: i for i, c in enumerate(categories)}
            fam = np.array(
                [index[train.target_names[i]] for i in train.target]
                + [index[test.target_names[i]] for i in test.target],
                dtype=np.int64,
            )
            docs = list(train.data) + list(test.data)
            self.categories = categories
        else:
            news = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
            self.categories = list(news.target_names)
            docs = news.data
            fam = np.asarray(news.target, dtype=np.int64)

        if self.embedder is not None:
            emb = np.asarray(self.embedder.embed(docs)).astype(np.float32)
        else:
            tfidf = TfidfVectorizer(max_features=self.max_features,
                                    stop_words="english")
            X = tfidf.fit_transform(docs)
            svd = TruncatedSVD(n_components=self.input_dim, random_state=self.seed)
            emb = svd.fit_transform(X).astype(np.float32)
            # 归一化到单位范数，保证观测尺度一致
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            emb = emb / np.maximum(norms, 1e-8)

        mem = np.zeros(len(emb), dtype=np.int64)
        for f in range(len(self.categories)):
            idx = np.where(fam == f)[0]
            if len(idx) < self.members_per_family:
                mem[idx] = np.arange(len(idx)) % self.members_per_family
            else:
                km = MiniBatchKMeans(n_clusters=self.members_per_family,
                                     random_state=self.seed,
                                     batch_size=min(512, len(idx)))
                mem[idx] = km.fit_predict(emb[idx])

        np.savez(cache_path, emb=emb, fam=fam, mem=mem,
                 categories=np.array(self.categories))
        self.emb = torch.from_numpy(emb)
        self.fam = torch.from_numpy(fam)
        self.mem = torch.from_numpy(mem)

    # ---- 统一数据源接口 ----
    def sample_documents(self, n: int):
        idx = torch.randint(0, len(self.emb), (n,))
        return self.emb[idx], self.fam[idx], self.mem[idx]

    def sample_documents_by_family(self, family_ids: torch.Tensor):
        """按给定家族序列采样观测（模拟家族均衡存储）。"""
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

    def sample_pair_batch(self, batch_size: int, noise_std: float | None = None):
        """两个扰动视图：同一文档 + 高斯噪声。"""
        noise_std = self.noise_std if noise_std is None else noise_std
        obs, fam, mem = self.sample_documents(batch_size)
        obs_b = obs + noise_std * torch.randn_like(obs)
        return obs, obs_b, fam, mem

    def sample_related_pair(self, kind: str):
        """按关系采样文档对：member=同类别同成员, family=同类别异成员, diff=异类别。"""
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
        # diff
        f2 = (f + 1) % self.num_families
        m2 = torch.randint(0, self.members_per_family, (1,)).item()
        idx1 = self.bucket_indices[(f, m)]
        idx2 = self.bucket_indices[(f2, m2)]
        if len(idx1) == 0 or len(idx2) == 0:
            i = torch.randint(0, len(self.emb), (2,))
            return self.emb[i[0]], self.emb[i[1]]
        return self.emb[idx1[torch.randint(0, len(idx1), (1,))][0]], \
               self.emb[idx2[torch.randint(0, len(idx2), (1,))][0]]
