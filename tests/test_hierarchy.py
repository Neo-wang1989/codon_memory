"""里程碑 2 测试：无监督层级发现 + 伪标签数据包装。"""

import numpy as np
import torch

from codon_memory.hierarchy import (HierarchyAnchors, PseudoLabelData,
                                    discover_hierarchy, hierarchy_quality,
                                    majority_map, purity)
from codon_memory.interface import HashEmbedder
from codon_memory.local_store import LocalMemoryStore, MemoryLimits


def _planted_hierarchy(n_families=6, members=5, docs_per_member=30,
                       dim=64, seed=0):
    """合成植入层级：家族中心（正交化）+ 成员偏移 + 噪声。"""
    rng = np.random.RandomState(seed)
    centers = rng.randn(n_families, dim)
    # 正交化家族中心，保证可分
    q, _ = np.linalg.qr(centers.T)
    centers = q[:, :n_families].T * 3.0
    member_off = rng.randn(n_families, members, dim) * 0.5
    emb, fam, mem = [], [], []
    for f in range(n_families):
        for m in range(members):
            for _ in range(docs_per_member):
                emb.append(centers[f] + member_off[f, m]
                           + rng.randn(dim) * 0.1)
                fam.append(f)
                mem.append(m)
    emb = np.asarray(emb, dtype=np.float32)
    return emb, np.asarray(fam), np.asarray(mem)


def test_discover_hierarchy_recovers_planted_families():
    emb, fam, mem = _planted_hierarchy()
    fam_pred, mem_pred = discover_hierarchy(emb, n_families=6,
                                            members_per_family=5, seed=0)
    q = hierarchy_quality(fam_pred, fam, mem_pred, mem)
    assert q["nmi"] > 0.9
    assert q["ari"] > 0.85
    assert q["purity"] > 0.95
    # 成员 id 是族内局部编号，全局 member_nmi 不适用；
    # 改用"伪家族内文档对同属真类别"的层级一致性 + 成员簇数量
    assert q["family_true_agreement"] > 0.9
    assert len(set(mem_pred.tolist())) == 5


def test_discover_hierarchy_agglomerative_small():
    emb, fam, mem = _planted_hierarchy(n_families=4, members=3,
                                       docs_per_member=20)
    fam_pred, mem_pred = discover_hierarchy(emb, n_families=4,
                                            members_per_family=3, seed=1,
                                            method="agglomerative")
    assert purity(fam_pred, fam) > 0.9


def test_quality_perfect_labels():
    y = np.repeat(np.arange(5), 10)
    q = hierarchy_quality(y, y, y, y)
    assert q["nmi"] == 1.0
    assert q["ari"] == 1.0
    assert q["purity"] == 1.0


def test_majority_map():
    emb, fam, mem = _planted_hierarchy(n_families=4, members=3,
                                       docs_per_member=20)
    fam_pred, _ = discover_hierarchy(emb, n_families=4,
                                     members_per_family=3, seed=0)
    mapping, acc = majority_map(fam_pred, fam)
    assert acc > 0.95
    assert len(mapping) == 4


class _FakeBase:
    """模拟 RealNewsgroupData 的必需属性。"""
    def __init__(self):
        self.emb = torch.randn(100, 8)
        self.input_dim = 8
        self.noise_std = 0.05
        self.categories = ["a", "b"]
        self.fam = torch.randint(0, 2, (100,))
        self.mem = torch.randint(0, 2, (100,))
        self.members_per_family = 2


def test_pseudo_label_data_wrapper():
    base = _FakeBase()
    fam_p = torch.randint(0, 2, (100,)).numpy()
    mem_p = torch.randint(0, 2, (100,)).numpy()
    pseudo = PseudoLabelData(base, fam_p, mem_p)
    obs, fam, mem = pseudo.sample_documents(32)
    assert obs.shape == (32, 8)
    assert set(fam.tolist()) <= {0, 1}
    # 真标签保留且与采样下标一致
    obs2, fam2, mem2, idx = pseudo.sample_documents_with_idx(16)
    assert torch.equal(pseudo.fam_true[idx], base.fam[idx])
    assert torch.equal(pseudo.fam[idx], fam2)
    # 同家族对采样不越界
    a, b = pseudo.sample_related_pair("family")
    assert a.shape == b.shape == (8,)
    # 伪标签文档数守恒
    assert pseudo.num_families == 2
    assert len(pseudo.bucket_indices) == 4


def test_pseudo_pair_batch_returns_pseudo_labels():
    base = _FakeBase()
    fam_p = torch.randint(0, 2, (100,)).numpy()
    mem_p = torch.randint(0, 2, (100,)).numpy()
    pseudo = PseudoLabelData(base, fam_p, mem_p)
    obs, obs_b, fam, mem = pseudo.sample_pair_batch(8)
    assert obs.shape == obs_b.shape
    assert set(fam.tolist()) <= {0, 1}


def _anchors_embeddings(seed=0, n=60, dim=32, n_fam=3, mpf=2):
    emb, fam, mem = _planted_hierarchy(n_families=n_fam, members=mpf,
                                       docs_per_member=10, dim=dim, seed=seed)
    return torch.from_numpy(emb), fam, mem


def test_anchors_fit_assign():
    emb, fam, mem = _anchors_embeddings()
    anchors = HierarchyAnchors.fit(emb, n_families=3, members_per_family=2,
                                   seed=0)
    fam_pred, mem_pred = anchors.assign(emb)
    assert purity(fam_pred, fam) > 0.9
    assert len(set(fam_pred.tolist())) == 3
    # 未见样本也能分配合法标签
    unseen = torch.randn(5, 32)
    uf, um = anchors.assign(unseen)
    assert set(uf.tolist()) <= {0, 1, 2}
    assert set(um.tolist()) <= {0, 1}


def test_anchors_save_load_roundtrip(tmp_path):
    emb, fam, _ = _anchors_embeddings()
    anchors = HierarchyAnchors.fit(emb, n_families=3, members_per_family=2,
                                   seed=1)
    path = tmp_path / "anchors.npz"
    anchors.save(path)
    loaded = HierarchyAnchors.load(path)
    assert loaded.fingerprint() == anchors.fingerprint()
    a1, m1 = anchors.assign(emb[:20])
    a2, m2 = loaded.assign(emb[:20])
    assert np.array_equal(a1, a2)
    assert np.array_equal(m1, m2)


def test_store_with_hierarchy_auto_assigns_family(tmp_path):
    texts = [f"文档 {i}: 主题 {i % 3} 的内容片段" for i in range(30)]
    embedder = HashEmbedder()
    embs = embedder.embed(texts)
    anchors = HierarchyAnchors.fit(embs, n_families=3,
                                   members_per_family=2, seed=0)
    db = tmp_path / "mem.db"
    store = LocalMemoryStore(db, embedder=embedder,
                             limits=MemoryLimits(max_size=20),
                             hierarchy=anchors)
    for t in texts[:10]:
        store.remember(t, source="doc")
    rows = store._fetch_all()
    assert all(r.family is not None for r in rows)
    assert all(0 <= r.family < 3 for r in rows)
    store.close()
    # 跨会话：不传锚点 → 从记忆文件自动恢复
    store2 = LocalMemoryStore(db, embedder=embedder)
    assert store2.hierarchy is not None
    rows2 = store2._fetch_all()
    assert [r.family for r in rows2] == [r.family for r in rows]
    store2.close()


def test_store_rejects_mismatched_anchors(tmp_path):
    texts = [f"文档 {i}: 主题 {i % 3} 的内容片段" for i in range(30)]
    embedder = HashEmbedder()
    embs = embedder.embed(texts)
    anchors = HierarchyAnchors.fit(embs, n_families=3,
                                   members_per_family=2, seed=0)
    db = tmp_path / "mem2.db"
    store = LocalMemoryStore(db, embedder=embedder,
                             limits=MemoryLimits(max_size=20),
                             hierarchy=anchors)
    store.remember(texts[0])
    store.close()
    wrong = HierarchyAnchors.fit(embs, n_families=3,
                                 members_per_family=2, seed=99)
    import pytest
    with pytest.raises(ValueError, match="不匹配"):
        LocalMemoryStore(db, embedder=embedder, hierarchy=wrong)
