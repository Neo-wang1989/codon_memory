"""层次化观测世界生成：家族向量 + 成员向量 + 噪声。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def build_world(input_dim: int, num_families: int, members_per_family: int,
                seed: int = 0):
    """构建带层次结构的观测世界：
    每个观测 = 家族向量 + 成员向量 + 噪声；
    同家族不同成员共享家族方向，成员方向提供家族内区分。
    """
    g = torch.Generator().manual_seed(seed)
    family_vecs = F.normalize(
        torch.randn(num_families, input_dim, generator=g), dim=-1)
    member_vecs = F.normalize(
        torch.randn(num_families, members_per_family, input_dim, generator=g), dim=-1)
    return family_vecs, member_vecs


def sample_observation(family_vecs: torch.Tensor, member_vecs: torch.Tensor,
                       noise_std: float):
    """从世界中随机采样一个观测，返回 (obs, family, member)。使用全局 RNG。"""
    num_families = family_vecs.shape[0]
    members_per_family = member_vecs.shape[1]
    input_dim = family_vecs.shape[1]
    family = torch.randint(0, num_families, (1,)).item()
    member = torch.randint(0, members_per_family, (1,)).item()
    obs = (family_vecs[family] + member_vecs[family, member]
           + noise_std * torch.randn(input_dim))
    return obs, family, member


def mask_observation(obs: torch.Tensor, mask_ratio: float) -> torch.Tensor:
    """随机遮掉 mask_ratio 比例的观测维度（置零）。
    遮得越多，单次观测越无法确定家族，记忆成为必要条件。"""
    if mask_ratio <= 0.0:
        return obs
    mask = (torch.rand(obs.shape, device=obs.device) > mask_ratio).float()
    return obs * mask


class SyntheticData:
    """合成世界数据源：统一采样接口，供编码器/时序训练与 Demo 使用。
    真实数据源实现同一组方法即可无缝替换（见 data_real.py）。"""

    def __init__(self, input_dim: int, num_families: int, members_per_family: int,
                 noise_std: float, world_seed: int = 0):
        self.input_dim = input_dim
        self.num_families = num_families
        self.members_per_family = members_per_family
        self.noise_std = noise_std
        self.family_vecs, self.member_vecs = build_world(
            input_dim, num_families, members_per_family, world_seed)

    def sample_pair_batch(self, batch_size: int, noise_std: float | None = None):
        """两个扰动视图 + 标签，供对比学习。"""
        noise_std = self.noise_std if noise_std is None else noise_std
        fam = torch.randint(0, self.num_families, (batch_size,))
        mem = torch.randint(0, self.members_per_family, (batch_size,))
        obs_a = self.family_vecs[fam] + self.member_vecs[fam, mem] \
                + noise_std * torch.randn(batch_size, self.input_dim)
        obs_b = self.family_vecs[fam] + self.member_vecs[fam, mem] \
                + noise_std * torch.randn(batch_size, self.input_dim)
        return obs_a, obs_b, fam, mem

    def sample_documents(self, n: int):
        """采样 n 条观测及其标签。"""
        fam = torch.randint(0, self.num_families, (n,))
        mem = torch.randint(0, self.members_per_family, (n,))
        obs = self.family_vecs[fam] + self.member_vecs[fam, mem] \
              + self.noise_std * torch.randn(n, self.input_dim)
        return obs, fam, mem

    def sample_documents_by_family(self, family_ids: torch.Tensor):
        """按给定家族序列采样观测（模拟家族均衡存储）。"""
        n = len(family_ids)
        mem = torch.randint(0, self.members_per_family, (n,))
        obs = self.family_vecs[family_ids] + self.member_vecs[family_ids, mem] \
              + self.noise_std * torch.randn(n, self.input_dim)
        return obs, mem

    def sample_observation(self):
        obs, fam, mem = self.sample_documents(1)
        return obs[0], int(fam[0]), int(mem[0])

    def sample_related_pair(self, kind: str):
        """采样一对具有指定关系的观测：member=同家族同成员, family=同家族异成员, diff=异家族。"""
        fam = torch.randint(0, self.num_families, (1,)).item()
        mem = torch.randint(0, self.members_per_family, (1,)).item()
        if kind == "member":
            mem_b = mem
        elif kind == "family":
            mem_b = (mem + 1) % self.members_per_family
        else:   # diff
            fam = torch.randint(0, self.num_families, (1,)).item()
            mem = torch.randint(0, self.members_per_family, (1,)).item()
            fam_b = (fam + 1) % self.num_families
            mem_b = torch.randint(0, self.members_per_family, (1,)).item()
            a = self.family_vecs[fam] + self.member_vecs[fam, mem] \
                + self.noise_std * torch.randn(self.input_dim)
            b = self.family_vecs[fam_b] + self.member_vecs[fam_b, mem_b] \
                + self.noise_std * torch.randn(self.input_dim)
            return a, b
        a = self.family_vecs[fam] + self.member_vecs[fam, mem] \
            + self.noise_std * torch.randn(self.input_dim)
        b = self.family_vecs[fam] + self.member_vecs[fam, mem_b] \
            + self.noise_std * torch.randn(self.input_dim)
        return a, b
