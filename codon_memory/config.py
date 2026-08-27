"""全局配置：所有超参集中管理，支持 JSON 持久化，保证实验可复现。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class Config:
    """DNA 记忆系统全部超参。"""

    # ---- 世界 ----
    input_dim: int = 256                 # 观测维度
    num_families: int = 32               # 家族数量
    members_per_family: int = 8          # 每家族成员数
    obs_noise_std: float = 0.1           # 观测噪声强度
    query_mask_ratio: float = 0.0        # 查询观测掩码比例（实验发现：随机掩码不会让记忆成为必要条件，见总结.md）
    world_seed: int = 0                  # 世界生成种子

    # ---- 模型 ----
    codon_dim: int = 256                 # Codon 潜在维度（与成员数 1:1）
    encoder_hidden: int = 512            # 编码器隐层
    backbone_hidden: int = 256           # 主干隐层

    # ---- 编码器训练 ----
    train_steps: int = 3000
    train_batch: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    mask_ratio: float = 0.4              # 掩码重构比例
    temperature: float = 0.1             # InfoNCE 温度
    nce_weight: float = 0.3              # InfoNCE 损失权重
    family_target: float = 0.35          # 家族对齐目标相似度
    family_align_weight: float = 1.0     # 家族对齐损失权重（真实数据可加大）
    noise_min: float = 0.05              # 课程噪声下限
    noise_max: float = 0.15              # 课程噪声上限
    encoder_seed: int = 0

    # ---- 主干训练 ----
    backbone_steps: int = 3000
    backbone_max_mem: int = 96           # 训练样本的记忆库规模上限
    backbone_lr: float = 1e-3
    backbone_seed: int = 0

    # ---- 记忆库 ----
    max_work_mem: int = 8                # 工作记忆容量
    max_genome_size: int = 128           # 记忆库容量上限
    min_per_family: int = 3              # 家族均衡淘汰保底
    max_per_family: int = 4              # 家族均衡淘汰上限

    # ---- 决策拒绝 ----
    decision_sim_threshold: float = 0.25  # 相关记忆相似度阈值
    decision_min_support: float = 0.10    # 决策所需最少加权证据

    # ---- 时序回忆任务 ----
    recall_k_max: int = 5        # 训练时最大回忆滞后
    recall_drop_prob: float = 0.2  # 目标记忆被淘汰的概率（训练 REJECT 类）
    recall_lag: int = 3          # Demo 中固定的回忆滞后（tick）

    # ---- 运行 ----
    total_steps: int = 200
    print_every: int = 1
    verbose: bool = True
    seed: int = 42                       # Demo 观测序列种子

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        # utf-8-sig 兼容带/不带 BOM 的 JSON（Windows 编辑器常写 BOM）
        data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})
