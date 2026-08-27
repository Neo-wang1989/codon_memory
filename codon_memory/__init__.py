"""DNA 启发的硅基 Codon 记忆系统。"""

from .config import Config
from .data import build_world, mask_observation, sample_observation
from .memory import (Codon, VirtualDNAGenome, dna_repair, memory_consolidate_task,
                     recombinase)
from .model import (DummyBackbone, SimpleCodonEncoder, train_backbone,
                    train_encoder)
from .pipeline import (compute_evidence, decide_with_rejection,
                       epigenetic_modulator, transcription)

__version__ = "0.2.0"

__all__ = [
    "Config",
    "build_world",
    "mask_observation",
    "sample_observation",
    "Codon",
    "VirtualDNAGenome",
    "dna_repair",
    "recombinase",
    "memory_consolidate_task",
    "SimpleCodonEncoder",
    "DummyBackbone",
    "train_encoder",
    "train_backbone",
    "transcription",
    "epigenetic_modulator",
    "compute_evidence",
    "decide_with_rejection",
]
