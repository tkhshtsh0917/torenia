"""What a run is trained with, and the fixed parts of the prompt and the model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

Json = dict[str, Any]


Record = dict[str, Any]
"""One line of `torenia.records` output."""


Example = dict[str, Any]
"""A tokenized record: `id`, `group`, `subset`, `input_ids`, `probabilities`."""


SYSTEM = (
    "Decide from the supplied state, instructions and option definitions. "
    "Return only the option code. Do not reason aloud."
)


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


PROJECTIONS = (
    "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
    "gate_proj", "up_proj", "down_proj",
)  # fmt: skip
"""The linear layers that get a LoRA: every projection of the attention, linear-attention and MLP blocks."""


@dataclass(frozen=True)
class Recipe:
    """What a run is trained with. The defaults are the adopted recipe."""

    model_id: str = "Qwen/Qwen3.5-4B"
    revision: str = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    rank: int = 32
    alpha: int = 64
    learning_rate: float = 1e-4
    head_learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    batch_size: int = 2
    gradient_accumulation: int = 8
    epochs: int = 1
    max_length: int = 8192
    seed: int = 42
    validation_per_subset: int = 4
    validation_runs: int = 10
    gradient_checkpointing: bool = True
    kernels: bool = True
    brier: float = 0.0
    group_batches: bool = False
    pair_weight: float = 0.0
    pair_margin: float = 0.0
    shuffle_evidence: float = 0.0
    average_from: tuple[float, ...] = ()
    lora_dropout: float = 0.0
    pool_weight: float = 1.0
