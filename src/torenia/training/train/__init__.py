"""Train the decision model: a LoRA on the Qwen3.5 language model, and a head over the candidate codes.

With the default options this is the base recipe: one order of batches, one loss, optimizer and schedule,
and one export. Options that are off by default change one thing each:

- `--group-batches`: the two records of a batch come from the same group, a sufficient state with an
  insufficient one where the group has both. A group is one constructed setting with its contrasts, so
  the two records differ in little else than what decides the label.
- `--pair-weight W --pair-margin M` (with `--group-batches`): adds W times a hinge on the gap between
  the two records' logits, softplus(M - (z_sufficient - z_insufficient)), for batches that hold both.
- `--shuffle-evidence P`: with probability P a record is trained with its evidence in another order
  (the numbers are rewritten to the new positions). A search returns evidence in an order of its own.
- `--average-from F...`: from the fraction F of the steps on, the weight change (LoRA product and head)
  is averaged over the steps. Each average is scored and exported next to the last step's weights, so
  one run compares the two.
- `--brier W`: adds W times a Brier term to the loss (torenia.training.losses).

`--predict FILE...` scores record files at the end with the model in memory, for the last step and for
the average, without writing an export. `--export` writes a text-only export (torenia.decision loads it).

    uv run --no-sync torenia train --train train.records.jsonl --validation dev.records.jsonl \\
        --output runs/main-s42 --seed 42 --predict dev.records.jsonl --export

Needs one GPU, and the `train` dependency group. The loop, the model wrapper, the batching, the
schedule and the export are adapted from saihai's `saihai/training.py` and `saihai/training_model.py`
(https://github.com/hotchpotch/saihai, Apache-2.0, commit 4c84b1ab2f4017341183f09c579cf30955498b01).
torenia does not import saihai.
"""

from __future__ import annotations

from .average import Average, load_average, lora_deltas
from .batches import (
    group_batches,
    is_sufficient,
    learning_rate_factor,
    length_batches,
    shuffled_evidence,
    validation_steps,
)
from .cli import build_parser, check, main, recipe_of
from .contract import codebook, prompt_contract, tokenize
from .data import checked, dump, read_records, select_fraction, select_validation, sha256_of
from .export import write_export
from .forward import collate, logits_of, pair_term
from .loop import finish, save_checkpoint, summarize, train
from .model import build_model, enable_kernels
from .recipe import LETTERS, PROJECTIONS, SYSTEM, Example, Json, Recipe, Record
from .scoring import predict, validation_loss
from .session import Session, plan, prepare, receipt, scoring_sets, seed_everything
from .steps import accumulate, apply_step, measure, optimizer, run_steps, shown_rows

__all__ = [
    "Average",
    "Example",
    "Json",
    "LETTERS",
    "PROJECTIONS",
    "Recipe",
    "Record",
    "SYSTEM",
    "Session",
    "accumulate",
    "apply_step",
    "build_model",
    "build_parser",
    "check",
    "checked",
    "codebook",
    "collate",
    "dump",
    "enable_kernels",
    "finish",
    "group_batches",
    "is_sufficient",
    "learning_rate_factor",
    "length_batches",
    "load_average",
    "logits_of",
    "lora_deltas",
    "main",
    "measure",
    "optimizer",
    "pair_term",
    "plan",
    "predict",
    "prepare",
    "prompt_contract",
    "read_records",
    "receipt",
    "recipe_of",
    "run_steps",
    "save_checkpoint",
    "scoring_sets",
    "seed_everything",
    "select_fraction",
    "select_validation",
    "sha256_of",
    "shown_rows",
    "shuffled_evidence",
    "summarize",
    "tokenize",
    "train",
    "validation_loss",
    "validation_steps",
    "write_export",
]
