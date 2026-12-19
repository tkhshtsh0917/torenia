"""What the steps of a run share, and the data a run starts from."""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .batches import group_batches, length_batches
from .contract import tokenize
from .data import dump, read_records, select_fraction, select_validation, sha256_of
from .recipe import Example, Json, Recipe
from .scoring import predict


@dataclass
class Session:
    """What the steps of a run share: the model in memory, how it reads a record, and where it writes."""

    model: Any
    tokenizer: Any
    contract: Json
    recipe: Recipe
    output: Path
    device: str
    pad: int
    loss_of: Any
    scored: dict[str, list[Example]] = field(default_factory=dict)
    started: float = 0.0
    history: list[Json] = field(default_factory=list)
    validation_history: list[Json] = field(default_factory=list)
    seen: int = 0

    def write_predictions(self, tag: str) -> None:
        """Score the record files given with `predict`, with the model as it is now."""
        self.model.eval()
        for name, rows in self.scored.items():
            lines = "".join(json.dumps(r) + "\n" for r in predict(self.model, rows, self.pad, self.device))
            (self.output / f"{name}.{tag}.pred.jsonl").write_text(lines, encoding="utf-8")


def seed_everything(seed: int, device: str) -> None:
    import torch

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(8)


def prepare(
    recipe: Recipe, paths: tuple[Path, Path], output: Path, tokenizer: Any, contract: Json, fraction: float
) -> tuple[list[Example], list[Example]]:
    """The tokenized training and validation examples, with the receipts of where they came from.

    Raises:
        ValueError: if the two files share a record, a parent or a group, or either has no record left.
    """
    rows, source = read_records(paths[0], "train")
    held_out, validation_source = read_records(paths[1], "validation")
    for key in ("id", "parent_id", "group_id"):
        if {r[key] for r in rows if r.get(key)} & {r[key] for r in held_out if r.get(key)}:
            raise ValueError(f"training and validation share a {key}")

    validation, validation_excluded = tokenize(
        select_validation(held_out, recipe.validation_per_subset, recipe.seed), tokenizer, contract, recipe.max_length
    )
    examples, excluded = tokenize(select_fraction(rows, fraction, recipe.seed), tokenizer, contract, recipe.max_length)
    if not examples or not validation:
        raise ValueError("no record is left for training or for validation")

    dump(output / "validation-ids.json", [r["id"] for r in validation])
    dump(output / "selected-ids.json", dict(train=[r["id"] for r in examples], excluded_overflow=excluded))
    dump(
        output / "data-receipt.json",
        dict(source, selected=len(examples), excluded_overflow=len(excluded), validation=validation_source,
             validation_excluded=validation_excluded),
    )  # fmt: skip

    return examples, validation


def receipt(device: str) -> Json:
    """The versions and the code a run was trained with.

    `code_sha256` holds every module of the `torenia` package by its path in the package: the prompt a run is
    trained on comes from `torenia.decision`, and its records from `records/`, outside `training/`.
    """
    import torch

    package = Path(__file__).parents[2]  # torenia
    return dict(
        torch=torch.__version__,
        device=torch.cuda.get_device_name(0) if device.startswith("cuda") else device,
        code_sha256={str(p.relative_to(package)): sha256_of(p) for p in sorted(package.rglob("*.py"))},
    )


def plan(examples: list[Example], recipe: Recipe, max_steps: int | None) -> tuple[list[list[Example]], int]:
    """The batches of every epoch in order, and the number of optimizer steps."""
    if (recipe.group_batches or recipe.pair_weight) and any(r["input"]["type"] != "noul" for r in examples):
        raise ValueError("group batching and pair loss require noul records")
    if recipe.pair_weight and any(r.get("loss_weight", 1) != 1 for r in examples):
        raise ValueError("pair loss cannot be combined with per-record loss_weight")
    batches: list[list[Example]] = []
    for epoch in range(recipe.epochs):
        seed = recipe.seed + epoch
        batches.extend(
            group_batches(examples, seed) if recipe.group_batches else length_batches(examples, recipe.batch_size, seed)
        )

    total = math.ceil(len(batches) / recipe.gradient_accumulation)
    if max_steps is not None:
        total = min(total, max_steps)
    if not any(
        r.get("loss_weight", 1) and (recipe.pool_weight or not r.get("pooled"))
        for batch in batches[: total * recipe.gradient_accumulation]
        for r in batch
    ):
        raise ValueError("training requires at least one positive loss weight")
    return batches, total


def scoring_sets(
    paths: list[Path], tokenizer: Any, contract: Json, recipe: Recipe
) -> tuple[dict[str, list[Example]], dict[str, list[str]]]:
    """The record files to score on the way and at the end, tokenized, by file name; and per file the records
    left out for being over the length limit (written to predict-receipt.json, never dropped silently).

    Raises:
        ValueError: if two files have the same name: their predictions would be written to one file.
    """
    names = [path.name.removesuffix(".jsonl") for path in paths]
    if len(set(names)) != len(names):
        raise ValueError(f"--predict files must have different names: {sorted(names)}")

    scored: dict[str, list[Example]] = {}
    excluded: dict[str, list[str]] = {}
    for name, path in zip(names, paths, strict=True):
        records, _ = read_records(path, "predict")
        scored[name], excluded[name] = tokenize(records, tokenizer, contract, recipe.max_length)

    return scored, excluded
