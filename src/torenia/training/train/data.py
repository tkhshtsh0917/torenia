"""Reading and selecting the records, and writing a run's JSON files."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from torenia.jsonl import lines as jsonl_lines

from .recipe import Json, Record


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256_of(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_records(path: Path, split: str) -> tuple[list[Record], Json]:
    """The records of a file, and a receipt of where they came from."""
    data = path.read_bytes()
    rows: list[Record] = [json.loads(line) for line in jsonl_lines(data.decode("utf-8"))]
    receipt = dict(path=str(path.resolve()), sha256=hashlib.sha256(data).hexdigest(), split=split, rows=len(rows))

    return rows, receipt


def checked(record: Record) -> Record:
    """The record, after checking that it is a noul question with a target over false and true.

    Raises:
        ValueError: if it is another type, or its options or target do not fit.
    """
    inp, target = record["input"], record["target"]["probabilities"]

    if inp["type"] != "noul" or [o["label"] for o in inp["options"]] != ["false", "true"]:
        raise ValueError(f"{record['id']}: only noul questions with the options false, true are trained")
    if len(target) != 2 or any(not 0 <= p <= 1 for p in target) or abs(sum(target) - 1) > 1e-5:
        raise ValueError(f"{record['id']}: the target is not a distribution over false and true")

    return record


def select_fraction(rows: list[Record], fraction: float, seed: int) -> list[Record]:
    """A share of the parents (settings), the same for a seed; all their records go together.

    Raises:
        ValueError: if the fraction is not in (0, 1].
    """
    if not 0 < fraction <= 1:
        raise ValueError("the fraction must be in (0, 1]")
    if fraction == 1:
        return rows

    def parent_of(r: Record) -> str:
        parent: str = r.get("parent_id") or r["id"]
        return parent

    by_kind: dict[tuple[str, str], set[str]] = {}
    for r in rows:
        by_kind.setdefault((r.get("subset", ""), r["input"]["type"]), set()).add(parent_of(r))

    chosen: set[str] = set()
    for parents in by_kind.values():
        ordered = sorted(parents, key=lambda p: hashlib.sha256(f"{seed}:{p}".encode()).hexdigest())
        chosen.update(ordered[: max(1, math.ceil(len(ordered) * fraction))])

    return [r for r in rows if parent_of(r) in chosen]


def select_validation(rows: list[Record], per_subset: int, seed: int) -> list[Record]:
    """A fixed sample of every subset, for the validation loss during training."""
    by_subset: dict[str, list[Record]] = {}
    for row in sorted(rows, key=lambda r: r["id"]):
        by_subset.setdefault(row["subset"], []).append(row)

    rng = random.Random(seed)
    selected: list[Record] = []
    for subset in sorted(by_subset):
        candidates = by_subset[subset]
        rng.shuffle(candidates)
        selected.extend(candidates[:per_subset])

    return selected
