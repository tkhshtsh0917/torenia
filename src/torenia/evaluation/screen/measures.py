"""The margin inside each group and the stability under another evidence order."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from torenia.jsonl import lines as jsonl_lines

Json = dict[str, Any]
Record = dict[str, Any]


def read_jsonl(path: Path) -> list[Json]:
    return [json.loads(line) for line in jsonl_lines(path.read_text(encoding="utf-8"))]


def gap(row: Json) -> float:
    """The logit gap of a scored record. Where only the probability was written (a GGUF behind llama-server),
    it is taken back from the probability, which loses the far ends."""
    if "z" in row:
        z: float = row["z"]
        return z

    p = min(max(row["p"], 1e-7), 1 - 1e-7)
    return math.log(p / (1 - p))


def is_sufficient(record: Record) -> bool:
    answer: bool = record["target"]["probabilities"][1] >= 0.5
    return answer


def margins(records: list[Record], z: dict[str, float]) -> Json:
    """Per group with both kinds of state: min z of the sufficient states minus max z of the others."""
    groups: dict[str, tuple[list[float], list[float]]] = {}
    for r in records:
        groups.setdefault(r["group_id"], ([], []))[0 if is_sufficient(r) else 1].append(z[r["id"]])

    values = sorted(min(yes) - max(no) for yes, no in groups.values() if yes and no)
    if not values:
        return dict(groups=0, negative=0, p05=None, median=None)

    return dict(
        groups=len(values),
        negative=sum(v <= 0 for v in values),
        p05=round(values[int(0.05 * len(values))], 3),
        median=round(statistics.median(values), 3),
    )


def order_stability(changed: list[Record], z: dict[str, float], z_changed: dict[str, float]) -> Json:
    """How the reordered records are decided against the records they came from."""
    moves = [(z[r["metadata"]["stress_of"]], z_changed[r["id"]]) for r in changed]
    if not moves:
        return dict(records=0, flips=0, mean_abs_dz=None, max_abs_dz=None)

    return dict(
        records=len(moves),
        flips=sum((a >= 0) != (b >= 0) for a, b in moves),
        mean_abs_dz=round(statistics.fmean(abs(a - b) for a, b in moves), 3),
        max_abs_dz=round(max(abs(a - b) for a, b in moves), 3),
    )
