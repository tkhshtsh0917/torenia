"""The slices a report is cut into (form, contrast kind, domain, ...), from records and predictions."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from torenia.jsonl import lines as jsonl_lines

from .metrics import Item


def slice_names(r: dict[str, Any]) -> list[str]:
    """The slices a main-question record is reported in."""
    m = r["metadata"]
    pieces = len(r["input"]["state"]["evidence"])
    names = [
        "all",
        f"form: {m.get('form', 'snippets')}/{m['question_kind']}",
        f"kind: {re.sub(r'r[0-9]+', 'rN', m['kind'])}",
        f"domain: {r['subset']}",
        f"pieces: {pieces if pieces < 4 else '4-5' if pieces < 6 else '6+'}",
    ]
    return names + ([f"question: {m['question_style'][:8]}"] if "question_style" in m else [])


def slices_of(records: Path, predictions: dict[str, float]) -> defaultdict[str, list[Item]]:
    """The scored items by slice. A reversed question is scored as the direct one it reverses."""
    slices: defaultdict[str, list[Item]] = defaultdict(list)
    for line in jsonl_lines(records.read_text(encoding="utf-8")):
        r = json.loads(line)
        m, p, target = r["metadata"], predictions[r["id"]], r["target"]["probabilities"][1]
        if m.get("polarity") == "reversed":
            p, target = 1 - p, 1 - target

        # A soft target still has a side; the decision is scored against it.
        item: Item = (p, target >= 0.5, r["group_id"])
        if m.get("question", "sufficient") == "requirement":
            slices["requirement questions"].append(item)
        else:
            for name in slice_names(r):
                slices[name].append(item)

    return slices
