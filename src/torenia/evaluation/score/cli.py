"""The `torenia score` command."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from torenia.jsonl import lines as jsonl_lines
from torenia.outputs import refuse_existing, write_new

from .metrics import summarize
from .slices import slices_of


def main() -> None:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    refuse_existing(args.output)

    lines = jsonl_lines(args.predictions.read_text(encoding="utf-8"))
    predictions: dict[str, float] = {r["id"]: r["p"] for r in map(json.loads, lines)}
    slices = slices_of(args.records, predictions)
    report: dict[str, Any] = {name: summarize(items, args.threshold) for name, items in sorted(slices.items())}
    report = dict(threshold=args.threshold, **report)

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        write_new(args.output, text + "\n")
    print(text)
