"""The `torenia screen` command."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torenia.outputs import refuse_existing, write_new

from .measures import Json
from .runs import by_recipe, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--records", type=Path, required=True, help="the development records the runs scored")
    parser.add_argument("--order", type=Path, help="torenia.evaluation.stress order output of the same records")
    parser.add_argument("--extra", type=Path, nargs="*", default=[], help="further record files the runs scored")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="run directories of torenia.training.train")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    refuse_existing(args.output)

    stem = args.records.name.removesuffix(".jsonl")
    report: dict[str, dict[str, Json]] = {}
    for run in args.runs:
        names = (p.name.removeprefix(stem + ".").removesuffix(".pred.jsonl") for p in run.glob(f"{stem}.*.pred.jsonl"))
        tags = sorted(name for name in names if "." not in name)  # `dev.order.last` belongs to another file
        report[run.name] = {tag: evaluate(run, tag, args.records, args.order, args.extra) for tag in tags}

    text = json.dumps(dict(runs=report, recipes=by_recipe(report)), ensure_ascii=False, indent=2)
    if args.output:
        write_new(args.output, text + "\n")
    print(text)
