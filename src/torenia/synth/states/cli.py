"""Build the states of a settings file from its generations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from torenia.jsonl import read_rows
from torenia.outputs import refuse_existing

from .audit import audit
from .build import build


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--generations", type=Path, required=True, help="output directory of torenia.synth.evidence")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--policy", choices=["kinds", "pairs"], default="kinds",
        help="kinds: one state per contrast kind. pairs: same-size pairs of states with opposite labels",
    )  # fmt: skip

    return parser


def write_flat(rows: list[dict[str, Any]], path: Path) -> None:
    """The states in the flat form the verifiers read (torenia.synth.verify).

    Zero-evidence states need no verifier: nothing shown cannot answer anything.
    """
    with path.open("x", encoding="utf-8") as f:
        for row in (r for r in rows if r["evidence"]):
            evidence = [f"{e['title']}（{e['site']}）{e['text']}" for e in row["evidence"]]
            line = dict(
                id=row["id"], group=row["group"], question=row["question"], evidence=evidence, label=row["label"]
            )
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def main() -> None:
    args = build_parser().parse_args()
    refuse_existing(args.output, args.output.with_suffix(".verifier.jsonl"))
    settings = read_rows(args.settings)
    manifest = json.loads((args.generations / "manifest.json").read_text(encoding="utf-8"))
    if manifest["data"] != hashlib.sha256(args.settings.read_bytes()).hexdigest():
        raise ValueError("Generations were made from a different settings file")

    generations = {r["id"]: r for r in read_rows(args.generations / "generations.jsonl")}
    rows = build(settings, generations, manifest, args.policy)
    missing = sum(s["id"] not in generations for s in settings)
    if missing:
        print(f"{missing} of {len(settings)} settings have no generation and give no state")
    if not rows:
        raise ValueError("no states: no setting has a generation")

    with args.output.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_flat(rows, args.output.with_suffix(".verifier.jsonl"))

    print(json.dumps(audit(rows, settings), ensure_ascii=False, indent=2))
