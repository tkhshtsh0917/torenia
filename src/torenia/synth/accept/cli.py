"""Keep the states the verifiers do not overturn, and set the others aside."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from torenia.jsonl import read_rows
from torenia.outputs import refuse_existing
from torenia.synth.settings import Setting

from .rows import judged, report
from .verdicts import State, Verifier, load_verifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--states", type=Path, required=True, help="torenia.synth.states output (the .verifier.jsonl beside it)"
    )
    parser.add_argument(
        "--verifier", type=Path, action="append", required=True, help="torenia.synth.verify output directory"
    )
    parser.add_argument("--settings", type=Path, required=True, help="the settings the states were built from")
    parser.add_argument("--split", required=True)
    parser.add_argument(
        "--rule", choices=["agree", "constructed"], default="agree",
        help="agree: every verifier confirms the label. constructed: the label stands unless every verifier "
        "doubts a sufficient state; pairs stay together",
    )  # fmt: skip
    parser.add_argument(
        "--output", type=Path, required=True, help="accepted rows; boundary rows go to *.boundary.jsonl"
    )

    return parser


def load(args: argparse.Namespace) -> tuple[list[State], list[Verifier], dict[str, Setting]]:
    """The states, the verdicts on them and the settings they were built from.

    Raises:
        ValueError: if a verifier is also the model that wrote the text.
    """
    states: list[State] = read_rows(args.states)
    flat = args.states.with_suffix(".verifier.jsonl")
    flat_sha = hashlib.sha256(flat.read_bytes()).hexdigest()
    ids = {row["id"] for row in read_rows(flat)}
    verdicts = [load_verifier(d, flat_sha, ids) for d in args.verifier]

    generators = {s["provenance"]["generator"]["model"] for s in states}
    if generators & {meta["model"] for meta, _ in verdicts}:
        raise ValueError("A generator may not verify its own text")

    return states, verdicts, {s["id"]: s for s in read_rows(args.settings)}


def main() -> None:
    args = build_parser().parse_args()
    refuse_existing(args.output, args.output.with_suffix(".boundary.jsonl"))
    rows = judged(args, *load(args))
    accepted = [r for r in rows if r["provenance"]["accepted"]]
    boundary = [r for r in rows if not r["provenance"]["accepted"]]

    for path, kept in ((args.output, accepted), (args.output.with_suffix(".boundary.jsonl"), boundary)):
        with path.open("x", encoding="utf-8") as f:
            for row in kept:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps(report(args.split, accepted, boundary), ensure_ascii=False, indent=2))
