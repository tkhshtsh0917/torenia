"""The `torenia check shortcuts` command."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .gates import EVIDENCE_BOUND, gates, text_models
from .measure import scores
from .rules import read, verbatim, verbatim_unique


def main() -> None:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument(
        "--gate", type=float,
        help=f"exit with an error when a gate's AUC is above this (0.55); the evidence alone may reach {EVIDENCE_BOUND}",
    )  # fmt: skip
    args = parser.parse_args()
    try:
        import sklearn  # noqa: F401  (only to say how to install it before any work)
    except ImportError:
        parser.error("needs scikit-learn: uv sync --group checks (the dev group includes it)")

    train, test = read(args.train), read(args.test)
    report: dict[str, Any] = dict(
        test=str(args.test),
        rows=len(test),
        labels=dict(Counter(r["label"] for r in test)),
        majority=round(max(Counter(r["label"] == "sufficient" for r in test).values()) / len(test), 4),
    )
    for name, rule in (("verbatim", verbatim), ("verbatim_unique", verbatim_unique)):
        report[name] = scores(test, [rule(r) for r in test])
    report |= text_models(train, test)
    report["gates"] = gates(train, test)
    print(json.dumps(report, ensure_ascii=False, indent=2))

    bounds = {k: EVIDENCE_BOUND if k == "evidence_alone" else args.gate for k in report["gates"]}
    failed = {k: v for k, v in report["gates"].items() if args.gate is not None and v > bounds[k]}
    if failed:
        raise SystemExit(f"These say too much about the label (AUC above its bound): {failed}")
