"""Write settings to a file."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from torenia.outputs import refuse_existing

from .domains import CLASSIC, DOMAINS
from .make import make
from .shapes import Undrawable


def add_shape_options(parser: argparse.ArgumentParser) -> None:
    """The options that decide what kinds of setting are drawn, and how they are laid out."""
    parser.add_argument("--bridge", type=float, default=0.0, help="share of bridge (two-step) settings")
    parser.add_argument(
        "--comparison", type=float, default=0.0,
        help="share of compare settings that also state which entity is larger, without numbers",
    )  # fmt: skip
    parser.add_argument(
        "--variants", type=float, default=0.0,
        help="share of compare settings that also get a second value for one entity which does not change the answer",
    )  # fmt: skip
    parser.add_argument(
        "--document", type=float, default=0.0,
        help="share of settings laid out as one long article; compare settings stay classic",
    )  # fmt: skip


def add_content_options(parser: argparse.ArgumentParser) -> None:
    """The options that add near misses, people and wordings to the settings."""
    parser.add_argument(
        "--near-misses", action="store_true",
        help="give each requirement every kind of near miss it can have, each in a snippet of its own",
    )  # fmt: skip
    parser.add_argument(
        "--mirror", action="store_true",
        help="in half of the cases ask what is elsewhere a near miss: a neighbouring attribute, a related entity",
    )  # fmt: skip
    parser.add_argument(
        "--question-styles", action="store_true",
        help="draw how each question is worded: polite, short and plain, typed into a search box, spoken",
    )  # fmt: skip
    parser.add_argument(
        "--people", action="store_true",
        help="each domain also has an attribute whose value is a person, so that some questions ask 誰",
    )  # fmt: skip
    parser.add_argument(
        "--direct", action="store_true",
        help="bridge settings also get a snippet that states the answer in the question's own words",
    )  # fmt: skip


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", required=True, help="base seed; one per split family")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--domains", nargs="+", choices=list(DOMAINS), default=list(CLASSIC),
        help="domains to draw from; leave held-out domains out of train, dev and calib",
    )  # fmt: skip
    add_shape_options(parser)
    add_content_options(parser)
    parser.add_argument(
        "--only", nargs="+", choices=list(DOMAINS),
        help="keep only settings of these domains (the others still serve as outsiders)",
    )  # fmt: skip
    parser.add_argument(
        "--only-kinds", nargs="+", choices=["single", "multi", "compare", "bridge"],
        help="keep only settings of these kinds; the indices of the kept settings do not change",
    )  # fmt: skip

    return parser


def draw(args: argparse.Namespace) -> list[dict[str, Any]]:
    """The settings of the requested indices that can be drawn and pass the filters."""
    options = (
        args.bridge, args.document, args.comparison, args.near_misses, args.direct, args.people,
        args.question_styles, args.mirror, args.variants,
    )  # fmt: skip
    rows, skipped = [], []
    for i in range(args.start, args.start + args.count):
        try:
            rows.append(make(i, args.seed, tuple(args.domains), *options))
        except Undrawable:
            skipped.append(i)
    if skipped:
        print(f"skipped {len(skipped)} indices that cannot be drawn: {skipped}")

    rows = [r for r in rows if not args.only or r["domain"] in args.only]
    return [r for r in rows if not args.only_kinds or r["kind"] in args.only_kinds]


def check(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse options no setting can be drawn with, before anything is written."""
    if args.count < 0 or args.start < 0:
        parser.error("--count and --start must be 0 or more")
    for name in ("bridge", "comparison", "variants", "document"):
        if not 0.0 <= getattr(args, name) <= 1.0:
            parser.error(f"--{name} is a share, from 0 to 1")
    if len(set(args.domains)) < 2:
        parser.error("--domains needs two domains or more: the other snippets of a setting come from another domain")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    check(parser, args)
    refuse_existing(args.output)
    rows = draw(args)

    with args.output.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(args.output, len(rows), hashlib.sha256(args.output.read_bytes()).hexdigest())
