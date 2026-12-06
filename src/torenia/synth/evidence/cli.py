"""Write the evidence of a settings file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torenia.jsonl import read_rows
from torenia.synth import vocabulary

from .run import run
from .shapes import MODELS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--revision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-model-len", type=int, default=6144)
    parser.add_argument("--max-new-tokens", type=int, default=2560)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--repairs", type=int, default=2, help="rewrite attempts for snippets that fail the check")
    parser.add_argument(
        "--quantization",
        choices=("mxfp4-w4a16", "none"),
        default="mxfp4-w4a16",
        help="mxfp4-w4a16 fits a 27B model on a 24 GB GPU; none keeps bf16 weights",
    )
    parser.add_argument("--speculative-config", help="JSON for vLLM speculative decoding, e.g. MTP")
    # A nightly wheel's FlashAttention PTX can be newer than the GPU driver; another backend avoids it.
    parser.add_argument("--attention-backend", help="vLLM attention backend, e.g. FLASHINFER or TRITON_ATTN")
    parser.add_argument(
        "--allow-unapproved-vocabulary",
        action="store_true",
        help="for pilots only: the output must not become training data",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    if not vocabulary.approved() and not args.allow_unapproved_vocabulary:
        raise SystemExit("The vocabulary tables are not approved. See torenia.synth.vocabulary.")

    rows = read_rows(args.input)
    if not rows or len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Invalid settings")

    run(args, rows[: args.limit])
