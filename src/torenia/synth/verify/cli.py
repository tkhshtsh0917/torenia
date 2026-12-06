"""The command line of a verifier run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torenia.jsonl import read_rows

from .engine import QUANT
from .prompt import LABELS, MODELS
from .run import run

# The option's names, and the instruction keys the run's manifest records (v1 is left out of it).
INSTRUCTION_NAMES = {"base": "v1", "corrections": "v2"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, required=True, help="the *.verifier.jsonl of torenia.synth.states")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--revision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--quantization", choices=tuple(QUANT), default="none")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--chunk", type=int, default=32)
    # Hybrid models need one Mamba state block per running sequence; 27B on L4 leaves ~19.
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--instruction", choices=tuple(INSTRUCTION_NAMES), default="base",
        help="the verifier's instruction; corrections also accepts a value the source itself corrects",
    )  # fmt: skip
    parser.add_argument("--speculative-config", help="JSON for vLLM speculative decoding, e.g. MTP or DSpark")
    parser.add_argument("--attention-backend", help="vLLM attention backend, e.g. FLASHINFER or TRITON_ATTN")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.instruction = INSTRUCTION_NAMES[args.instruction]
    rows = read_rows(args.input)
    unique = len(rows) == len({r["id"] for r in rows})
    if not rows or not unique or any(r["label"] not in LABELS or not r["evidence"] for r in rows):
        raise ValueError("Invalid IDs, labels, or evidence")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    run(args, rows[: args.limit])
