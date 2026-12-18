"""The command line of a training run."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from .loop import train
from .recipe import Recipe


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", type=Path, required=True, help="torenia.records output")
    parser.add_argument("--validation", type=Path, required=True, help="torenia.records output of a separate split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraction", type=float, default=1.0, help="share of the training settings to use")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int, default=Recipe.batch_size, help="training rows per microbatch")
    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=Recipe.gradient_accumulation,
        help="microbatches per optimizer step",
    )
    parser.add_argument("--learning-rate", type=float, default=Recipe.learning_rate, help="LoRA learning rate")
    parser.add_argument("--rank", type=int, default=Recipe.rank, help="LoRA rank")
    parser.add_argument("--alpha", type=int, default=Recipe.alpha, help="LoRA scaling numerator")
    parser.add_argument("--lora-dropout", type=float, default=Recipe.lora_dropout, help="LoRA dropout probability")
    parser.add_argument(
        "--head-learning-rate",
        type=float,
        default=Recipe.head_learning_rate,
        help="candidate head learning rate (0 freezes the head)",
    )
    parser.add_argument("--max-length", type=int, default=Recipe.max_length, help="input token limit")
    parser.add_argument(
        "--pool-weight",
        type=float,
        default=Recipe.pool_weight,
        help="multiply CE and Brier on training rows with metadata.pool (default: 1)",
    )
    parser.add_argument("--brier", type=float, default=Recipe.brier)
    parser.add_argument("--group-batches", action="store_true")
    parser.add_argument("--pair-weight", type=float, default=0.0)
    parser.add_argument("--pair-margin", type=float, default=0.0)
    parser.add_argument("--shuffle-evidence", type=float, default=0.0, help="probability per record")
    parser.add_argument(
        "--average-from", type=float, nargs="*", default=[], help="fractions of the steps from which to average"
    )
    parser.add_argument("--predict", type=Path, nargs="*", help="record files to score at the end")
    parser.add_argument(
        "--predict-at", type=float, nargs="*", default=[],
        help="fractions of the steps at which the --predict files are also scored (0: before the first step)",
    )  # fmt: skip
    parser.add_argument("--export", action="store_true", help="write the text-only export(s)")
    parser.add_argument("--model", help="base model: a Hub ID or a local directory (default: the pinned Qwen3.5-4B)")
    parser.add_argument("--revision", help="the commit of --model on the Hub; needed for a Hub ID")
    parser.add_argument("--device", default="cuda")

    return parser


def check(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse options that do not go together, or a base model that is not pinned."""
    for key in ("rank", "alpha", "max_length", "batch_size", "gradient_accumulation"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.group_batches and args.batch_size != 2:
        parser.error("--group-batches requires --batch-size 2")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    for key in ("head_learning_rate", "pool_weight", "brier"):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{key.replace('_', '-')} must be finite and nonnegative")
    if not 0 <= args.lora_dropout < 1:
        parser.error("--lora-dropout must be in [0, 1)")
    if args.pair_weight and not args.group_batches:
        parser.error("--pair-weight needs --group-batches")
    if not math.isfinite(args.pair_weight) or args.pair_weight < 0 or not 0 <= args.shuffle_evidence <= 1:
        parser.error("weights must not be negative, and --shuffle-evidence is a probability")
    if any(not 0 <= f < 1 for f in args.average_from):
        parser.error("--average-from takes fractions in [0, 1)")
    if len({round(f * 100) for f in args.average_from}) != len(args.average_from):
        parser.error("--average-from: each window is named by its whole percentage, so no two may round alike")
    if not 0 < args.fraction <= 1:
        parser.error("--fraction is a share of the training settings, above 0 and at most 1")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be 1 or more")
    if any(not 0 <= f < 1 for f in args.predict_at):
        parser.error("--predict-at takes fractions in [0, 1)")
    if args.revision and not args.model:
        parser.error("--revision goes with --model")
    if args.model and not Path(args.model).is_dir() and not args.revision:
        parser.error("a --model from the Hub needs its --revision: a run has to name the exact weights")


def recipe_of(args: argparse.Namespace) -> Recipe:
    return Recipe(
        seed=args.seed,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        rank=args.rank,
        alpha=args.alpha,
        lora_dropout=args.lora_dropout,
        head_learning_rate=args.head_learning_rate,
        max_length=args.max_length,
        pool_weight=args.pool_weight,
        brier=args.brier,
        group_batches=args.group_batches,
        pair_weight=args.pair_weight,
        pair_margin=args.pair_margin,
        shuffle_evidence=args.shuffle_evidence,
        average_from=tuple(args.average_from),
        **(dict(model_id=args.model) if args.model else {}),
        **(dict(revision=args.revision) if args.revision else {}),
    )


def main() -> None:
    options = build_parser()
    args = options.parse_args()
    check(options, args)

    train(
        recipe_of(args), args.train, args.validation, args.output,
        fraction=args.fraction, max_steps=args.max_steps, predict=args.predict, predict_at=args.predict_at,
        export=args.export, device=args.device,
    )  # fmt: skip
