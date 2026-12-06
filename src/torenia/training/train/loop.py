"""One training run from the recipe to the checkpoint, the predictions and the exports."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from torenia.decision import CONTRACT
from torenia.training.losses import make_loss

from .average import Average, load_average
from .batches import validation_steps
from .contract import codebook, prompt_contract
from .data import dump, sha256_of
from .export import write_export
from .model import build_model
from .recipe import Example, Json, Recipe
from .session import Session, plan, prepare, receipt, scoring_sets, seed_everything
from .steps import run_steps


def save_checkpoint(session: Session) -> None:
    """The adapter and the head, with the hashes of their files."""
    import torch

    checkpoint = session.output / "checkpoint"
    session.model.eval()
    session.model.backbone.save_pretrained(checkpoint / "adapter")
    torch.save(session.model.head.state_dict(), checkpoint / "head.pt")
    dump(
        session.output / "checkpoint-hashes.json",
        {str(p.relative_to(checkpoint)): sha256_of(p) for p in sorted(checkpoint.rglob("*")) if p.is_file()},
    )


def finish(session: Session, averages: dict[int, tuple[int, Average]], export: bool) -> None:
    """Score with the model in memory, the last step first and then each average, and export each if asked."""

    def score_and_export(tag: str, directory: str) -> None:
        session.write_predictions(tag)
        if export:
            # Merging takes the adapter out of the model, so it is done on a copy.
            merged = copy.deepcopy(session.model.backbone).merge_and_unload()
            write_export(
                merged, session.model.head.weight, session.tokenizer, session.recipe, session.contract,
                session.output / directory,
            )  # fmt: skip
            del merged

    score_and_export("last", "export")
    originals: dict[str, Any] = {}
    for percent, (_, average) in averages.items():
        if average.count:
            load_average(session.model, average, originals)
            score_and_export(f"average{percent}", f"export-average{percent}")


def summarize(session: Session, info: Json, examples: list[Example], schedule: Json, total: int) -> Json:
    summary: Json = dict(
        steps=len(session.history),
        examples_seen=session.seen,
        selected_train=len(examples),
        loss_first=session.history[0]["loss"],
        loss_last=session.history[-1]["loss"],
        training_seconds=schedule["training_seconds"],
        validation_loss_first=session.validation_history[0]["loss"],
        validation_loss_last=session.validation_history[-1]["loss"],
        averaged_steps={f"average{k}": a.count for k, (_, a) in schedule["averages"].items()},
        scored_at_steps=sorted(s for s in schedule["scored_at"] if s < total),
        model=info,
    )
    if session.device.startswith("cuda"):
        import torch

        summary["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30

    return summary


def tokenizer_and_contract(recipe: Recipe) -> tuple[Any, list[int], Json]:
    """The base model's tokenizer, the token IDs of the candidate codes, and the prompt contract."""
    from transformers import AutoTokenizer

    revision = None if Path(recipe.model_id).is_dir() else recipe.revision
    tokenizer = AutoTokenizer.from_pretrained(recipe.model_id, revision=revision)
    codes, ids = codebook(lambda text: tokenizer.encode(text, add_special_tokens=False))

    return tokenizer, ids, prompt_contract(tokenizer, recipe, codes, ids)


def schedule_of(recipe: Recipe, total: int, validation: Any, predict_at: list[float]) -> Json:
    """When the run measures the validation loss, starts each average and scores the record files."""
    return dict(
        validation=validation,
        measured_at=validation_steps(total, recipe.validation_runs),
        # One running mean per window, by the percentage of the steps it starts at.
        averages={round(f * 100): (int(total * f), Average()) for f in recipe.average_from},
        # Scoring on the way shows how the decisions on other data move while the training data is learned.
        scored_at={round(total * f) for f in predict_at},
    )


def train(recipe: Recipe, train_path: Path, validation_path: Path, output: Path, **options: Any) -> Json:
    """Run the recipe and write the run's records, checkpoint, predictions and exports to `output`.

    Options: `fraction`, `max_steps`, `predict` (record files), `predict_at` (fractions of the steps at which
    the record files are also scored, 0 for before the first step), `export` (bool), `device`.
    """
    fraction: float = options.get("fraction", 1.0)
    max_steps: int | None = options.get("max_steps")
    device: str = options.get("device", "cuda")
    predict_at: list[float] = sorted(set(options.get("predict_at") or []))
    seed_everything(recipe.seed, device)
    output.mkdir(parents=True, exist_ok=False)
    run = dict(fraction=fraction, max_steps=max_steps, predict_at=predict_at)
    dump(output / "config.json", dict(recipe=asdict(recipe), run=run))

    tokenizer, ids, contract = tokenizer_and_contract(recipe)
    examples, validation = prepare(recipe, (train_path, validation_path), output, tokenizer, contract, fraction)
    dump(output / "implementation-receipt.json", receipt(device))
    dump(output / CONTRACT, contract)

    model, info = build_model(recipe, ids, device)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    session = Session(model, tokenizer, contract, recipe, output, device, pad, make_loss(recipe.brier))

    batches, total = plan(examples, recipe, max_steps)
    dump(output / "batch-ids.json", [[r["id"] for r in batch] for batch in batches])
    schedule = schedule_of(recipe, total, validation, predict_at)
    session.scored, over_limit = scoring_sets(options.get("predict") or [], tokenizer, contract, recipe)
    dump(output / "predict-receipt.json", dict(left_out_over_length=over_limit, max_length=recipe.max_length))
    if 0 in schedule["scored_at"]:
        session.write_predictions("step0")

    run_steps(session, batches, total, schedule)
    save_checkpoint(session)
    schedule["training_seconds"] = time.perf_counter() - session.started  # the steps and saving the checkpoint
    summary = summarize(session, info, examples, schedule, total)
    finish(session, schedule["averages"], bool(options.get("export")))

    dump(output / "summary.json", summary)
    print("SUMMARY", json.dumps(summary), flush=True)

    return summary
