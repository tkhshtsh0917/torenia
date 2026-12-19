"""The optimizer steps: accumulating the batches, taking the step, and logging it."""

from __future__ import annotations

import json
import random
import time
from typing import Any

from torenia.decision import render

from .batches import learning_rate_factor, shuffled_evidence
from .data import dump
from .forward import collate, logits_of, pair_term
from .recipe import Example, Json
from .scoring import validation_loss
from .session import Session


def shown_rows(session: Session, rows: list[Example], order: random.Random) -> list[Example]:
    """The rows of a batch as trained: with `shuffle_evidence`, some with their evidence in another order."""
    if not session.recipe.shuffle_evidence:
        return rows

    shown = []
    for r in rows:
        if (
            isinstance(r["input"]["state"], dict)
            and "evidence" in r["input"]["state"]
            and order.random() < session.recipe.shuffle_evidence
        ):
            changed = shuffled_evidence(r["input"], order)
            r = dict(r, input_ids=session.tokenizer.encode(render(changed, session.contract), add_special_tokens=False))
        shown.append(r)

    return shown


def accumulate(session: Session, chunk: list[list[Example]], loss_of: Any, order: random.Random) -> float:
    """Back-propagate the batches of one step; the step's mean loss."""
    import torch

    recipe = session.recipe
    count = sum(len(b) for b in chunk)
    running = 0.0
    session.model.train()

    for rows in chunk:
        shown = shown_rows(session, rows, order)
        batch = collate(shown, session.pad, session.device)
        logits = logits_of(session.model, batch["input_ids"], batch["attention_mask"])
        if recipe.pool_weight == 1 and all(r.get("loss_weight", 1) == 1 for r in shown):
            loss, masked = loss_of(logits, batch["target"], batch["options"])
        else:
            weights = batch["target"].new_tensor(
                [r.get("loss_weight", 1.0) * (recipe.pool_weight if r.get("pooled") else 1.0) for r in shown]
            )
            loss, masked = loss_of(logits, batch["target"], batch["options"], weights)
        if recipe.pair_weight:
            extra = pair_term(masked, shown, recipe.pair_margin)
            if extra is not None:
                loss = loss + recipe.pair_weight * extra
        if not torch.isfinite(loss):
            raise FloatingPointError("the loss is not finite")

        (loss * len(shown) / count).backward()
        running += loss.item() * len(shown) / count
        session.seen += len(shown)

    return running


def apply_step(session: Session, opt: Any, initial: list[float], step: int, total: int) -> float:
    """Clip the gradients, set the learning rates of the step and take it; the gradient norm before clipping."""
    import torch

    recipe = session.recipe
    norm = torch.nn.utils.clip_grad_norm_(session.model.parameters(), recipe.max_grad_norm)
    if not torch.isfinite(norm):
        raise FloatingPointError("the gradients are not finite")

    factor = learning_rate_factor(step, total, recipe.warmup_ratio)
    for group, rate in zip(opt.param_groups, initial, strict=True):
        group["lr"] = rate * factor
    opt.step()
    opt.zero_grad(set_to_none=True)

    return float(norm)


def measure(session: Session, validation: list[Example], step: int, row: Json) -> None:
    """Add the validation loss after `step` to the history and to the step's log row."""
    measured = validation_loss(session.model, validation, session.pad, session.device)
    measured["step"] = step
    session.validation_history.append(measured)
    dump(session.output / "validation-history.json", session.validation_history)
    row["validation_loss"] = measured["loss"]


def optimizer(session: Session) -> tuple[Any, list[float]]:
    """AdamW over the LoRA and the head, each with its own learning rate; and those rates."""
    import torch

    model, recipe = session.model, session.recipe
    groups = [
        dict(params=[p for p in model.backbone.parameters() if p.requires_grad], lr=recipe.learning_rate),
    ]
    if recipe.head_learning_rate:
        groups.append(dict(params=list(model.head.parameters()), lr=recipe.head_learning_rate))
    opt = torch.optim.AdamW(groups, weight_decay=recipe.weight_decay)

    return opt, [g["lr"] for g in opt.param_groups]


def run_steps(session: Session, batches: list[list[Example]], total: int, schedule: Json) -> None:
    """Train for `total` steps, averaging, validating and scoring at the steps the schedule names."""
    recipe = session.recipe
    opt, initial = optimizer(session)
    loss_of = session.loss_of
    order = random.Random(f"{recipe.seed}|evidence")
    start = session.started = time.perf_counter()
    opt.zero_grad(set_to_none=True)

    with (session.output / "train-log.jsonl").open("w", encoding="utf-8") as log:
        for step in range(total):
            chunk = batches[step * recipe.gradient_accumulation : (step + 1) * recipe.gradient_accumulation]
            running = accumulate(session, chunk, loss_of, order)
            norm = apply_step(session, opt, initial, step, total)
            for first, average in schedule["averages"].values():
                if step >= first:
                    average.add(session.model)

            row: Json = dict(
                step=step + 1, loss=running, gradient_norm=norm, examples=session.seen,
                learning_rates=[g["lr"] for g in opt.param_groups], elapsed_seconds=time.perf_counter() - start,
            )  # fmt: skip
            if step + 1 in schedule["measured_at"]:
                measure(session, schedule["validation"], step + 1, row)
            if step + 1 in schedule["scored_at"] and step + 1 < total:
                session.write_predictions(f"step{step + 1}")

            session.history.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == total:
                print("STEP", json.dumps(row), flush=True)
