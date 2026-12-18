"""The validation loss and the predictions of the model in memory."""

from __future__ import annotations

import math
from typing import Any

from .forward import collate, logits_of
from .recipe import Example, Json


def validation_loss(model: Any, rows: list[Example], pad: int, device: str) -> Json:
    """The cross entropy on the validation sample, overall and by subset."""
    import torch

    was_training = model.training
    totals: dict[str, list[float]] = {}
    model.eval()
    try:
        with torch.inference_mode():
            for row in rows:
                batch = collate([row], pad, device)
                log_p = (
                    logits_of(model, batch["input_ids"], batch["attention_mask"])[:, : len(row["probabilities"])]
                    .float()
                    .log_softmax(-1)
                )
                loss = float(-(batch["target"] * log_p).sum(-1))
                if not math.isfinite(loss):
                    raise FloatingPointError("the validation loss is not finite")
                totals.setdefault(row["subset"], []).append(loss)
    finally:
        model.train(was_training)

    count = sum(len(v) for v in totals.values())
    return dict(
        loss=sum(sum(v) for v in totals.values()) / count,
        examples=count,
        subsets={k: dict(loss=sum(v) / len(v), examples=len(v)) for k, v in totals.items()},
    )


def predict(model: Any, rows: list[Example], pad: int, device: str, batch_size: int = 8) -> list[Json]:
    """For every record, with the model in memory: option probabilities for typed rows, or p and z for noul."""
    import torch

    model.eval()
    by_length = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
    out: list[Json] = [{} for _ in rows]

    with torch.inference_mode():
        for start in range(0, len(by_length), batch_size):
            chosen = by_length[start : start + batch_size]
            batch = collate([rows[i] for i in chosen], pad, device)
            logits = logits_of(model, batch["input_ids"], batch["attention_mask"])[
                :, : batch["options"].shape[1]
            ].float()
            logits = logits.masked_fill(~batch["options"], -torch.inf)
            gap = (logits[:, 1] - logits[:, 0]).cpu().tolist()
            p = logits.softmax(-1).cpu().tolist()

            for i, z_i, p_i in zip(chosen, gap, p, strict=True):
                row = rows[i]
                if row["input"]["type"] == "noul":
                    out[i] = dict(id=row["id"], p=p_i[1], z=z_i)
                else:
                    out[i] = dict(id=row["id"], probabilities=p_i[: len(row["probabilities"])])

    return out
