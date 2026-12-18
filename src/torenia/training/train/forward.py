"""One forward pass: the batch, the logits over the candidate codes, and the pair term of the loss."""

from __future__ import annotations

from typing import Any

from .batches import is_sufficient
from .recipe import Example, Json


def logits_of(model: Any, input_ids: Any, attention_mask: Any) -> Any:
    """Logits over the candidate codes: the hidden state of the last token, through the head."""
    import torch

    hidden = model.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    last = attention_mask.sum(-1) - 1  # padded on the right, never cut
    state = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]

    logits: Any = model.head(state.float())
    return logits


def collate(rows: list[Example], pad: int, device: str) -> Json:
    """Pad a batch on the right and move it to the device."""
    import torch

    width = max(len(r["input_ids"]) for r in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    attention = torch.zeros_like(ids)
    target = torch.zeros((len(rows), max(len(r["probabilities"]) for r in rows)), dtype=torch.float32)
    options = torch.zeros_like(target, dtype=torch.bool)

    for i, r in enumerate(rows):
        n = len(r["input_ids"])
        ids[i, :n] = torch.tensor(r["input_ids"])
        attention[i, :n] = 1
        count = len(r["probabilities"])
        target[i, :count] = torch.tensor(r["probabilities"])
        options[i, :count] = True

    return dict(
        input_ids=ids.to(device),
        attention_mask=attention.to(device),
        target=target.to(device),
        options=options.to(device),
    )


def pair_term(masked: Any, rows: list[Example], margin: float) -> Any:
    """softplus(margin - (z of the sufficient record - z of the insufficient one)); None for other batches."""
    import torch

    if len(rows) != 2 or is_sufficient(rows[0]) == is_sufficient(rows[1]):
        return None

    z = masked[:, 1] - masked[:, 0]
    gap = z[0] - z[1] if is_sufficient(rows[0]) else z[1] - z[0]
    return torch.nn.functional.softplus(margin - gap)
