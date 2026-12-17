"""The training loss: soft-target cross entropy over the candidate codes, with an optional Brier term.

    loss = CE(target, softmax(z)) + weight * sum_k (softmax(z)_k - target_k)^2

With weight 0 this is the plain soft-target cross entropy, the loss of saihai's training code
(`saihai.training_model.soft_ce`). The Brier term is the multi-class form, summed over the candidates and
averaged over the batch. For a noul question (two candidates) it equals 2 * (p_true - target_true)^2. Unlike
CE it is bounded, so a confidently wrong row is not pushed as hard; that is the reason to compare it, not a
known gain. SearchJev's training code uses the same definition with weight 0.5.

The validation loss is computed separately and stays plain CE, so runs with and without the term are
compared on the same scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class BrierLoss:
    """Cross entropy plus `brier_weight` times a Brier term, called with the logits, the targets and the options."""

    brier_weight: float

    def __call__(
        self, logits: Tensor, target: Tensor, options: Tensor, weights: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return the loss and the masked logits.

        Args:
            logits: `[batch, codes]` logits of the candidate head.
            target: `[batch, width]` soft targets; `width` is the largest number of options in the batch.
            options: `[batch, width]` bool, true where a row has an option.
            weights: optional `[batch]` multipliers for both terms. The denominator is the row count.
        """
        # Same masking and dtype as saihai's soft_ce, so weight 0 reproduces it exactly.
        masked = logits[:, : target.shape[1]].float().masked_fill(~options, -1e9)
        log_p = masked.log_softmax(-1)
        if weights is not None and weights.shape != (target.shape[0],):
            raise ValueError("expected one weight per row")

        def mean(values: Tensor) -> Tensor:
            return values.mean() if weights is None else (weights * values).mean()

        ce = -mean((target * log_p).sum(-1))

        if self.brier_weight == 0:
            return ce, masked

        p = log_p.exp()
        brier = mean((((p - target) ** 2) * options).sum(-1))

        return ce + self.brier_weight * brier, masked


def make_loss(brier_weight: float) -> BrierLoss:
    """The loss accepts optional per-row weights in addition to the arguments of saihai's `soft_ce`.

    Raises:
        ValueError: if `brier_weight` is negative.
    """
    if brier_weight < 0:
        raise ValueError("brier_weight must be >= 0")

    return BrierLoss(brier_weight)
