"""CPU checks of the training loss (`torenia.training.losses`).

Skipped where torch is not installed (the uv project does not depend on it).
"""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from torenia.training.losses import make_loss  # noqa: E402


def saihai_soft_ce(logits: Any, target: Any, options: Any) -> tuple[Any, Any]:
    """saihai 4c84b1ab, saihai/training_model.py: the loss being replaced."""
    masked = logits[:, : target.shape[1]].float().masked_fill(~options, -1e9)
    return -(target * masked.log_softmax(-1)).sum(-1).mean(), masked


def batch(seed: int = 0) -> tuple[Any, Any, Any]:
    """Four rows of bf16 logits over six codes, with two options each."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(4, 6, generator=g, dtype=torch.bfloat16)
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.3, 0.7], [1.0, 0.0]])
    options = torch.ones_like(target, dtype=torch.bool)

    return logits, target, options


def test_weight_zero_is_saihai_soft_ce() -> None:
    logits, target, options = batch()

    got, masked = make_loss(0.0)(logits, target, options)
    want, want_masked = saihai_soft_ce(logits, target, options)

    assert torch.equal(got, want) and torch.equal(masked, want_masked)


def test_brier_term_value() -> None:
    """Two candidates: the term is 2 * (p_true - target_true)^2, averaged over rows."""
    logits, target, options = batch()
    w = 0.5

    got, masked = make_loss(w)(logits, target, options)
    ce, _ = saihai_soft_ce(logits, target, options)
    p = masked.softmax(-1)[:, 1]
    brier = (2 * (p - target[:, 1]) ** 2).mean()

    assert torch.allclose(got, ce + w * brier, atol=1e-6)


def test_unused_candidates_are_ignored() -> None:
    """A row with fewer options than the batch width: the masked slot adds nothing."""
    logits = torch.tensor([[2.0, -1.0, 5.0]])
    target = torch.tensor([[1.0, 0.0, 0.0]])
    options = torch.tensor([[True, True, False]])

    got, _ = make_loss(1.0)(logits, target, options)
    p = torch.tensor([2.0, -1.0]).softmax(-1)
    want = -torch.log(p[0]) + ((p - torch.tensor([1.0, 0.0])) ** 2).sum()

    assert torch.allclose(got, want, atol=1e-6)


def test_gradient_flows_and_is_bounded_for_confident_mistakes() -> None:
    """A confidently wrong row still gets a finite, non-zero gradient."""
    z = torch.tensor([[0.0, 12.0]], requires_grad=True)  # confident "true"
    target = torch.tensor([[1.0, 0.0]])  # but the answer is false
    options = torch.ones_like(target, dtype=torch.bool)

    loss, _ = make_loss(1.0)(z, target, options)
    loss.backward()

    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def test_negative_weight_rejected() -> None:
    with pytest.raises(ValueError):
        make_loss(-0.1)


@pytest.mark.parametrize("brier", [0.0, 0.5])
def test_row_weights_multiply_both_terms_before_the_mean(brier: float) -> None:
    logits, target, options = batch()
    logits = logits.float().requires_grad_()
    weights = torch.tensor([0.5, 1.0, 0.5, 1.0])
    loss = make_loss(brier)
    got, masked = loss(logits, target, options, weights)
    expected = torch.stack(
        [w * loss(logits[i : i + 1], target[i : i + 1], options[i : i + 1])[0] for i, w in enumerate(weights)]
    ).mean()
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(torch.autograd.grad(got, logits)[0], torch.autograd.grad(expected, logits)[0])
    assert torch.equal(masked, logits[:, :2])
    with pytest.raises(ValueError, match="one weight per row"):
        loss(logits, target, options, weights[:, None])
