"""Averaging the weight change over the last part of a run."""

from __future__ import annotations

from typing import Any


def lora_deltas(backbone: Any) -> dict[str, Any]:
    """The weight change of every adapted layer, B x A x scale, in float32, by the layer's name in the model."""
    deltas = {}
    for name, module in backbone.named_modules():
        if hasattr(module, "lora_A") and "default" in module.lora_A:
            a, b = module.lora_A["default"].weight, module.lora_B["default"].weight
            deltas[name.removeprefix("base_model.model.")] = (b.float() @ a.float()) * module.scaling["default"]

    return deltas


class Average:
    """The running mean of the weight changes and the head over the steps it is given."""

    def __init__(self) -> None:
        self.count = 0
        self.deltas: dict[str, Any] = {}
        self.head: Any = None

    def add(self, model: Any) -> None:
        import torch

        with torch.no_grad():
            self.count += 1
            for name, delta in lora_deltas(model.backbone).items():
                if name in self.deltas:
                    self.deltas[name] += (delta - self.deltas[name]) / self.count
                else:
                    self.deltas[name] = delta.clone()

            head = model.head.weight.detach().float()
            self.head = head.clone() if self.head is None else self.head + (head - self.head) / self.count


def load_average(model: Any, average: Average, originals: dict[str, Any]) -> None:
    """Put averaged weights into the model in memory: into the layers' own weights, with the LoRA at zero.

    Args:
        originals: the layers' weights from before any average was loaded; filled on the first call, so
            that a second average starts from the same weights.
    """
    import torch

    with torch.no_grad():
        for name, module in model.backbone.named_modules():
            if hasattr(module, "lora_A") and "default" in module.lora_A:
                key = name.removeprefix("base_model.model.")
                weight = module.base_layer.weight
                original = originals.setdefault(key, weight.detach().clone())

                weight.copy_((original.float() + average.deltas[key]).to(weight.dtype))
                module.lora_B["default"].weight.zero_()

        model.head.weight.copy_(average.head)
