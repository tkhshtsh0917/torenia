"""The language model with its LoRA, and the head over the candidate codes."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from .recipe import PROJECTIONS, Json, Recipe


def language_model(recipe: Recipe, token_ids: list[int], device: str) -> tuple[Any, Any]:
    """The base's language model, and the head that starts as its output rows of the code tokens, in float32."""
    import torch
    from torch import nn
    from transformers import Qwen3_5ForConditionalGeneration

    # Loaded in the class the base is published in; only its language model is kept.
    original = Qwen3_5ForConditionalGeneration.from_pretrained(
        recipe.model_id,
        revision=None if Path(recipe.model_id).is_dir() else recipe.revision,
        dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        attn_implementation="sdpa",
        device_map={"": device},
    )

    head = nn.Linear(
        original.config.text_config.hidden_size, len(token_ids), bias=False, device=device, dtype=torch.float32
    )
    with torch.no_grad():
        head.weight.copy_(original.lm_head.weight[token_ids].float())

    backbone = original.model.language_model
    del original
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    backbone.config.use_cache = False

    return backbone, head


def adapted_layers(backbone: Any) -> list[str]:
    """The layers that get a LoRA.

    Raises:
        ValueError: if a kind of projection is not in the model.
    """
    from torch import nn

    adapted = [
        name
        for name, module in backbone.named_modules()
        if name.rsplit(".", 1)[-1] in PROJECTIONS and isinstance(module, nn.Linear)
    ]
    missing = set(PROJECTIONS) - {name.rsplit(".", 1)[-1] for name in adapted}
    if missing:
        raise ValueError(f"the model has no {sorted(missing)}")

    return adapted


def build_model(recipe: Recipe, token_ids: list[int], device: str) -> tuple[Any, Json]:
    """The language model with a LoRA on every projection, and the head over the candidate codes.

    The hidden state of the last token goes through the head.
    """
    from peft import LoraConfig, get_peft_model
    from torch import nn

    backbone, head = language_model(recipe, token_ids, device)
    if recipe.head_learning_rate == 0:
        # Exclude head gradients from clipping while preserving gradients into the backbone.
        head.requires_grad_(False)
    adapted = adapted_layers(backbone)
    lora = LoraConfig(
        r=recipe.rank,
        lora_alpha=recipe.alpha,
        lora_dropout=recipe.lora_dropout,
        target_modules=list(PROJECTIONS),
        bias="none",
    )
    backbone = get_peft_model(backbone, lora)
    if recipe.gradient_checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    fast = recipe.kernels and device.startswith("cuda")
    if fast:
        enable_kernels(backbone)

    model = nn.ModuleDict(dict(backbone=backbone, head=head))
    info = dict(
        adapted_modules=len(adapted),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        head_parameters=head.weight.numel(),
        linear_attention="kernels-community/fla" if fast else "reference",
    )

    return model, info


def enable_kernels(backbone: Any) -> None:
    """Use the fast kernel for the linear-attention blocks. The other kernels need a newer torch."""
    import kernels
    from transformers.integrations import hub_kernels

    mapping = {
        **hub_kernels.get_kernel_mapping_transformers(),
        "causal_conv1d_fn": {},
        "causal_conv1d_update": {},
        "rotary_pos_emb": {},
    }
    with kernels.use_kernel_mapping(mapping, inherit_mapping=False):
        kernels.kernelize(backbone.get_base_model(), device="cuda", mode=kernels.Mode.TRAINING)
