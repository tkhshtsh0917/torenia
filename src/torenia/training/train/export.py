"""The text-only export that torenia.decision loads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torenia.decision import CONTRACT

from .data import dump
from .recipe import Json, Recipe


def write_export(backbone: Any, head: Any, tokenizer: Any, recipe: Recipe, contract: Json, output: Path) -> Json:
    """Write a text-only export: the merged language model with the head in its output rows.

    Args:
        backbone: the language model with the weight change merged in (no adapter left).
        head: the head's weight.
    """
    import torch
    from transformers import AutoModelForCausalLM

    # On the CPU, so that the GPU does not hold two models. Loaded as a causal language model: no image encoder.
    base = AutoModelForCausalLM.from_pretrained(
        recipe.model_id,
        revision=None if Path(recipe.model_id).is_dir() else recipe.revision,
        dtype=next(backbone.parameters()).dtype,
        device_map={"": "cpu"},
    )
    base.model = backbone.to("cpu")
    base.config.tie_word_embeddings = False

    # A copy, so that writing the code rows cannot change the input embeddings of a base that ties them.
    base.lm_head.weight = torch.nn.Parameter(base.lm_head.weight.detach().clone(), requires_grad=False)
    with torch.no_grad():
        base.lm_head.weight[contract["code_token_ids"]] = head.detach().cpu().to(base.lm_head.weight.dtype)

    output.mkdir()
    base.save_pretrained(output, max_shard_size="100GB")
    tokenizer.save_pretrained(output)

    saved = dict(contract, vocab_size=base.lm_head.out_features)
    dump(output / CONTRACT, saved)
    del base

    return saved
