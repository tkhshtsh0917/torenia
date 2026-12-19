"""The candidate codes, the prompt contract, and the tokenized examples."""

from __future__ import annotations

import math
from typing import Any

from torenia.decision import PROMPT_VERSION, render

from .data import checked
from .recipe import LETTERS, SYSTEM, Example, Json, Recipe, Record


def codebook(encode: Any) -> tuple[list[str], list[int]]:
    """The candidate codes A..Z, AA..ZZ that are single tokens, up to 255, with their token IDs.

    Raises:
        ValueError: if fewer than two codes are single tokens, or two codes share a token.
    """
    codes: list[str] = []
    ids: list[int] = []

    for code in [*LETTERS, *(a + b for a in LETTERS for b in LETTERS)]:
        encoded = encode(code)
        if len(encoded) == 1 and len(codes) < 255:
            codes.append(code)
            ids.append(encoded[0])

    if len(ids) < 2 or len(ids) != len(set(ids)):
        raise ValueError("too few single-token codes, or two codes share a token")

    return codes, ids


def prompt_contract(tokenizer: Any, recipe: Recipe, codes: list[str], ids: list[int]) -> Json:
    """The contract of the export: the text around the question, the codes, and the limits.

    The text around the question is the base model's own chat template without thinking, with the
    fixed system message.

    Raises:
        ValueError: if the chat template does not keep the user message whole.
    """
    marker = "TORENIA_PAYLOAD_9dc8a3f2"
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": marker}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if text.count(marker) != 1:
        raise ValueError("the chat template does not keep the user message whole")
    prefix, suffix = text.split(marker)

    return dict(
        base=dict(model_id=recipe.model_id, revision=recipe.revision, model_type="qwen3_5"),
        codes=codes,
        code_token_ids=ids,
        prompt_prefix=prefix,
        prompt_suffix=suffix,
        prompt_version=PROMPT_VERSION,
        temperature=1.0,
        max_input_tokens=recipe.max_length,
        training_max_input_tokens=recipe.max_length,
        tokenizer_file="tokenizer.json",
        serialization="minja-json-6-significant-digits",
        max_score_levels=10,
    )


def tokenize(rows: list[Record], tokenizer: Any, contract: Json, limit: int) -> tuple[list[Example], list[str]]:
    """Render and tokenize the records. Records over the limit are left out and listed, never cut."""
    examples: list[Example] = []
    excluded: list[str] = []

    for row in rows:
        checked(row)
        meta = row["metadata"] if isinstance(row.get("metadata"), dict) else {}
        weight = meta.get("loss_weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight < math.inf:
            raise ValueError(f"{row['id']}: expected a finite nonnegative loss_weight")
        ids = tokenizer.encode(render(row["input"], contract), add_special_tokens=False)
        if len(ids) > limit:
            excluded.append(row["id"])
            continue

        examples.append(
            dict(
                id=row["id"],
                group=row.get("group_id", row["id"]),
                subset=row.get("subset", ""),
                pooled="pool" in meta,
                loss_weight=weight,
                input=row["input"],
                input_ids=ids,
                probabilities=row["target"]["probabilities"],
            )
        )

    return examples, excluded
