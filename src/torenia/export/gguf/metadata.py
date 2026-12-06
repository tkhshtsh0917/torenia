"""What the decision endpoint reads from a GGUF, checked against the export's contract."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from torenia.decision import KINDS, PROMPT_VERSION

Json = dict[str, Any]


TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "systemone_pplx.jinja"


CODE_PREFIX = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def check_codes(contract: Json) -> None:
    """Raises ValueError if the contract's codes and their token IDs cannot be served."""
    codes, ids = contract["codes"], contract["code_token_ids"]
    if not 2 <= len(codes) <= 255 or len(codes) != len(ids):
        raise ValueError("needs 2 to 255 codes, each with a token ID")
    if len(set(ids)) != len(ids) or len(set(codes)) != len(codes):
        raise ValueError("a code or a token ID is repeated")
    if any(not isinstance(c, str) or not c or len(c.encode()) > 32 for c in codes):
        raise ValueError("a code is empty or too long")
    if any(type(i) is not int or not 0 <= i < contract["vocab_size"] for i in ids):
        raise ValueError("a token ID is outside the vocabulary")
    if codes[:26] != CODE_PREFIX:
        raise ValueError("the codes must start with A to Z")


def checked_limits(contract: Json) -> tuple[int, float]:
    """The contract's input limit and temperature.

    Raises:
        ValueError: if the prompt format is another one, or the limit or the temperature is not usable.
    """
    if contract["prompt_version"] != PROMPT_VERSION:
        raise ValueError(f"prompt format {contract['prompt_version']!r} is not {PROMPT_VERSION!r}")

    limit = contract["max_input_tokens"]
    if type(limit) is not int or not 0 < limit <= 1048576:
        raise ValueError("the input limit is not usable")

    temperature = contract["temperature"]
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("the temperature is not usable")

    return limit, float(temperature)


def template_of(contract: Json) -> str:
    """The chat template of the decision endpoint, with the contract's prefix and suffix as Jinja literals."""
    template = TEMPLATE.read_text(encoding="utf-8")
    template = template.replace("__CAPACITY__", str(len(contract["codes"])))
    template = template.replace("__PREFIX_EXPR__", json.dumps(contract["prompt_prefix"], ensure_ascii=False))

    return template.replace("__SUFFIX_EXPR__", json.dumps(contract["prompt_suffix"], ensure_ascii=False))


def decision_metadata(contract: Json, architecture: str) -> Json:
    """The GGUF keys of the decision endpoint for a contract, without the list of template names.

    Raises:
        ValueError: if the contract's codes, token IDs, limit or temperature are not usable.
    """
    check_codes(contract)
    limit, temperature = checked_limits(contract)

    prefix = architecture + ".decision."
    return {
        prefix + "type": "pplx-decider",
        prefix + "max_input_tokens": limit,
        prefix + "compatibility.max_candidates": len(contract["codes"]),
        **{prefix + "temperature." + kind: temperature for kind in KINDS},
        "tokenizer.chat_template.systemone": template_of(contract),
    }
