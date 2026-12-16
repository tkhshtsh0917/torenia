"""The contract of an export and the prompt it fixes, as the model saw it in training."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

Json = dict[str, Any]

CONTRACT = "decision_inference.json"
EARLIER_CONTRACT = "decision-inference.json"
"""The name of the contract in exports made before 2026-12-16; still read, never written."""
PROMPT_VERSION = "saihai-pplx-json-v1"
KINDS = ("choice", "noul", "score")


def canonical_json(value: Any) -> str:
    """JSON as llama.cpp's template engine writes it: `, ` and `: ` separators, floats with six digits.

    Raises:
        ValueError: on a number that is not finite, or a value JSON cannot hold.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("a number in the input is not finite")
        return format(value, ".6g")
    if isinstance(value, list):
        return "[" + ", ".join(canonical_json(x) for x in value) + "]"
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return "{" + ", ".join(canonical_json(k) + ": " + canonical_json(v) for k, v in value.items()) + "}"

    raise ValueError("the input must hold JSON values, with strings as object keys")


def render(inp: Json, contract: Json) -> str:
    """The prompt for one input (`state`, `instructions`, `type`, `options`), as the model saw it in training.

    Raises:
        ValueError: if the type or the options do not fit the type's rules or the contract's codes.
    """
    kind = inp["type"]
    options = inp["options"]

    if kind not in KINDS:
        raise ValueError(f"unknown decision type {kind!r}")
    if len(options) < (1 if kind == "choice" else 2) or (kind == "score" and len(options) > 10):
        raise ValueError("wrong number of options for the type")
    if kind == "noul" and [o["label"] for o in options] != ["false", "true"]:
        raise ValueError("noul takes the options false and true, in that order")
    if len(options) > len(contract["codes"]):
        raise ValueError("more options than the model has codes")

    coded = []
    for code, option in zip(contract["codes"], options, strict=False):
        item = {"code": code, "label": option["label"], "definition": option["description"]}

        if kind == "score":
            value = option["value"]
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
                raise ValueError("score values must be finite numbers")
            item["numeric_value"] = value

        coded.append(item)

    payload = {"instruction": inp["instructions"], "state": inp["state"], "type": kind, "options": coded}

    return contract["prompt_prefix"] + canonical_json(payload) + contract["prompt_suffix"]


def read_contract(directory: Path) -> Json:
    """The contract of an export.

    Raises:
        ValueError: if the contract uses another prompt format than the one this file renders.
    """
    path = directory / CONTRACT
    if not path.exists() and (directory / EARLIER_CONTRACT).exists():
        path = directory / EARLIER_CONTRACT

    contract: Json = json.loads(path.read_text(encoding="utf-8"))
    if contract["prompt_version"] != PROMPT_VERSION:
        raise ValueError(f"prompt format {contract['prompt_version']!r} is not {PROMPT_VERSION!r}")

    return contract
