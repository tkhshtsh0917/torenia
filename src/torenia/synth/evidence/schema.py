"""The JSON schema of the writer's answer, for guided decoding."""

from __future__ import annotations

from typing import Any

from torenia.synth.settings import Setting

from .prompt import keys_of
from .shapes import ALL


def schema(setting: Setting, keys: list[str] | None = ALL) -> dict[str, Any]:
    """The JSON schema of the output for the given keys."""

    def obj(*fields: str) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {f: {"type": "string"} for f in fields},
            "required": list(fields),
            "additionalProperties": False,
        }

    docs = {d["id"] for d in setting.get("documents", [])}
    paragraphs = {s["id"] for s in setting["snippets"] if "document" in s}

    props: dict[str, Any] = {}
    for k in keys_of(setting, keys):
        if k == "question":
            props[k] = {"type": "string"}
        elif k in docs:
            props[k] = obj("title")
        elif k in paragraphs:
            props[k] = obj("text")
        else:
            props[k] = obj("title", "text")

    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
