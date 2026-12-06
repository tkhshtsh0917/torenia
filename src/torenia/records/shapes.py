"""The shapes of a row, a record and an instruction variant, and the names of the record protocols."""

from __future__ import annotations

from typing import Any, TypeVar

Row = dict[str, Any]
"""An accepted row (`torenia-row-v1`): question, evidence with roles, requirements, label, provenance."""


Record = dict[str, Any]
"""A saihai record: `id`, `group_id`, `subset`, `input`, `target` and `metadata`."""


Variant = dict[str, Any]
"""One wording of a question: `id`, `question`, `polarity`, `instructions` and `criteria`."""


T = TypeVar("T")


# The protocol names are part of the data format and stay as they are.
PROTOCOL = "torenia-saihai-noul-v1"


PROTOCOL_V2 = "torenia-saihai-noul-v2"


QUESTION_ID = "sufficient"


PLACEHOLDER = "{requirement}"
