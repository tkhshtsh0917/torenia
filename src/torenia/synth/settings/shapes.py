"""The shapes of settings, facts and snippets."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypedDict

NumberSpec = tuple[str, int, int, int]
"""Unit, lowest value, highest value and step of a numeric attribute."""


ValueSpec = NumberSpec | str | None
"""A `NumberSpec` for a number, `city` or `venue` for a text value, `None` for a date."""


Attribute = tuple[str, str, ValueSpec, list[str] | None, list[str]]
"""Name, value kind (`date`, `number`, `text`), value spec, qualifier axis, near-miss attributes."""


Relation = tuple[str, str, str, list[str] | None, list[str]]
"""Relation name, target domain, how the question refers to the target, target entity types, near-miss relations."""


Entity = dict[str, str]
"""`name` as displayed, `key` that must appear verbatim in text, and `domain`."""


Fact = dict[str, Any]


Snippet = dict[str, Any]


Requirement = dict[str, Any]


Setting = dict[str, Any]


AddFact = Callable[..., str]
"""Appends a fact to the setting being built and returns its ID."""


class Undrawable(ValueError):
    """The seed leads to a setting that cannot be built as specified. The index is skipped."""


class DomainSpec(TypedDict):
    types: list[str]
    attrs: list[Attribute]


SCHEMA = "torenia-setting-v2"


SCHEMA_V3 = "torenia-setting-v3"  # bridge and document settings
