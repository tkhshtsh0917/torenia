"""Adding facts to a setting while it is drawn."""

from __future__ import annotations

from typing import Any

from .shapes import AddFact, Entity, Fact


def fact_adder(facts: list[Fact]) -> AddFact:
    """A function that appends a fact to `facts`, numbering it in order, and returns its ID."""

    def add(ent: Entity, attr: str, qualifier: str, val: str, role: str, **extra: Any) -> str:
        fid = f"f{len(facts) + 1}"
        facts.append(
            dict(
                id=fid,
                entity=ent["name"],
                key=ent["key"],
                attribute=attr,
                qualifier=qualifier,
                value=val,
                role=role,
                **extra,
            )
        )
        return fid

    return add
