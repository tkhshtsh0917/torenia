"""The conflicting value of a classic setting: another value for one requirement."""

from __future__ import annotations

import random

from .shapes import AddFact, Attribute, Entity, Fact, Requirement, Undrawable
from .values import other_value


def conflict(
    add: AddFact,
    rng: random.Random,
    seed: str,
    compare: bool,
    facts: list[Fact],
    requirements: list[Requirement],
    attrs: dict[str, Attribute],
    ents: list[Entity],
) -> None:
    """Add a conflicting value for one requirement. In a comparison, the value flips which is larger."""
    conflicted = rng.choice(requirements)
    base = next(f for f in facts if f["role"] == "support" and f["requirement"] == conflicted["id"])
    vkind, vspec = attrs[base["attribute"]][1:3]
    clash = other_value(vkind, vspec, base["value"], rng)

    if compare:
        base, clash = flipping(rng, seed, facts, conflicted, base, clash, vkind, vspec)

    add(
        ents[0] if base["key"] == ents[0]["key"] else ents[1],
        base["attribute"],
        base["qualifier"],
        clash,
        "conflict",
        requirement=base["requirement"],  # the rival's, when flipping moved the conflict to the other entity
    )


def flipping(
    rng: random.Random,
    seed: str,
    facts: list[Fact],
    conflicted: Requirement,
    base: Fact,
    clash: str,
    vkind: str,
    vspec: object,
) -> tuple[Fact, str]:
    """The support to conflict and a value for it that flips the comparison.

    A conflicting value only makes a comparison unanswerable if it flips the answer. No value can flip it
    when the rival sits at the range's edge, and drawing one would never end; the other requirement is
    conflicted then. Only such settings draw differently.

    Raises:
        Undrawable: if no value within the range can flip the comparison.
    """
    rival = next(f for f in facts if f["role"] == "support" and f["requirement"] != conflicted["id"])
    assert isinstance(vspec, tuple)
    unit, low, high, step = vspec
    mine, theirs = int(base["value"].removesuffix(unit)), int(rival["value"].removesuffix(unit))

    if (mine > theirs and theirs <= low) or (mine < theirs and theirs >= high):
        base, rival, mine, theirs = rival, base, theirs, mine
        clash = other_value(vkind, vspec, base["value"], rng)
        if (mine > theirs and theirs <= low) or (mine < theirs and theirs >= high):
            raise Undrawable(f"{seed}: no conflicting value can flip this comparison")

    # Equal values at the top of the range: a flipping value would have to be above the range.
    if mine == theirs and theirs >= high:
        raise Undrawable(f"{seed}: no conflicting value can flip this comparison")

    while (int(clash.removesuffix(unit)) > theirs) == (mine > theirs) or int(clash.removesuffix(unit)) == theirs:
        clash = other_value(vkind, vspec, base["value"], rng)

    return base, clash
