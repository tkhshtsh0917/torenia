"""Compare settings: which entity is larger, and a second value that leaves the answer as it is."""

from __future__ import annotations

import random

from .shapes import AddFact, Attribute, Entity, Fact, Requirement, Snippet, Undrawable
from .sites import SITES, STYLES
from .values import other_value
from .wording import EXCEEDS


def comparisons(
    add: AddFact,
    facts: list[Fact],
    requirements: list[Requirement],
    attr: Attribute,
    ents: list[Entity],
    out: list[Snippet],
    seed: str,
    site_names: list[str],
) -> None:
    """`comparison`, compare settings: a statement of which entity is larger, in place of the two values.

    「AはBを上回る」 answers the question without a number. One near miss is added beside it: the same
    statement about another qualifier, about a neighbouring attribute, or about the sibling entity.
    Draws from its own stream and comes after every earlier fact and snippet.
    """
    own = random.Random(f"{seed}|v3")
    name, _, vspec, _, _ = attr
    assert isinstance(vspec, tuple)
    unit = vspec[0]

    first, second = (
        next(f for f in facts if f["role"] == "support" and f["requirement"] == r["id"]) for r in requirements
    )
    if first["value"] == second["value"]:
        return
    ahead = int(first["value"].removesuffix(unit)) > int(second["value"].removesuffix(unit))
    winner, loser = (ents[0], ents[1]) if ahead else (ents[1], ents[0])
    qualifier = requirements[0]["qualifier"]

    def shown(fid: str) -> None:
        out.append(
            dict(
                id=f"s{len(out) + 1}",
                facts=[fid],
                style=own.choice(STYLES),
                compare=True,
                site=own.choice(SITES).format(p=own.choice(site_names)),
            )
        )

    shown(add(winner, name, qualifier, EXCEEDS, "comparison", compares=other(loser)))
    shown(comparison_near_miss(add, own, attr, requirements[0], (winner, loser, ents[2])))


def comparison_near_miss(
    add: AddFact, own: random.Random, attr: Attribute, requirement: Requirement, cast: tuple[Entity, Entity, Entity]
) -> str:
    """The statement beside a comparison: about the sibling entity, a neighbouring attribute or another qualifier.

    A near miss may point either way: it says nothing about the question whichever entity it puts ahead.
    """
    name, _, _, axis, decoys = attr
    winner, loser, sibling = cast
    qualifier, rid = requirement["qualifier"], requirement["id"]

    options = ["entity"] + (["attribute"] if decoys else []) + (["qualifier"] if axis and len(axis) > 1 else [])
    miss = own.choice(options)
    one, two = (winner, loser) if own.random() < 0.5 else (loser, winner)

    if miss == "entity":
        pair = (one, sibling) if own.random() < 0.5 else (sibling, one)
        return add(pair[0], name, qualifier, EXCEEDS, "near_miss", requirement=rid, near_miss="comparison_entity",
                   compares=other(pair[1]))  # fmt: skip
    if miss == "attribute":
        return add(one, own.choice(decoys), qualifier, EXCEEDS, "near_miss", requirement=rid,
                   near_miss="comparison_attribute", compares=other(two))  # fmt: skip

    assert axis is not None
    return add(one, name, own.choice([q for q in axis if q != qualifier]), EXCEEDS, "near_miss", requirement=rid,
               near_miss="comparison_qualifier", compares=other(two))  # fmt: skip


def other(ent: Entity) -> dict[str, str]:
    """The entity a comparison is made against."""
    return dict(entity=ent["name"], key=ent["key"])


def harmless_variant(
    add: AddFact,
    facts: list[Fact],
    attr: Attribute,
    ents: list[Entity],
    out: list[Snippet],
    seed: str,
    site_names: list[str],
) -> None:
    """Compare settings: a second value for one entity that leaves the answer as it is.

    Real search results often give two values for the same thing (a rounded and an exact figure, an older
    and a newer count). 「どちらが大きいか」 is still answered when both lie on the same side of the other
    entity's value. The setting's `conflict` is the value that flips the answer; this `variant` is its
    partner that does not, for the same entity. Draws from its own stream and comes after every earlier
    fact and snippet. Adds nothing when no such value exists.
    """
    own = random.Random(f"{seed}|variant")
    vspec = attr[2]
    assert isinstance(vspec, tuple)
    unit = vspec[0]

    # The conflict is found by its entity.
    clash = next(f for f in facts if f["role"] == "conflict")
    base = next(f for f in facts if f["role"] == "support" and f["key"] == clash["key"])
    rival = next(f for f in facts if f["role"] == "support" and f["key"] != clash["key"])
    mine, theirs = (int(f["value"].removesuffix(unit)) for f in (base, rival))

    # Where the range's edge moved the conflict to the other entity, the conflict carries the requirement of
    # the entity drawn first, and the per-requirement answers of the pair would be wrong: no such setting here.
    if clash["requirement"] != base["requirement"]:
        raise Undrawable(f"{seed}: the conflict was moved to the other entity")

    # Equal values: no second value can leave "which is larger" as it is.
    if mine == theirs:
        return

    candidate = same_side(attr, base["value"], (mine, theirs), own)
    if candidate is None:
        return

    ent = ents[0] if base["key"] == ents[0]["key"] else ents[1]
    fid = add(ent, base["attribute"], base["qualifier"], candidate, "variant", requirement=base["requirement"])
    site = own.choice(SITES).format(p=own.choice(site_names))
    out.append(dict(id=f"s{len(out) + 1}", facts=[fid], style=own.choice(STYLES), site=site))


def same_side(attr: Attribute, value: str, numbers: tuple[int, int], own: random.Random) -> str | None:
    """Another value of the attribute on the same side of the other entity's value; None after 200 draws."""
    _, vkind, vspec, _, _ = attr
    assert isinstance(vspec, tuple)
    mine, theirs = numbers
    for _ in range(200):
        candidate = other_value(vkind, vspec, value, own)
        number = int(candidate.removesuffix(vspec[0]))
        if number != theirs and (number > theirs) == (mine > theirs):
            return candidate

    return None
