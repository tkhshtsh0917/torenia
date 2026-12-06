"""Near misses: facts that look like a requirement but do not satisfy it."""

from __future__ import annotations

import datetime
import random
from collections.abc import Callable

from .entities import related
from .people import RELATED
from .shapes import AddFact, Attribute, Entity, Fact, Requirement, Snippet
from .sites import AFTER, BEFORE, SITES, STYLES
from .values import other_value, parse_date, show_date


def near_miss(
    add: AddFact,
    rng: random.Random,
    ent: Entity,
    sibling: Entity,
    attr: Attribute,
    qualifier: str,
    true_value: str,
    rid: str,
    only: str | None = None,
) -> None:
    """One near miss for a requirement: a sibling entity, a neighbouring attribute or another qualifier.

    `only` names the kind instead of drawing it (`every_near_miss`).
    """
    name, vkind, vspec, axis, decoys = attr

    options = ["entity"] + (["attribute"] if decoys else []) + (["qualifier"] if axis and len(axis) > 1 else [])
    miss = rng.choice(options) if only is None else only

    # Half of the near-misses reuse the true value: matching numbers must not be enough to stop.
    miss_value = true_value if rng.random() < 0.5 else other_value(vkind, vspec, true_value, rng)

    if miss == "entity":
        add(sibling, name, qualifier, miss_value, "near_miss", requirement=rid, near_miss=miss)

    elif miss == "related":
        # Mirrored (`--mirror`): the question asks about the annex, and the near miss is about the main building.
        base = dict(name=ent["base_name"], key=ent["base_key"], domain=ent["domain"]) if "base_key" in ent else None
        add(base or related(ent, rng), name, qualifier, miss_value, "near_miss", requirement=rid, near_miss=miss)

    elif miss == "attribute":
        decoy = rng.choice(decoys)
        if vkind == "date" and decoy in BEFORE | AFTER:
            miss_value = shifted(true_value, decoy, rng)
        add(ent, decoy, qualifier, miss_value, "near_miss", requirement=rid, near_miss=miss)

    else:
        assert axis is not None
        other = rng.choice([q for q in axis if q != qualifier])
        if {qualifier, other} == {"税込の", "税抜の"}:
            miss_value = taxed(true_value, other)
        add(ent, name, other, miss_value, "near_miss", requirement=rid, near_miss=miss)


def shifted(true_value: str, decoy: str, rng: random.Random) -> str:
    """A date 20 to 700 days before or after the asked one, on the side the decoy date lies."""
    shift = datetime.timedelta(days=rng.randint(20, 700))
    day = parse_date(true_value)

    return show_date(day - shift if decoy in BEFORE else day + shift)


def taxed(true_value: str, other: str) -> str:
    """The price with or without a 10% tax, so that the writer has nothing to correct."""
    amount = int(true_value.removesuffix("円"))
    return f"{round(amount * 1.1 if other == '税込の' else amount / 1.1)}円"


def every_near_miss(
    add: AddFact,
    facts: list[Fact],
    requirements: list[Requirement],
    attrs: dict[str, Attribute],
    by_key: dict[str, Entity],
    sibling: dict[str, Entity],
    out: list[Snippet],
    seed: str,
    site_names: list[str],
) -> None:
    """`--near-misses`: give each requirement every kind of near miss it can have, not one drawn at random.

    On real search the model took a statement close to the asked one as the answer (the first model of a
    series for the maker's first product, a value with no condition for the value under a condition). A
    setting with one near miss per requirement shows few of these. Each new near miss is a snippet of its
    own. Draws from its own stream and comes after every earlier fact and snippet.
    """
    own = random.Random(f"{seed}|v3-near")

    def shown(**flags: bool) -> None:
        site = own.choice(SITES).format(p=own.choice(site_names))
        out.append(dict(id=f"s{len(out) + 1}", facts=[facts[-1]["id"]], style=own.choice(STYLES), site=site, **flags))

    for r in requirements:
        if r["attribute"] in attrs:  # a bridge link's near misses are another relation or another A
            misses_of(add, own, facts, r, attrs[r["attribute"]], by_key, sibling, shown)


def misses_of(
    add: AddFact,
    own: random.Random,
    facts: list[Fact],
    r: Requirement,
    attr: Attribute,
    by_key: dict[str, Entity],
    sibling: dict[str, Entity],
    shown: Callable[..., None],
) -> None:
    """Every kind of near miss the requirement does not have yet, each shown in a snippet of its own."""
    support = next(f for f in facts if f["role"] == "support" and f["requirement"] == r["id"])
    ent = by_key[support["key"]]
    have = {f["near_miss"] for f in facts if f["role"] == "near_miss" and f["requirement"] == r["id"]}
    axis = attr[3]
    options = ["entity"] + (["attribute"] if attr[4] else []) + (["qualifier"] if axis and len(axis) > 1 else [])
    options += ["related"] if ent["domain"] in RELATED else []

    for miss in options:
        if miss not in have:
            near_miss(add, own, ent, sibling[ent["key"]], attr, r["qualifier"], support["value"], r["id"], miss)
            shown()

    # The value with no condition at all, where the question asks for it under one (as in `extras`).
    if r["qualifier"] and axis and len(axis) > 1 and "qualifier_dropped" not in have:
        same = own.random() < 0.5
        bare = support["value"] if same else other_value(attr[1], attr[2], support["value"], own)
        add(ent, attr[0], "", bare, "near_miss", requirement=r["id"], near_miss="qualifier_dropped", axis=list(axis))
        shown(bare=True)
