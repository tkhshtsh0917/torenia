"""The facts of a bridge setting: the link from A to B, the asked attribute of B, and the rest."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from .domains import DOMAINS
from .entities import entity, mirrored, places
from .names import SERIES
from .near import near_miss
from .shapes import AddFact, Attribute, Entity
from .values import other_value, value


@dataclass
class Cast:
    """A and its sibling, B and its sibling, and two unrelated entities of B's kind (a wrong link value and
    the conflicting link)."""

    a: Entity
    a2: Entity
    b: Entity
    b2: Entity
    c: Entity
    d: Entity


def link(add: AddFact, rng: random.Random, cast: Cast, relation: str, link_decoys: list[str]) -> None:
    """r1: the link from A to B, and a near miss of the link.

    Half of the link near misses point at the real B: a sibling of A that B also runs, or another relation
    between A and B. Neither says that B is A's `relation`.
    """
    add(cast.a, relation, "", cast.b["name"], "support", requirement="r1", link=cast.b["key"])

    miss_target = cast.b if rng.random() < 0.5 else cast.c
    if link_decoys and rng.random() < 0.5:
        add(cast.a, rng.choice(link_decoys), "", miss_target["name"], "near_miss", requirement="r1",
            near_miss="attribute", link=miss_target["key"])  # fmt: skip
    else:
        add(cast.a2, relation, "", miss_target["name"], "near_miss", requirement="r1",
            near_miss="entity", link=miss_target["key"])  # fmt: skip


def asked(
    add: AddFact, rng: random.Random, seed: str, cast: Cast, tevery: list[Attribute], mirror: bool
) -> tuple[Attribute, str, str]:
    """r2: an attribute of B and its near miss. Returns the attribute, its qualifier and its true value."""
    attr = rng.choice(tevery)
    if mirror:
        attr = mirrored(attr, random.Random(f"{seed}|v3-mirror"))
    name, vkind, vspec, axis, _ = attr
    qualifier = rng.choice(axis) if axis else ""
    true_value = value(vkind, vspec, rng)

    add(cast.b, name, qualifier, true_value, "support", requirement="r2")
    near_miss(add, rng, cast.b, cast.b2, attr, qualifier, true_value, "r2")

    return attr, qualifier, true_value


def bridge_conflict(
    add: AddFact, rng: random.Random, cast: Cast, relation: str, attr: Attribute, qualifier: str, true_value: str
) -> None:
    """The conflict is on the link or on the attribute."""
    if rng.random() < 0.5:
        add(cast.a, relation, "", cast.d["name"], "conflict", requirement="r1", link=cast.d["key"])
    else:
        name, vkind, vspec = attr[:3]
        add(cast.b, name, qualifier, other_value(vkind, vspec, true_value, rng), "conflict", requirement="r2")


def unrelated(
    add: AddFact,
    rng: random.Random,
    cast: Cast,
    domains: Sequence[str],
    domain: str,
    target: str,
    attr: Attribute,
    tevery: list[Attribute],
    avoid: str,
) -> tuple[list[str], str]:
    """Irrelevant facts: about A (the question asks none of A's own attributes), about B, and an outsider."""
    spec = DOMAINS[domain]
    pool = [
        add(cast.a, n, rng.choice(x) if x else "", value(k, v, rng), "irrelevant")
        for n, k, v, x, _ in rng.sample(spec["attrs"], min(2, len(spec["attrs"])))
    ]
    spare = [t for t in tevery if t[0] != attr[0] and t[0] not in attr[4]]
    if spare:
        n, k, v, x, _ = rng.choice(spare)
        pool.append(add(cast.b, n, rng.choice(x) if x else "", value(k, v, rng), "irrelevant"))

    other_domain = rng.choice([x for x in domains if x not in (domain, target)])
    odom = DOMAINS[other_domain]
    outsider = entity(other_domain, places(rng, 1, avoid=avoid)[0], rng, rng.choice(odom["types"]), rng.choice(SERIES))
    n, k, v, x, _ = rng.choice(odom["attrs"])
    outside = add(outsider, n, rng.choice(x) if x else "", value(k, v, rng), "irrelevant")

    return pool, outside
