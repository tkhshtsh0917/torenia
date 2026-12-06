"""The irrelevant facts of a classic setting and the snippets that carry its facts."""

from __future__ import annotations

import random
from collections.abc import Sequence

from .domains import DOMAINS
from .entities import entity, places
from .names import SERIES
from .shapes import AddFact, Attribute, Entity, Fact, Snippet
from .sites import SITES, STYLES
from .values import value


def irrelevant(
    add: AddFact,
    rng: random.Random,
    asked: list[Attribute],
    every: list[Attribute],
    main: Entity,
    domains: Sequence[str],
    domain: str,
    head: str,
) -> tuple[list[str], str]:
    """Two irrelevant facts about the main entity, and one about an entity of another domain."""
    asked_names = {a[0] for a in asked}
    blocked = asked_names | {d for a in asked for d in a[4]}
    spare = [a for a in every if a[0] not in blocked]

    ids = []
    for name, vkind, vspec, axis, _ in rng.sample(spare, min(2, len(spare))):
        ids.append(add(main, name, rng.choice(axis) if axis else "", value(vkind, vspec, rng), "irrelevant"))

    other_domain = rng.choice([d for d in domains if d != domain])
    odom = DOMAINS[other_domain]
    outsider = entity(other_domain, places(rng, 1, avoid=head)[0], rng, rng.choice(odom["types"]), rng.choice(SERIES))
    oname, okind, ospec, oaxis, _ = rng.choice(odom["attrs"])
    outside = add(outsider, oname, rng.choice(oaxis) if oaxis else "", value(okind, ospec, rng), "irrelevant")

    return ids, outside


def snippets(
    rng: random.Random, facts: list[Fact], pool: list[str], outside: str, head: str, main_name: str
) -> tuple[list[Snippet], list[str]]:
    """The snippets and the place names their sites draw from.

    One fact of interest per snippet, sometimes with a same-entity irrelevant fact beside it, so snippet
    length and fact count do not reveal the role.
    """
    groups = []
    for fact in facts:
        if fact["role"] in ("support", "near_miss", "conflict"):
            carried = [fact["id"]]

            # A sibling-entity near-miss stays alone: beside a fact about the target entity, a writer
            # can attach the sibling's value to the target and silently turn it into support.
            if pool and fact.get("near_miss") != "entity" and rng.random() < 0.4:
                carried.append(pool.pop(rng.randrange(len(pool))))

            groups.append(carried)
    groups += [[fid] for fid in pool] + [[outside]]

    # Site names must not look like a sibling entity (the writer confused 白谷観光ナビ with 白澄航路).
    site_places = places(rng, 3, avoid=head) + [main_name]
    out: list[Snippet] = []
    for i, carried in enumerate(groups, 1):
        site = rng.choice(SITES).format(p=rng.choice(site_places))
        out.append(dict(id=f"s{i}", facts=carried, style=rng.choice(STYLES), site=site))

    return out, site_places
