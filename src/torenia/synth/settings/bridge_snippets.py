"""The snippets of a bridge setting, and the snippets that state the answer in the question's own words."""

from __future__ import annotations

import random

from .shapes import AddFact, Attribute, Entity, Fact, Snippet
from .sites import SITES, STYLES
from .values import value


def carried(rng: random.Random, facts: list[Fact], pool: list[str], outside: str) -> list[list[str]]:
    """The fact IDs of each snippet.

    Only a fact about the same entity may share a snippet, so no snippet links A and B by accident.
    """
    by_id = {f["id"]: f for f in facts}
    groups = []

    for fact in [f for f in facts if f["role"] in ("support", "near_miss", "conflict")]:
        ids = [fact["id"]]
        same = [p for p in pool if by_id[p]["key"] == fact["key"]]
        if same and fact.get("near_miss") != "entity" and rng.random() < 0.4:
            ids.append(same[0])
            pool.remove(same[0])
        groups.append(ids)

    return groups + [[fid] for fid in pool] + [[outside]]


def placed(rng: random.Random, groups: list[list[str]], site_names: list[str]) -> list[Snippet]:
    return [
        dict(
            id=f"s{i}",
            facts=ids,
            style=rng.choice(STYLES),
            site=rng.choice(SITES).format(p=rng.choice(site_names)),
        )
        for i, ids in enumerate(groups, 1)
    ]


def stated(
    add: AddFact,
    seed: str,
    named: str,
    target: str,
    attr: Attribute,
    qualifier: str,
    true_value: str,
    tevery: list[Attribute],
    out: list[Snippet],
    site_names: list[str],
) -> None:
    """A snippet that states the answer in the question's own words (「○○の運営元の設立日は…」), which answers
    the question without the link, and the same wording about another attribute of B, which answers nothing:
    「…の運営元の」 alone is no reason to stop."""
    own = random.Random(f"{seed}|v3-direct")
    name, decoys = attr[0], attr[4]
    described: Entity = dict(name=named, key=named, domain=target)
    ids = [add(described, name, qualifier, true_value, "direct", descriptor=True)]

    apart = [t for t in tevery if t[0] not in (name, *decoys) and name not in t[4]]
    if apart:
        n, k, v, x, _ = own.choice(apart)
        ids.append(
            add(described, n, own.choice(x) if x else "", value(k, v, own), "near_miss", requirement="r2",
                near_miss="attribute", descriptor=True)
        )  # fmt: skip

    for fid in ids:
        style = own.choice(STYLES)  # drawn before the site, as the stream has always been read
        site = own.choice(SITES).format(p=own.choice(site_names))
        out.append(dict(id=f"s{len(out) + 1}", facts=[fid], style=style, descriptor=True, site=site))
