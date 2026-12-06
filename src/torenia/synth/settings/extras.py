"""Extra facts: conflicts, corrections and irrelevant facts."""

from __future__ import annotations

import random

from .shapes import AddFact, Attribute, Entity, Fact, Requirement, Snippet
from .sites import SITES, STYLES
from .values import other_value
from .wording import CORRECTION_RATE, DROP_RATE


def extras(
    add: AddFact,
    facts: list[Fact],
    requirements: list[Requirement],
    attrs: dict[str, Attribute],
    by_key: dict[str, Entity],
    out: list[Snippet],
    seed: str,
    site_names: list[str],
) -> None:
    """Facts and snippets added to the first form of setting.

    They draw from their own stream and come after the first ones.
    """
    extra = random.Random(f"{seed}|v2")
    for r in requirements:
        dropped_qualifier(add, extra, facts, r, attrs, by_key, (out, site_names))
    correction(add, extra, facts, by_key, (out, site_names))


def shown(extra: random.Random, fid: str, at: tuple[list[Snippet], list[str]], **flags: bool) -> None:
    """A snippet of its own for the fact, with a style and a site drawn from the stream."""
    out, site_names = at
    style = extra.choice(STYLES)
    site = extra.choice(SITES).format(p=extra.choice(site_names))
    out.append(dict(id=f"s{len(out) + 1}", facts=[fid], style=style, **flags, site=site))


def dropped_qualifier(
    add: AddFact,
    extra: random.Random,
    facts: list[Fact],
    r: Requirement,
    attrs: dict[str, Attribute],
    by_key: dict[str, Entity],
    at: tuple[list[Snippet], list[str]],
) -> None:
    """Sometimes, a near miss that states the value without the qualifier the question asks for."""
    name = r["attribute"]
    axis = attrs[name][3] if name in attrs else None  # a bridge link has no qualifier axis
    if not (r["qualifier"] and axis and len(axis) > 1 and extra.random() < DROP_RATE):
        return

    support = next(f for f in facts if f["role"] == "support" and f["requirement"] == r["id"])
    vkind, vspec = attrs[name][1:3]
    dropped = support["value"] if extra.random() < 0.5 else other_value(vkind, vspec, support["value"], extra)
    fid = add(
        by_key[support["key"]], name, "", dropped, "near_miss", requirement=r["id"], near_miss="qualifier_dropped",
        axis=list(axis),
    )  # fmt: skip
    shown(extra, fid, at, bare=True)


def correction(
    add: AddFact,
    extra: random.Random,
    facts: list[Fact],
    by_key: dict[str, Entity],
    at: tuple[list[Snippet], list[str]],
) -> None:
    """Sometimes, a snippet that corrects the conflicting value explicitly."""
    conflict = next(f for f in facts if f["role"] == "conflict")
    if extra.random() >= CORRECTION_RATE:
        return

    support = next(f for f in facts if f["role"] == "support" and f["requirement"] == conflict["requirement"])
    fid = add(
        by_key[support["key"]],
        support["attribute"],
        support["qualifier"],
        support["value"],
        "correction",
        requirement=support["requirement"],
        supersedes=conflict["value"],
        **({"link": support["link"]} if "link" in support else {}),
    )
    shown(extra, fid, at, correction=True)
