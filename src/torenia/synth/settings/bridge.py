"""Bridge settings: the question asks for an attribute of the entity that a relation of A points to."""

from __future__ import annotations

import random
from collections.abc import Sequence

from .bridge_facts import Cast, asked, bridge_conflict, link, unrelated
from .bridge_snippets import carried, placed, stated
from .domains import CLASSIC, DOMAINS
from .entities import entity, listed, places
from .extras import extras
from .facts import fact_adder
from .names import FIRST, SERIES
from .near import every_near_miss
from .people import RELATIONS
from .shapes import SCHEMA_V3, AddFact, Attribute, Fact, Requirement, Setting
from .surface import surface
from .wording import REFERENCE


def build_bridge(
    index: int,
    base_seed: str,
    domains: Sequence[str] = CLASSIC,
    near: bool = False,
    direct: bool = False,
    people: bool = False,
    mirror: bool = False,
) -> Setting:
    """A two-step question: `r1` links A to B (the bridge), `r2` asks an attribute of B without naming B.

    `near` gives `r2` every kind of near miss, and `direct` adds a snippet that states the answer in the
    question's own words (「○○の運営元の設立日は…」), which answers the question without the link.
    """
    seed = f"{base_seed}:{index}"
    rng = random.Random(f"{seed}|bridge")

    domain = domains[index % len(domains)]
    relation, target, refer, types, link_decoys = rng.choice(RELATIONS[domain])
    tevery = listed(target, people)
    cast, avoid = drawn_cast(rng, domain, target, types)

    facts: list[Fact] = []
    add = fact_adder(facts)
    link(add, rng, cast, relation, link_decoys)
    attr, qualifier, true_value = asked(add, rng, seed, cast, tevery, mirror)
    bridge_conflict(add, rng, cast, relation, attr, qualifier, true_value)
    pool, outside = unrelated(add, rng, cast, domains, domain, target, attr, tevery, avoid)

    groups = carried(rng, facts, pool, outside)
    site_names = places(rng, 3, avoid=avoid)
    out = placed(rng, groups, site_names)

    named = refer.format(a=cast.a["name"])
    requirements = bridge_requirements(cast, relation, named, attr[0], qualifier)

    setting: Setting = dict(
        schema=SCHEMA_V3,
        id=f"set-{base_seed}-{index:05d}",
        seed=seed,
        domain=domain,
        kind="bridge",
        entities=[cast.a["name"]],
        bridge=dict(relation=relation, refer=named, target=cast.b["name"], target_domain=target),
        requirements=requirements,
        facts=facts,
        snippets=out,
    )
    answer = (attr, qualifier, true_value)
    additions(add, setting, cast, (tevery, answer), dict(near=near, direct=direct), site_names)

    return setting


def additions(
    add: AddFact,
    setting: Setting,
    cast: Cast,
    asked_of_b: tuple[list[Attribute], tuple[Attribute, str, str]],
    options: dict[str, bool],
    site_names: list[str],
) -> None:
    """The facts and snippets the options add, each from a stream of its own, then the surface forms."""
    facts, requirements, out, seed = setting["facts"], setting["requirements"], setting["snippets"], setting["seed"]
    tevery, (attr, qualifier, true_value) = asked_of_b
    domain, target = setting["domain"], setting["bridge"]["target_domain"]

    by_key = {e["key"]: e for e in (cast.a, cast.a2, cast.b, cast.b2)}
    tattrs: dict[str, Attribute] = {t[0]: t for t in tevery} | {attr[0]: attr}
    extras(add, facts, requirements, tattrs, by_key, out, seed, site_names)
    if options["near"]:
        every_near_miss(add, facts, requirements, tattrs, by_key, {cast.b["key"]: cast.b2}, out, seed, site_names)
    if options["direct"]:
        named = setting["bridge"]["refer"]
        stated(add, seed, named, target, attr, qualifier, true_value, tevery, out, site_names)

    reference = {e["key"]: REFERENCE[domain] for e in (cast.a, cast.a2)}
    reference |= {e["key"]: REFERENCE[target] for e in (cast.b, cast.b2)}
    surface(facts, out, reference, random.Random(f"{seed}|surface"))


def drawn_cast(rng: random.Random, domain: str, target: str, types: list[str] | None) -> tuple[Cast, str]:
    """The entities of the setting, and the first characters other names must avoid."""
    spec, tspec = DOMAINS[domain], DOMAINS[target]
    head = rng.choice(FIRST)
    thead = rng.choice([c for c in FIRST if c != head])
    series = rng.sample(SERIES, 6)
    kind_word, tword = rng.choice(spec["types"]), rng.choice(types or tspec["types"])

    a, a2 = [entity(domain, n, rng, kind_word, series[i]) for i, n in enumerate(places(rng, 2, first=head))]
    b, b2 = [entity(target, n, rng, tword, series[2 + i]) for i, n in enumerate(places(rng, 2, first=thead))]
    c, d = [
        entity(target, n, rng, rng.choice(types or tspec["types"]), series[4 + i])
        for i, n in enumerate(places(rng, 2, avoid=head + thead))
    ]

    return Cast(a, a2, b, b2, c, d), head + thead


def bridge_requirements(cast: Cast, relation: str, named: str, name: str, qualifier: str) -> list[Requirement]:
    """r1 is the link; r2, the asked attribute, holds only when the link is also shown (`via`)."""
    a, b = cast.a, cast.b
    return [
        dict(id="r1", entity=a["name"], key=a["key"], attribute=relation, qualifier="", phrase=f"{named}の名称"),
        dict(id="r2", entity=b["name"], key=b["key"], attribute=name, qualifier=qualifier, via="r1",
             phrase=f"{named}の{qualifier}{name}"),
    ]  # fmt: skip
