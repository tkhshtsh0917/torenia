"""Settings whose question names its entities (single, multi, compare)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

from .compare import comparisons, harmless_variant
from .conflict import conflict
from .domains import CLASSIC, DOMAINS
from .entities import entity, listed, mirrored, places, related
from .extras import extras
from .facts import fact_adder
from .layout import irrelevant, snippets
from .names import FIRST, SERIES
from .near import every_near_miss, near_miss
from .people import RELATED
from .shapes import SCHEMA, AddFact, Attribute, Entity, Fact, Requirement, Setting
from .surface import surface
from .values import value
from .wording import KINDS, REFERENCE

Target = tuple[Entity, Attribute]


def cast(rng: random.Random, domain: str) -> tuple[str, str, list[str], list[Entity]]:
    """The kind of setting, the first kanji, three place names, and three entities that share that kanji.

    The target(s) and a sibling to confuse them with.
    """
    kind = rng.choices([k for k, _ in KINDS], [w for _, w in KINDS])[0]
    kind_word = rng.choice(DOMAINS[domain]["types"])

    head = rng.choice(FIRST)
    names = places(rng, 3, first=head)
    series = rng.sample(SERIES, 3)
    ents = [entity(domain, names[i], rng, kind_word, series[i]) for i in range(3)]

    return kind, head, names, ents


def additions(
    add: AddFact, setting: Setting, options: dict[str, Any], scene: dict[str, Any], site_places: list[str]
) -> None:
    """The facts and snippets the options add, each from a stream of its own, then the surface forms."""
    facts, requirements, out = setting["facts"], setting["requirements"], setting["snippets"]
    seed, kind, ents, attrs, asked = setting["seed"], setting["kind"], scene["ents"], scene["attrs"], scene["asked"]

    extras(add, facts, requirements, attrs, {e["key"]: e for e in ents}, out, seed, site_places)
    compare = kind == "compare"
    if compare and options["comparison"] and random.Random(f"{seed}|v3-pick").random() < options["comparison"]:
        comparisons(add, facts, requirements, asked[0], ents, out, seed, site_places)
    if compare and options["variants"] and random.Random(f"{seed}|variant-pick").random() < options["variants"]:
        harmless_variant(add, facts, asked[0], ents, out, seed, site_places)
    if options["near"]:
        by_key = {e["key"]: e for e in ents}
        beside = {e["key"]: scene["sibling"] for e in ents}
        every_near_miss(add, facts, requirements, attrs, by_key, beside, out, seed, site_places)

    reference = {e["key"]: REFERENCE[setting["domain"]] for e in ents}
    surface(facts, out, reference, random.Random(f"{seed}|surface"))


def build(
    index: int,
    base_seed: str,
    domains: Sequence[str] = CLASSIC,
    comparison: float = 0.0,
    near: bool = False,
    people: bool = False,
    mirror: bool = False,
    variants: float = 0.0,
) -> Setting:
    """A classic setting: the question names its entities (single, multi or compare).

    `comparison` is the share of compare settings that also get a statement of which entity is larger,
    `near` gives each requirement every kind of near miss, and `people` adds the attribute whose value is a
    person. `mirror` exchanges, in half of the cases, an asked attribute with one of its near misses, and the
    asked entity with an entity related to it. `variants` is the share of compare settings that get a second
    value which leaves the answer as it is. 0 and False draw the plain classic setting.
    """
    seed = f"{base_seed}:{index}"
    rng = random.Random(seed)
    domain = domains[index % len(domains)]
    every = listed(domain, people)
    kind, head, names, ents = cast(rng, domain)
    attrs = {a[0]: a for a in every}

    asked, targets, sibling = chosen(rng, kind, every, ents)
    if mirror:
        asked, targets = turned(seed, kind, domain, asked, attrs, ents)

    facts: list[Fact] = []
    requirements: list[Requirement] = []
    add = fact_adder(facts)
    supports(add, rng, targets, sibling, requirements)
    conflict(add, rng, seed, kind == "compare", facts, requirements, attrs, ents)

    pool, outside = irrelevant(add, rng, asked, every, ents[0], domains, domain, head)
    out, site_places = snippets(rng, facts, pool, outside, head, names[0])

    setting: Setting = dict(
        schema=SCHEMA,
        id=f"set-{base_seed}-{index:05d}",
        seed=seed,
        domain=domain,
        kind=kind,
        entities=[e["name"] for e in ents[: 2 if kind == "compare" else 1]],
        requirements=requirements,
        facts=facts,
        snippets=out,
    )
    options = dict(comparison=comparison, variants=variants, near=near)
    scene = dict(ents=ents, attrs=attrs, asked=asked, sibling=sibling)
    additions(add, setting, options, scene, site_places)
    if kind == "compare":
        qualifier = requirements[0]["qualifier"]
        setting["comparison"] = dict(attribute=asked[0][0], qualifier=qualifier, ask="どちらが大きいか")

    return setting


def chosen(
    rng: random.Random, kind: str, every: list[Attribute], ents: list[Entity]
) -> tuple[list[Attribute], list[Target], Entity]:
    """The asked attributes, the (entity, attribute) of every requirement, and the sibling entity."""
    if kind == "compare":
        numeric = [a for a in every if a[1] == "number"]
        asked = [rng.choice(numeric)]
        return asked, [(ents[0], asked[0]), (ents[1], asked[0])], ents[2]

    count = 1 if kind == "single" else rng.choice([2, 2, 3])
    asked = rng.sample(every, min(count, len(every)))
    return asked, [(ents[0], a) for a in asked], ents[1]


def turned(
    seed: str, kind: str, domain: str, asked: list[Attribute], attrs: dict[str, Attribute], ents: list[Entity]
) -> tuple[list[Attribute], list[Target]]:
    """Mirror the asked attributes, and in half of the cases ask about an entity related to the main one.

    Updates `attrs` and `ents` in place.
    """
    turn = random.Random(f"{seed}|v3-mirror")
    asked = [mirrored(a, turn) for a in asked]
    attrs |= {a[0]: a for a in asked}

    if kind != "compare" and domain in RELATED and turn.random() < 0.5:
        main = related(ents[0], turn)
        ents[0] = main | dict(base_name=ents[0]["name"], base_key=ents[0]["key"])

    return asked, [(e, a) for e in ents[: 2 if kind == "compare" else 1] for a in asked]


def supports(
    add: AddFact, rng: random.Random, targets: list[Target], sibling: Entity, requirements: list[Requirement]
) -> None:
    """Per requirement: the support fact and one near miss."""
    shared_qualifier: dict[tuple[str, ...] | str, str] = {}

    for number, (ent, attr) in enumerate(targets, 1):
        name, vkind, vspec, axis, decoys = attr

        # Attributes on the same axis (e.g. 第5回の) share one qualifier within a question.
        axis_key = tuple(axis) if axis else name
        if axis_key not in shared_qualifier:
            shared_qualifier[axis_key] = rng.choice(axis) if axis else ""
        qualifier = shared_qualifier[axis_key]

        true_value = value(vkind, vspec, rng)
        rid = f"r{number}"
        requirements.append(dict(id=rid, entity=ent["name"], key=ent["key"], attribute=name, qualifier=qualifier))

        add(ent, name, qualifier, true_value, "support", requirement=rid)
        near_miss(add, rng, ent, sibling, (name, vkind, vspec, axis, decoys), qualifier, true_value, rid)
