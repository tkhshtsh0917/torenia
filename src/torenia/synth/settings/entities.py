"""Entities, related entities and mirrored attributes, drawn from a seed."""

from __future__ import annotations

import random
import re

from .domains import DOMAINS
from .names import FIRST, REAL, SECOND
from .people import PEOPLE, RELATED
from .shapes import Attribute, Entity
from .sites import HOSTS, READINGS, SITES
from .wording import COMPARE_STYLE, QUESTION_STYLES


def places(rng: random.Random, n: int, first: str | None = None, avoid: str = "") -> list[str]:
    """n distinct fictional two-kanji places, optionally sharing the first kanji (near-identical names)."""
    out: list[str] = []
    heads = [c for c in FIRST if c not in avoid]

    while len(out) < n:
        name = (first or rng.choice(heads)) + rng.choice(SECOND)
        if name not in REAL and name not in out:
            out.append(name)

    return out


def entity(domain: str, place: str, rng: random.Random, kind_word: str, series: str | None = None) -> Entity:
    """Display name and the literal key that must appear verbatim in text."""
    if domain in ("製品", "商品", "製品系列"):
        assert series is not None
        return dict(name=f"{kind_word}「{series}」", key=series, domain=domain)

    if domain == "組織":
        name = f"{place}{kind_word}" if kind_word == "文化財団" else f"株式会社{place}{kind_word}"
        return dict(name=name, key=f"{place}{kind_word}", domain=domain)

    if domain == "出版":
        return dict(name=f"『{place}{kind_word}』", key=f"{place}{kind_word}", domain=domain)

    if domain == "制度":
        return dict(name=f"{place}市{kind_word}", key=f"{place}市{kind_word}", domain=domain)

    return dict(name=f"{place}{kind_word}", key=f"{place}{kind_word}", domain=domain)


def related(ent: Entity, rng: random.Random) -> Entity:
    """An entity that belongs with `ent` and is not it (its annex, its group, its smaller model)."""
    key = rng.choice(RELATED[ent["domain"]]).format(key=ent["key"])
    return dict(name=ent["name"].replace(ent["key"], key), key=key, domain=ent["domain"])


def mirrored(attr: Attribute, rng: random.Random) -> Attribute:
    """With an even chance, the attribute and one of its near-miss attributes with their parts exchanged.

    `--mirror`. If 着工日 were only ever a near miss of 開館日, the word alone would say "keep
    searching" without the question. Mirrored, the question asks 着工日 and 開館日 is the near miss. A near
    miss whose name holds the attribute's name (受付会場, 会場) is left as it is: the question check could
    not tell which of the two a question asks.
    """
    name, kind, spec, axis, decoys = attr
    free = [d for d in decoys if name not in d and d not in name]
    if not free or rng.random() < 0.5:
        return attr

    asked = rng.choice(free)
    return (asked, kind, spec, axis, [name] + [d for d in decoys if d != asked])


def host_of(site: str) -> str:
    """The fictional host name of a site name drawn from SITES (`茜里観光ナビ` -> `akanesato-kanko.example`)."""
    for pattern, host in zip(SITES, HOSTS, strict=True):
        m = re.fullmatch(re.escape(pattern).replace(re.escape("{p}"), "(..)"), site)
        if not m:
            continue
        try:
            return host.format(r="".join(READINGS[c] for c in m.group(1))) if m.groups() else host
        except KeyError as e:
            raise ValueError(f"no reading for {e} in the site name {site}") from None

    raise ValueError(f"not a site name of SITES: {site}")


def question_style(seed: str, kind: str) -> str:
    """How the question of a setting is to be worded (`--question-styles`). Drawn from a stream of its own."""
    own = random.Random(f"{seed}|v3-question")
    style = own.choices([s for s, _ in QUESTION_STYLES], [w for _, w in QUESTION_STYLES])[0]

    return style + (COMPARE_STYLE if kind == "compare" and own.random() < 0.5 else "")


def listed(domain: str, people: bool) -> list[Attribute]:
    """The attributes of a domain; with `people` also the one whose value is a person."""
    return DOMAINS[domain]["attrs"] + ([PEOPLE[domain]] if people and domain in PEOPLE else [])
