"""How a value is written in a snippet."""

from __future__ import annotations

import random
import re

from .shapes import Fact, Snippet
from .wording import ALIAS_RATE, ATTRIBUTE_ALIASES, QUALIFIER_ALIASES, TITLE_ONLY_RATE


def renderings(text: str) -> list[str]:
    """Ways to write the same value. The first is the natural plain form, never 15900万円."""
    m = re.fullmatch(r"(\d+)(.+)", text)
    if not m or "年" in text:
        return [text]

    n, unit = int(m.group(1)), m.group(2)
    comma = f"{n:,}{unit}"

    if unit == "万円":
        if n >= 10000:
            oku, man = divmod(n, 10000)
            return [f"{oku}億{man}万円" if man else f"{oku}億円"]
        return [text] + ([comma] if n >= 1000 else [])

    if unit in ("円", "人") and n >= 10000:
        man, rest = divmod(n, 10000)
        return [text, comma, f"{man}万{rest}{unit}" if rest else f"{man}万{unit}"]

    if unit in ("グラム", "メートル") and n >= 1000:
        big = "キログラム" if unit == "グラム" else "キロメートル"
        return [text, comma, f"{n / 1000:g}{big}"]

    return [text] + ([comma] if n >= 1000 else [])


def phrase(fact: Fact) -> str:
    return f"{fact['qualifier']}{fact['attribute']}"


def surface(facts: list[Fact], snippets: list[Snippet], reference: dict[str, str], rng: random.Random) -> None:
    """Decide how each fact is written, with its own random stream so the rest of a setting does not move.

    `surface` holds the attribute, qualifier and value as the writer must write them; labels and
    comparisons read the canonical fields only.
    A title-only snippet names its entity in the title and refers to it in the text (`reference`).
    `reference` maps an entity key to that word (同館, 同社 ...); entities without one are always named.
    """
    for fact in facts:
        attribute, qualifier = fact["attribute"], fact["qualifier"]

        if ATTRIBUTE_ALIASES.get(attribute) and rng.random() < ALIAS_RATE:
            attribute = rng.choice(ATTRIBUTE_ALIASES[attribute])
        if QUALIFIER_ALIASES.get(qualifier) and rng.random() < ALIAS_RATE:
            qualifier = rng.choice(QUALIFIER_ALIASES[qualifier])

        fact["surface"] = dict(attribute=attribute, qualifier=qualifier, value=rng.choice(renderings(fact["value"])))
        if "supersedes" in fact:
            fact["surface"]["supersedes"] = rng.choice(renderings(fact["supersedes"]))

    by_id = {f["id"]: f for f in facts}
    for snippet in snippets:
        keys = {by_id[fid]["key"] for fid in snippet["facts"]}

        # The reference word (同館, 同社 ...) fits the setting's own entities only, not the outsider fact.
        if snippet.get("compare"):
            continue  # a comparison names both entities
        if len(keys) == 1 and keys <= set(reference) and rng.random() < TITLE_ONLY_RATE:
            snippet["mention"] = "title_only"
            snippet["reference"] = reference[next(iter(keys))]
