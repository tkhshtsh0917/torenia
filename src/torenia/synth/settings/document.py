"""Document settings: the main entity's facts become paragraphs of one long article."""

from __future__ import annotations

import random

from .shapes import SCHEMA_V3, Fact, Setting, Snippet
from .sites import ARTICLE_STYLES


def paragraphs_of(setting: Setting, facts: dict[str, Fact]) -> list[Snippet]:
    """The snippets that become paragraphs: about the main entity alone, with a support, near miss or irrelevant.

    A value stated without its qualifier beside the qualified one would read as a contradiction inside one
    article, so that near miss stays a separate snippet from another site.
    """
    main = setting["requirements"][0]["key"]
    return [
        s
        for s in setting["snippets"]
        if all(facts[f]["key"] == main for f in s["facts"])
        and facts[s["facts"][0]]["role"] in ("support", "near_miss", "irrelevant")
        and not s.get("bare")
    ]


def into_article(s: Snippet) -> None:
    """Make a snippet a paragraph of the article, in place.

    Inside an article the entity is named by the title and the lead; there is no per-snippet title rule.
    """
    s["document"] = "d1"
    for key in ("mention", "reference", "style", "site"):
        s.pop(key, None)


def as_document(setting: Setting) -> Setting:
    """Turn a classic single or multi setting into a document setting, in place.

    The main entity's own facts (support, attribute and qualifier near misses, irrelevant) become paragraphs
    of one article, framed by fact-free paragraphs. The writer writes the article in one piece. States
    then differ in which paragraphs the article keeps (torenia.synth.states). Other snippets stay separate.

    Raises:
        ValueError: if the setting is a comparison or a bridge.
    """
    if setting["kind"] not in ("single", "multi"):
        raise ValueError("only single and multi settings can become documents")

    rng = random.Random(f"{setting['seed']}|document")
    facts = {f["id"]: f for f in setting["facts"]}
    inside = paragraphs_of(setting, facts)

    # Fact-free paragraphs frame the article: a lead, one or two background paragraphs and a closing.
    parts = ["lead"] + ["background"] * rng.randint(1, 2) + ["closing"]
    frame: list[Snippet] = [dict(id=f"p{i}", facts=[], part=part) for i, part in enumerate(parts, 1)]

    middle = inside + frame[1:-1]
    rng.shuffle(middle)
    site = next(s["site"] for s in inside if facts[s["facts"][0]]["role"] == "support")

    for s in inside + frame:
        into_article(s)

    setting["snippets"] += frame
    setting["documents"] = [
        dict(
            id="d1",
            style=rng.choice(ARTICLE_STYLES),
            site=site,
            paragraphs=[s["id"] for s in [frame[0]] + middle + [frame[-1]]],
        )
    ]
    setting["schema"] = SCHEMA_V3
    setting["form"] = "document"

    return setting
