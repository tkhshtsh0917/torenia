"""What a twin could exchange: a near miss in place of an answer, or B named in place of a bridge."""

from __future__ import annotations

from torenia.synth.settings import Fact, Requirement, Setting

SWAPS = ("attribute", "qualifier", "entity", "related")
"""Near misses that are a full answer to another question. A value with no condition is not one of them:
whether it answers a question that names no condition is a matter of judgement."""


def can_swap(setting: Setting, r: Requirement, f: Fact, in_article: bool) -> bool:
    """Whether a twin can ask the near miss `f` in place of the requirement `r`."""
    kind = f.get("near_miss")
    bridge = setting["kind"] == "bridge"
    if f["role"] != "near_miss" or f.get("requirement") != r["id"] or kind not in SWAPS:
        return False
    if f.get("descriptor") or "compares" in f:
        return False
    # In a long article the two must be paragraphs: the square shows the article without one or the other.
    if setting.get("form") == "document" and not in_article:
        return False
    # Another entity can be asked only where the question asks one thing about one entity.
    if kind in ("entity", "related") and (bridge or len(setting["requirements"]) > 1):
        return False
    # 受付会場 holds 会場: the question check could not tell which of the two a question asks.
    return not (kind == "attribute" and (f["attribute"] in r["attribute"] or r["attribute"] in f["attribute"]))


def heads(setting: Setting) -> dict[str, Fact]:
    """The first fact of every snippet that has one, by snippet."""
    facts = {f["id"]: f for f in setting["facts"]}
    return {s["id"]: facts[s["facts"][0]] for s in setting["snippets"] if s["facts"]}


def options(setting: Setting) -> list[tuple[str, str, str, str]]:
    """What a twin could exchange: (kind, requirement, snippet with the answer, snippet the twin asks)."""
    head = heads(setting)
    bridge = setting["kind"] == "bridge"
    inside = {s["id"] for s in setting["snippets"] if "document" in s}
    found = []

    for r in setting["requirements"]:
        if bridge and not r.get("via"):
            continue  # the link: its near misses name another B or another relation, which no question here asks

        answer = next((s for s, f in head.items() if f["role"] == "support" and f.get("requirement") == r["id"]), None)
        if answer is not None:
            found += [
                ("swap", r["id"], answer, s) for s, f in head.items() if can_swap(setting, r, f, {answer, s} <= inside)
            ]

    if bridge:
        direct = next((s for s, f in head.items() if f["role"] == "direct"), None)
        about_b = next((s for s, f in head.items() if f["role"] == "support" and f.get("requirement") == "r2"), None)
        if direct and about_b:
            found.append(("named", "r2", direct, about_b))

    return found
