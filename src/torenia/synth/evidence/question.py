"""Checks of the written question: it names what it must and nothing that changes the label."""

from __future__ import annotations

import re

from torenia.synth.settings import ATTRIBUTE_ALIASES, Setting

from .prompt import written
from .shapes import Issue, Output
from .text import core, digits, norm, stated

WHICH_ONLY = (
    "いくら|いくつ|何円|何年|何人|何時間|何か月|何日|どれくらい|どのくらい|どれだけ|どの程度|それぞれ|差は|差が|の差"
)
"""Words by which a comparison question asks for the values or their difference, not only which is larger."""


def names(setting: Setting, question: str) -> list[Issue]:
    """Every requirement's entity and qualifier are named, except a bridge entity, which naming would give away."""
    issues: list[Issue] = []
    for r in setting["requirements"]:
        if r.get("via"):
            if norm(r["key"]) in question:
                issues.append(("question", "names the bridge entity", r["key"]))
        elif norm(r["key"]) not in question:
            issues.append(("question", "missing entity", r["key"]))

        if r["qualifier"] and norm(core(r["qualifier"])) not in question:
            issues.append(("question", "missing qualifier", core(r["qualifier"])))

    return issues


def asks_only_which(setting: Setting, raw: str) -> list[Issue]:
    """With a harmless second value, the label holds only for 「どちらが大きいか」.

    A question that also asks for the values, or for their difference, is not answered by two values for one entity.
    """
    if not any(f["role"] == "variant" for f in setting["facts"]):
        return []
    if not re.search("どちら|どっち|いずれ", raw) or re.search(WHICH_ONLY, raw):
        return [("question", "asks more than which is larger", raw)]

    return []


def asks_the_attributes(setting: Setting, question: str) -> list[Issue]:
    """The first two characters of each asked attribute, or of one of its other names, are in the question.

    The writer sometimes asks another attribute altogether (a product's weight where the setting asks for its
    maker's address). A comparison may ask through an adjective (「どちらが長い」), and a bridge's link is asked
    through `refer`, so neither is checked.
    """
    if setting["kind"] == "compare":
        return []

    issues: list[Issue] = []
    for r in setting["requirements"]:
        other_names = [r["attribute"], *ATTRIBUTE_ALIASES.get(r["attribute"], [])]
        link = setting["kind"] == "bridge" and not r.get("via")
        if not link and not any(norm(n[:2]) in question for n in other_names):
            issues.append(("question", "does not ask the attribute", r["attribute"]))

    return issues


def check_question(setting: Setting, out: Output) -> list[Issue]:
    """The question names what it must, names nothing that would change the label, and adds no number."""
    question = norm(out["question"])
    issues = names(setting, question) + asks_only_which(setting, out["question"])
    issues += asks_the_attributes(setting, question)

    # The writer sometimes folds a distractor into the question (asking for 第6回の会場 too), which would
    # silently change the label.
    asked = {r["attribute"] for r in setting["requirements"]}
    for f in setting["facts"]:
        if f["attribute"] not in asked and norm(f["attribute"]) in question:
            issues.append(("question", "mentions unasked attribute", f["attribute"]))

    allowed: set[str] = set().union(*(digits(r["key"] + r["qualifier"]) for r in setting["requirements"]))
    if extra := digits(out["question"]) - allowed:
        issues.append(("question", "unexpected numbers", sorted(extra)))

    return issues


def check_article_titles(setting: Setting, out: Output) -> list[Issue]:
    """An article's title names the main entity and states no fact, since it stays when a paragraph is removed."""
    issues: list[Issue] = []
    main = setting["requirements"][0]["key"]

    for d in setting.get("documents", []):
        title = out[d["id"]]["title"]

        if norm(main) not in norm(title):
            issues.append((d["id"], "missing entity", main))
        if extra := digits(title) - digits(main):
            issues.append((d["id"], "unexpected numbers", sorted(extra)))

        told = sorted(
            f["id"] for f in setting["facts"] if any(stated(v, norm(title)) for v in {f["value"], written(f)["value"]})
        )
        if told:
            issues.append((d["id"], "states unassigned value", told))

        if len(title) > 40:
            issues.append((d["id"], "length", [len(title)]))

    return issues
