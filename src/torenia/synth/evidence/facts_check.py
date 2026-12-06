"""Checks that a piece states each of its own facts as assigned."""

from __future__ import annotations

import re

from torenia.synth.settings import Fact, Setting

from .instruction import SIBLING_STEMS
from .prompt import qualifier_forms, written
from .shapes import Issue
from .shown import Shown
from .text import core, norm


def own_facts(setting: Setting, p: Shown) -> list[Issue]:
    issues: list[Issue] = []
    for f in p.own:
        issues += entity_named(setting, p, f) + parts_stated(p, f) + relation_and_comparison(p, f)
    return issues


def entity_named(setting: Setting, p: Shown, f: Fact) -> list[Issue]:
    """The fact's entity is named, and not the entity asked about in its place.

    A fact about the main building is a near miss where the question asks about its annex. If the text named
    the annex, it would read as the answer.
    """
    issues: list[Issue] = []
    for r in setting["requirements"]:
        if f["key"] != r["key"] and f["key"] in r["key"] and norm(r["key"]) in p.named_text:
            issues.append((p.sid, "names the asked entity", r["key"]))

    if norm(f["key"]) not in (p.title if p.title_only else p.named_text):
        issues.append((p.sid, "missing entity", f["key"]))
    if p.title_only and norm(f["key"]) in p.text:
        issues.append((p.sid, "names entity in a title-only text", f["key"]))

    return issues


def parts_stated(p: Shown, f: Fact) -> list[Issue]:
    """The value, the condition and a superseded value are written; a paraphrased attribute is a note only,
    since the verifier judges it."""
    w = written(f)
    issues: list[Issue] = []
    required = ((w["value"], "value"), (core(w["qualifier"]), "qualifier"), (w.get("supersedes"), "superseded value"))
    for part, name in required:
        if part and norm(part) not in p.body:
            issues.append((p.sid, f"missing {name}", part))

    if norm(w["attribute"]) not in p.body:
        issues.append((p.sid, "note: attribute paraphrased", w["attribute"]))

    return issues


def relation_and_comparison(p: Shown, f: Fact) -> list[Issue]:
    """A link is not written with another relation's word, a dropped condition stays dropped, and a stated
    comparison names both entities with the exceeded one as the object of 上回る.

    A link written as 「運営は…が担い」 reads as that relation, which near-miss states use (one sufficient
    row of an early spot check). Only the stem is required (主催は…, 設計を手がけた are fine); a sibling
    stem alone is not.
    """
    w = written(f)
    issues: list[Issue] = []
    own_stem = w["attribute"][:2]
    if f.get("link") and norm(own_stem) not in p.body:
        siblings = SIBLING_STEMS.get(f["attribute"], set())
        if said := sorted(x for x in siblings if x != own_stem and norm(x) in p.body):
            issues.append((p.sid, "relation written as another relation", said))

    if f.get("near_miss") == "qualifier_dropped":
        if dropped := sorted(q for q in qualifier_forms(f) if norm(q) in p.body):
            issues.append((p.sid, "states a dropped qualifier", dropped))

    if "compares" in f:
        behind = norm(f["compares"]["key"])
        if behind not in p.body:
            issues.append((p.sid, "missing entity", f["compares"]["key"]))
        elif not re.search(re.escape(behind) + r"[」』)]?を" + re.escape(norm(w["value"])), p.body):
            issues.append((p.sid, "comparison not stated as assigned", f["compares"]["key"]))

    return issues
