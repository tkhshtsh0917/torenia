"""Checks of a piece as a whole: nothing beyond its own facts, and the form it was assigned."""

from __future__ import annotations

from torenia.synth.settings import Setting

from .instruction import CORRECTION, RELIABILITY
from .prompt import written
from .shapes import Issue, Output
from .shown import Shown
from .text import digits, norm, stated


def form(p: Shown) -> list[Issue]:
    """An assigned correction is worded as one, and a title-only snippet carries its reference."""
    issues: list[Issue] = []
    if p.piece.get("correction") and not CORRECTION.search(p.body):
        issues.append((p.sid, "missing correction wording", ""))
    if p.title_only and p.piece["reference"] not in p.text:
        issues.append((p.sid, "missing reference", p.piece["reference"]))
    return issues


def nothing_else(setting: Setting, p: Shown) -> list[Issue]:
    """No number and no value that the piece was not given."""
    issues: list[Issue] = []
    site = p.doc["site"] if p.doc else p.piece["site"]
    allowed: set[str] = set().union(*(digits(f["key"] + "".join(written(f).values())) for f in p.own))
    allowed |= set() if p.doc else digits(site)
    if extra := digits(p.body) - allowed:
        issues.append((p.sid, "unexpected numbers", sorted(extra)))

    mine = {v for g in p.own for v in (g["value"], g.get("supersedes")) if v} | {g["entity"] for g in p.own}
    for f in setting["facts"]:
        if f["id"] in p.piece["facts"] or f["value"] in mine:
            continue
        if any(f["value"] in g["entity"] for g in p.own):
            continue  # a link's value is B's name, and a related entity (「B物産グループ」) holds that name
        if any(stated(v, p.body) for v in {f["value"], written(f)["value"]}):
            issues.append((p.sid, "states unassigned value", f["id"]))

    return issues


def chain(setting: Setting, p: Shown) -> list[Issue]:
    """A bridge setting's link is not given away.

    A snippet about one end of the chain must not name the other end, or it would carry the link on its own.
    「○○物産グループ」 holds the name of ○○物産: a related entity is named through the entity it belongs with.
    """
    issues: list[Issue] = []
    main = setting["requirements"][0]["key"]
    ends = {r["key"] for r in setting["requirements"]} if setting["kind"] == "bridge" else set()

    named = {g["key"] for g in p.own} | {g.get("link") for g in p.own}
    if any(g.get("descriptor") for g in p.own):
        named.add(main)  # 「日本で最も高い山」 holds A's name; it must not hold B's

    ends = {k for k in ends if not any(k in g["key"] for g in p.own)}
    if other := sorted(k for k in ends - named if norm(k) in p.named_text):
        issues.append((p.sid, "names another entity of the chain", other))

    return issues


def manner(out: Output, p: Shown) -> list[Issue]:
    """No remark on a value's reliability, and the length a piece should have.

    Remarks on a value's reliability resolve a conflict the setting means to leave open; only an assigned
    correction notice may settle one.
    """
    issues: list[Issue] = []
    if not p.piece.get("correction") and (remark := RELIABILITY.search(p.body)):
        issues.append((p.sid, "judges reliability", remark.group()))

    length = len(out[p.sid]["text"])
    if p.doc:
        if not 60 <= length <= 320:
            issues.append((p.sid, "length", [length]))
    elif not 60 <= length <= 250 or len(out[p.sid]["title"]) > 40:
        issues.append((p.sid, "length", [length, len(out[p.sid]["title"])]))

    return issues
