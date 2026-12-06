"""The edits a pair can make: the piece that turns a sufficient state into an insufficient one."""

from __future__ import annotations

import random

from torenia.synth.settings import Setting

from .pieces import Pieces
from .shapes import LONE, PAIRS, WEIGHTS

Edit = tuple[str, list[str], list[str]]
"""(name, sufficient pieces, insufficient pieces); the two lists differ in their last piece only."""


def candidates(setting: Setting, p: Pieces, support: dict[str, str], own: random.Random) -> list[Edit]:
    """Every edit the setting allows, in the order the stream draws them."""
    role, reqs = p.role, p.reqs
    base = [support[r] for r in reqs]
    stated_near = [n for r in reqs for n in p.by("near_miss", r) if str(role[n][2]).startswith("comparison_")]
    misses = {r: [n for n in p.by("near_miss", r) if n not in stated_near] for r in reqs}
    conflict = p.by("conflict")
    edits: list[Edit] = []

    for r in reqs:
        rest = [support[q] for q in reqs if q != r]
        for kind in sorted({str(role[n][2]) for n in misses[r]}):
            miss = own.choice([n for n in misses[r] if role[n][2] == kind])
            edits.append((f"{r}_{kind}", rest + [support[r]], rest + [miss]))

    if setting["kind"] == "bridge":
        edits += bridge_edits(setting, p, support, own)

    if p.by("comparison") and stated_near:
        edits.append(("stated", p.by("comparison")[:1], [own.choice(stated_near)]))

    edits += corrected(p, support, misses, own)

    # Compare settings: beside both values, a second value for one entity. The one that keeps the answer
    # (`variant`) against the one that flips it (`conflict`).
    if p.by("variant") and conflict:
        edits.append(("variant", base + p.by("variant")[:1], base + conflict[:1]))

    return edits


def bridge_edits(setting: Setting, p: Pieces, support: dict[str, str], own: random.Random) -> list[Edit]:
    """A missing link (both ends shown, nothing links them), and the answer in the question's own words."""
    edits: list[Edit] = []
    about_a = [s for s in p.by("irrelevant") if p.role[s][3] == setting["requirements"][0]["key"]]
    if about_a:
        edits.append(("link_absent", [support["r2"], support["r1"]], [support["r2"], own.choice(about_a)]))
    if p.by("direct"):
        edits.append(("direct", p.by("direct")[:1], [support["r2"]]))

    return edits


def corrected(p: Pieces, support: dict[str, str], misses: dict[str, list[str]], own: random.Random) -> list[Edit]:
    """A settled conflict with every support, against the same with the support of another requirement missed."""
    conflict = p.by("conflict")
    fixed = [c for c in p.by("correction") if conflict and p.role[c][1] == p.role[conflict[0]][1]]
    others = [q for q in p.reqs if q != p.role[conflict[0]][1] and misses[q]] if fixed else []
    if not others:
        return []

    q = own.choice(others)
    kept = [conflict[0], fixed[0]] + [support[x] for x in p.reqs if x != q]
    return [("corrected", kept + [support[q]], kept + [own.choice(misses[q])])]


def drawn(setting: Setting, edits: list[Edit], own: random.Random) -> list[Edit]:
    """The edits a setting gets.

    Beside the square it forms with its twin, a setting gets pairs only for what no twin can ask: a value
    with no condition, a missing link, a settled conflict. A twin gets none. The edits are drawn without
    replacement; the ones behind the false stops on real search weigh more.
    """
    square = setting.get("square")
    if "twin_of" in setting:
        edits = []
    elif square:
        edits = [e for e in edits if any(k in e[0] for k in LONE)]

    chosen = []
    for _ in range(min(len(edits), 1 if square else PAIRS)):
        weights = [next((w for k, w in WEIGHTS if k in e[0]), 1.0) for e in edits]
        chosen.append(edits.pop(own.choices(range(len(edits)), weights)[0]))

    return chosen
