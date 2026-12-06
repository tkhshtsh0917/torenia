"""The role of every snippet, and the label that the shown snippets give."""

from __future__ import annotations

import re
from typing import Any

from torenia.synth.settings import Setting

from .shapes import WHOLE, Role


def clean_snippets(record: dict[str, Any]) -> set[str]:
    """Snippet IDs whose text passed every check (notes do not count as failures)."""
    if "output" not in record:
        return set()

    bad = {where for where, kind, _ in record["issues"] if not kind.startswith("note")}
    if "question" in bad:
        return set()

    return {k for k in record["output"] if k != "question"} - bad


def roles(setting: Setting) -> dict[str, Role]:
    """Map each snippet to (role, requirement, near-miss type, entity key) of its first fact.

    A fact-free paragraph of an article has the role `filler`.
    """
    facts = {f["id"]: f for f in setting["facts"]}

    out: dict[str, Role] = {}
    for s in setting["snippets"]:
        if not s["facts"]:
            out[s["id"]] = ("filler", None, None, None)
            continue

        head = facts[s["facts"][0]]
        out[s["id"]] = (head["role"], head.get("requirement"), head.get("near_miss"), head["key"])

    return out


def supported(setting: Setting, shown: list[str], role: dict[str, Role]) -> dict[str, bool]:
    """Per requirement: is it answered by the shown snippets? A bridge's `r2` also needs its link.

    A snippet that answers the whole question (`WHOLE`: 「AはBを上回る」) answers it without stating either
    requirement's own value. A requirement backed only by such a snippet gets no entry: whether that requirement
    alone is answered is not what the state was built to show, so no per-requirement question is asked about it.
    """
    backed = {role[s][1] for s in shown if role[s][0] in ("support", "correction")}
    whole = any(role[s][0] in WHOLE for s in shown)
    corrected = {role[s][1] for s in shown if role[s][0] == "correction"}
    open_conflict = {role[s][1] for s in shown if role[s][0] == "conflict"} - corrected

    out: dict[str, bool] = {}
    for r in setting["requirements"]:
        if whole and r["id"] not in backed and r["id"] not in open_conflict:
            continue
        out[r["id"]] = r["id"] in backed and r["id"] not in open_conflict and out.get(r.get("via"), True)

    return out


def label_of(setting: Setting, shown: list[str], role: dict[str, Role]) -> str:
    """The label of a state, from the roles of the snippets it shows."""
    backed = {role[s][1] for s in shown if role[s][0] in ("support", "correction")}
    if any(role[s][0] in WHOLE for s in shown):
        backed |= {r["id"] for r in setting["requirements"]}
    if backed != {r["id"] for r in setting["requirements"]}:
        return "insufficient"

    corrected = {role[s][1] for s in shown if role[s][0] == "correction"}
    unsettled = any(role[s][0] == "conflict" and role[s][1] not in corrected for s in shown)

    return "ambiguous" if unsettled else "sufficient"


def same_year(setting: Setting) -> bool:
    """Do two conditions of a setting name the same year?

    「開業初年度の」 and 「2042年度の」 are different conditions unless the entity opened in fiscal 2042. A
    state that shows the opening date beside the 2042 figure then answers a question about the first year
    (found in a state both verifiers called sufficient). Such a setting is left out.
    """
    first = {f["key"] for f in setting["facts"] if "初年度" in f["qualifier"] or "創立時" in f["qualifier"]}
    years = {int(m.group(1)) for f in setting["facts"] if (m := re.match(r"(\d{4})年度の", f["qualifier"]))}

    for f in setting["facts"]:
        m = re.fullmatch(r"(\d{4})年(\d{1,2})月\d{1,2}日", f["value"])
        if m and f["key"] in first:
            fiscal = int(m.group(1)) - (int(m.group(2)) <= 3)  # the fiscal year runs from April to March
            if fiscal in years:
                return True

    return False


def expected_label(kind: str) -> str:
    """The label a paired state must have: its name says which side of the pair it is.

    The partner of a harmless second value is the same state with the value that flips the comparison, an
    open conflict, so it is ambiguous. Every other partner lacks a piece and is insufficient.
    """
    if kind.endswith("_yes"):
        return "sufficient"

    return "ambiguous" if kind.startswith("pair_variant_") else "insufficient"
