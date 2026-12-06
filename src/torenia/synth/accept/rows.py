"""Accepted and boundary rows: a state with its facts, requirements and verdicts."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from typing import Any

from torenia.synth.settings import Setting

from .verdicts import BY_CONSTRUCTION, SCHEMA, Row, State, Verifier, decide, mates


def with_facts(state: State, setting: Setting) -> list[dict[str, Any]]:
    """The evidence of a state with the facts each piece carries.

    The fact table travels with each row: every row carries the facts behind its label.
    """
    facts = {f["id"]: f for f in setting["facts"]}
    carried = {s["id"]: s["facts"] for s in setting["snippets"]}

    evidence = []
    for e in state["evidence"]:
        if "parts" in e:
            # An article: facts stay with their paragraph, and are also listed for the whole article.
            parts = [dict(p, facts=[facts[f] for f in carried[p["id"]]]) for p in e["parts"]]
            evidence.append(dict(e, parts=parts, facts=[f for p in parts for f in p["facts"]]))
        else:
            evidence.append(dict(e, facts=[facts[f] for f in carried[e["id"]]]))

    return evidence


def kind_family(row: Row) -> str:
    """The contrast kind without the requirement it concerns."""
    family: str = row["kind"].split("_r")[0]
    return family


def judged(
    args: argparse.Namespace, states: list[State], verdicts: list[Verifier], settings: dict[str, Setting]
) -> list[Row]:
    """Every state as a row, with the verdicts and whether it is accepted."""
    states_sha = hashlib.sha256(args.states.read_bytes()).hexdigest()
    decisions = {state["id"]: decide(state, verdicts, args.rule) for state in states}
    # A pair is kept or set aside together, and so is a square.
    alone = {i for i in decisions if not all(decisions.get(m, (False,))[0] for m in mates(i))}

    rows = []
    for state in states:
        ok, reason, records = decisions[state["id"]]
        if ok and state["id"] in alone:
            ok, reason = False, "another state of the pair or square was set aside or is missing"
        # The state's own setting: for a twin, `group` names the setting it was twinned from, whose requirements
        # and fact roles are not the twin's.
        setting = settings[state["id"].rsplit(":", 1)[0]]

        row: Row = dict(state, schema=SCHEMA, split=args.split, target=1.0 if state["label"] == "sufficient" else 0.0)
        row["requirements"] = setting["requirements"]
        row["evidence"] = with_facts(state, setting)
        rule = dict(rule=args.rule) if args.rule != "agree" else {}
        row["provenance"] = dict(
            state["provenance"], states_sha256=states_sha, verifiers=records, accepted=ok, reason=reason, **rule
        )
        rows.append(row)

    return rows


def report(split: str, accepted: list[Row], boundary: list[Row]) -> dict[str, Any]:
    return dict(
        split=split,
        states=len(accepted) + len(boundary),
        accepted=len(accepted),
        boundary=len(boundary),
        accepted_labels=dict(Counter(r["label"] for r in accepted)),
        accepted_stop_share=round(sum(r["target"] for r in accepted) / max(1, len(accepted)), 3),
        accepted_kinds=dict(Counter(kind_family(r) for r in accepted)),
        kept_by_construction=sum(r["provenance"]["reason"].startswith(BY_CONSTRUCTION) for r in accepted),
        boundary_reasons=dict(Counter(r["provenance"]["reason"] for r in boundary).most_common()),
        boundary_kinds=dict(Counter(kind_family(r) for r in boundary)),
    )
