"""The verifiers' verdicts on a state, and whether the state is kept."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from torenia.jsonl import read_rows

State = dict[str, Any]
"""One state from torenia.synth.states (`torenia-state-v1`)."""


Row = dict[str, Any]
"""An accepted or boundary row (`torenia-row-v1`): the state with its facts, requirements and verdicts."""


Verifier = tuple[dict[str, str], dict[str, dict[str, Any]]]
"""A verifier's model, revision and runner hash, and its predictions by state ID."""


SCHEMA = "torenia-row-v1"


BY_CONSTRUCTION = "kept by construction though every verifier says the search must go on"


def load_verifier(directory: Path, flat_sha: str, ids: set[str]) -> Verifier:
    """Read a verifier run, which must hold an answer (valid or not) for every state it was given.

    Raises:
        ValueError: if the run verified another states file, or has no answer for some of its states (a run
            that was cut short or limited: under `--rule constructed` they would be accepted unchecked).
    """
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["data"] != flat_sha:
        raise ValueError(f"{directory} verified a different states file")

    meta = dict(model=manifest["model"], revision=manifest["revision"], runner=manifest["runner"])
    predictions = {r["id"]: r for r in read_rows(directory / "predictions.jsonl")}
    missing = ids - predictions.keys()
    if missing:
        raise ValueError(f"{directory} has no answer for {len(missing)} of {len(ids)} states (e.g. {min(missing)})")

    return meta, predictions


def verifier_records(state: State, verdicts: list[Verifier]) -> tuple[list[dict[str, Any]], list[str]]:
    """What each verifier said about a state, and why each one that disagrees with the construction does."""
    stop = state["label"] == "sufficient"
    records, reasons = [], []
    for meta, predictions in verdicts:
        p = predictions.get(state["id"])
        label = p["prediction"].get("label") if p and "prediction" in p else None
        error = (p or {}).get("error", "missing")
        records.append(
            dict(model=meta["model"], revision=meta["revision"], label=label, valid=label is not None, error=error)
        )

        if label is None:
            reasons.append(f"{meta['model']}: invalid")
        elif (label == "sufficient") != stop:
            reasons.append(f"{meta['model']}: {'stops' if label == 'sufficient' else 'continues'}")

    return records, reasons


def decide(state: State, verdicts: list[Verifier], rule: str = "agree") -> tuple[bool, str, list[dict[str, Any]]]:
    """Return (accepted, reason, per-verifier records).

    `agree`: every verifier must confirm the constructed label. `constructed`: the constructed label
    stands unless the state is built as sufficient and every verifier says the search must go on; an invalid
    answer (a cut-off output, say) does not count as saying so.

    The pair of a harmless second value keeps its constructed label whatever the verifiers say: they are
    told to call two values for one thing ambiguous, which is the reading this pair is built to correct.
    Their answers are still recorded, and the reason says when every verifier doubted the state.
    """
    # Nothing shown cannot answer anything, so a state without evidence needs no verifier.
    if not state["evidence"]:
        return True, "zero evidence", []

    records, reasons = verifier_records(state, verdicts)
    reason = "; ".join(reasons) or "all verifiers agree"
    if rule != "constructed":
        return not reasons, reason, records

    stop = state["label"] == "sufficient"
    against = [r for r in records if r["label"] is not None and (r["label"] == "sufficient") != stop]
    doubted = stop and records and len(against) == len(records)
    if doubted and state.get("kind", "").startswith("pair_variant_"):
        return True, f"{BY_CONSTRUCTION}; " + "; ".join(reasons), records

    return not doubted, reason, records


def mates(state_id: str) -> list[str]:
    """The other states that stand or fall with this one (torenia.synth.states `--policy pairs`).

    The partner of a pair, or the three other states of the square that a setting forms with its twin.
    """
    setting, _, kind = state_id.rpartition(":")
    for mine, other in (("_yes", "_no"), ("_no", "_yes")):
        if kind.startswith("pair_") and kind.endswith(mine):
            return [state_id.removesuffix(mine) + other]

    if kind.startswith("square_"):
        base = setting.removesuffix("~t")
        four = [f"{s}:square_{label}" for s in (base, base + "~t") for label in ("yes", "no")]
        return [i for i in four if i != state_id]

    return []
