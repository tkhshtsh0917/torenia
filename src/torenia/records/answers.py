"""Which requirements of a row's question its evidence answers, from the construction."""

from __future__ import annotations

from .shapes import Row


def answered(row: Row) -> dict[str, bool]:
    """Per requirement: do the shown facts answer it? Same rule as torenia.synth.states.supported, read from the row."""
    if "supported" in row:
        supported: dict[str, bool] = row["supported"]
        return supported

    facts = [f for e in row["evidence"] for f in e["facts"]]
    backed = {f["requirement"] for f in facts if f["role"] in ("support", "correction")}
    corrected = {f["requirement"] for f in facts if f["role"] == "correction"}
    open_conflict = {f["requirement"] for f in facts if f["role"] == "conflict"} - corrected

    out: dict[str, bool] = {}
    for r in row["requirements"]:
        # A requirement reached through another one (`via`) is answered only if that one is.
        out[r["id"]] = r["id"] in backed and r["id"] not in open_conflict and out.get(r.get("via"), True)

    return out
