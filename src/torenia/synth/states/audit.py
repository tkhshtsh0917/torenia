"""How far shortcuts (the count of pieces, words of the question) get on the states."""

from __future__ import annotations

from collections import Counter
from typing import Any

from torenia.synth.settings import Setting

from .shapes import Row


def lexical_guess(row: Row, setting: Setting) -> bool:
    """A shortcut baseline: stop when every requirement's entity and attribute appear in one snippet."""
    texts = [e["title"] + e["text"] for e in row["evidence"]]
    return all(any(r["key"] in t and r["attribute"] in t for t in texts) for r in setting["requirements"])


def audit(rows: list[Row], settings: list[Setting]) -> dict[str, Any]:
    """Label balance and how well label-free shortcuts predict stop (sufficient) vs. continue."""
    by_id = {s["id"]: s for s in settings}
    stop = [r["label"] == "sufficient" for r in rows]

    report: dict[str, Any] = dict(
        states=len(rows),
        groups=len({r["group"] for r in rows}),
        labels=dict(Counter(r["label"] for r in rows)),
        kinds=dict(Counter(r["kind"].split("_r")[0] for r in rows)),
    )

    # Guessing from the number of snippets alone.
    by_count = Counter((len(r["evidence"]), s) for r, s in zip(rows, stop, strict=True))
    best = sum(max(by_count[(n, True)], by_count[(n, False)]) for n in {n for n, _ in by_count})
    report["count_shortcut_accuracy"] = round(best / len(rows), 3)
    report["sufficient_share_by_count"] = {
        n: [
            round(by_count[(n, True)] / (by_count[(n, True)] + by_count[(n, False)]), 3),
            by_count[(n, True)] + by_count[(n, False)],
        ]
        for n in sorted({n for n, _ in by_count})
    }
    report["majority_accuracy"] = round(max(sum(stop), len(stop) - sum(stop)) / len(rows), 3)

    # Guessing from string matches of the entity and attribute names.
    lex = [lexical_guess(r, by_id[r["group"]]) for r in rows]
    report["lexical_shortcut_accuracy"] = round(sum(a == b for a, b in zip(lex, stop, strict=True)) / len(rows), 3)
    report["lexical_false_stops"] = sum(a and not b for a, b in zip(lex, stop, strict=True))

    return report
