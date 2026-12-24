"""Recover a missing library opening year from two local HTML snapshots.

Run uv run --locked python examples/recover_passages.py. No model or server is needed.
"""

from __future__ import annotations

import hashlib
import json

from torenia.evaluation import focused, html_recovery
from torenia.evaluation.retrieval import Page

SNAPSHOTS = {
    "青谷図書館の開館年": ("https://blue.example/history", "<p>青谷図書館は1987年に開館した。</p>"),
    "白浜図書館の開館年": (
        "https://white.example/history",
        "<form><main>\n<p>白浜図書館は1997年に開館した。</p>\n</main></form>",
    ),
}


def recover_passages() -> dict[str, object]:
    original: dict[str, list[Page]] = {}
    expanded: dict[str, list[Page]] = {}
    methods: dict[tuple[str, str], str] = {}
    for question, (url, html) in SNAPSHOTS.items():
        digest = hashlib.sha256(html.encode("utf-8")).hexdigest()
        original[question] = [Page(url, digest, focused.extract_content(html))]
        result = html_recovery.extract(html)
        methods[url, digest] = result.method
        expanded[question] = [Page(url, digest, result.blocks)]

    needs = list(SNAPSHOTS)
    previous = focused.retrieve(needs, original.__getitem__)
    candidates = focused.retrieve(needs, expanded.__getitem__)
    pool = html_recovery.supplement(previous, candidates)
    return {
        "before": len(previous),
        "after": len(pool),
        "passages": [
            dict(url=hit.url, method=methods[hit.url, hit.digest], line=hit.block.line, text=hit.block.text)
            for hit in pool
        ],
    }


if __name__ == "__main__":
    print(json.dumps(recover_passages(), ensure_ascii=False, indent=2))
