"""Rank passages and prioritize claims with one torenia 4B instance.

    uv run --locked python examples/review_evidence.py --server http://127.0.0.1:8100

See docs/guides/review.md for the input and how to interpret the two orders.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from rank_passages import EXAMPLE, predictor

from torenia.relevance import rank
from torenia.review import prioritize

DEMO = {
    **EXAMPLE,
    "claims": [
        {
            "id": "documented",
            "question": "青谷図書館の開館年は？",
            "claim": "青谷図書館は1987年に開館した。",
            "source": "example.org",
            "excerpts": ["青谷図書館は1987年に開館した。"],
        },
        {
            "id": "check-year",
            "question": "白浜図書館の開館年は？",
            "claim": "白浜図書館は1992年に開館した。",
            "source": "example.org",
            "excerpts": ["白浜図書館は毎週月曜日が休館日である。", "白浜図書館は1995年に開館した。"],
        },
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    args, predict = predictor(parser)
    data: dict[str, Any] = json.loads(args.input.read_text(encoding="utf-8")) if args.input else DEMO
    if not isinstance(data, dict) or set(data) not in ({"claims"}, {"claims", "question", "passages"}):
        parser.error("provide claims, optionally with both question and passages")
    output = {}
    if "passages" in data:
        output["passages"] = rank(data["question"], data["passages"], predict)
    output["review_first"] = prioritize(data["claims"], predict)
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
