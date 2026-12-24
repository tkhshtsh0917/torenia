"""Choose two passages for two explicit requirements, using the existing relevance service."""

from __future__ import annotations

import argparse
import json
from typing import Any

from rank_passages import predictor

from torenia.selection import select

EXAMPLE = {
    "requirements": ["青谷図書館の開館年", "白浜図書館の開館年"],
    "passages": [
        {"id": "hours", "source": "example.org", "title": "利用案内", "text": "青谷図書館の開館時間は午前10時です。"},
        {"id": "white", "source": "example.org", "title": "沿革", "text": "白浜図書館は1997年に開館した。"},
        {"id": "blue", "source": "example.org", "title": "沿革", "text": "青谷図書館は1987年に開館した。"},
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    args, predict = predictor(parser)
    data: dict[str, Any] = json.loads(args.input.read_text(encoding="utf-8")) if args.input else EXAMPLE
    if not isinstance(data, dict) or not {"requirements", "passages"} <= data.keys():
        parser.error("input needs requirements and passages")
    print(json.dumps(select(data["requirements"], data["passages"], predict), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
