"""Records that test robustness: the same states with something changed that should not matter.

    uv run torenia stress order --records dev.records.jsonl --output dev.order.jsonl

`order` writes every record that has at least two pieces of evidence again with the evidence in another
order (the numbers are rewritten to the new positions). The label stays: a state is built from a set of
snippets and shown in a random order. The new record's ID is the old one plus `:order1`, `:order2`, and
`metadata.stress_of` names the record it came from.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

from torenia.jsonl import lines as jsonl_lines
from torenia.outputs import refuse_existing, write_new

Record = dict[str, Any]


def reordered(record: Record, copies: int, seed: str) -> list[Record]:
    """Up to `copies` versions of the record with its evidence in other orders, none equal to another."""
    evidence = record["input"]["state"]["evidence"]
    if len(evidence) < 2:
        return []

    rng = random.Random(f"{seed}|{record['id']}")
    seen = {tuple(range(len(evidence)))}
    out: list[Record] = []

    for _ in range(copies * 20):
        if len(out) == copies:
            break
        order = list(range(len(evidence)))
        rng.shuffle(order)
        if tuple(order) in seen:
            continue
        seen.add(tuple(order))

        changed = copy.deepcopy(record)
        changed["id"] = f"{record['id']}:order{len(out) + 1}"
        changed["input"]["state"]["evidence"] = [dict(evidence[i], number=n) for n, i in enumerate(order, 1)]
        changed["metadata"] = dict(record.get("metadata", {}), stress="order", stress_of=record["id"])
        out.append(changed)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("order")
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--copies", type=int, default=1, help="other orders per record")
    p.add_argument("--seed", default="order")
    args = parser.parse_args()
    refuse_existing(args.output)

    rows = [json.loads(line) for line in jsonl_lines(args.records.read_text(encoding="utf-8"))]
    out = [changed for row in rows for changed in reordered(row, args.copies, args.seed)]

    write_new(args.output, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(json.dumps(dict(records=len(rows), written=len(out))))


if __name__ == "__main__":
    main()
