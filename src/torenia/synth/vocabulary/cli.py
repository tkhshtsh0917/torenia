"""Write the sheet, record an approval, or check that the tables are approved."""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

from .sheet import sheet
from .tables import APPROVAL, approved, digest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--sheet", type=Path, help="write the sheet to this path")
    action.add_argument(
        "--approve", action="store_true", help="record that the maintainer has read and approved the current tables"
    )
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.sheet:
        args.sheet.write_text(sheet(), encoding="utf-8")
        print(args.sheet, digest())

    elif args.approve:
        record = dict(sha256=digest(), date=datetime.date.today().isoformat())
        APPROVAL.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print("approved", digest())

    else:
        current = approved()
        print(json.dumps(current, ensure_ascii=False) if current else f"not approved: {digest()}")
        sys.exit(0 if current else 1)
