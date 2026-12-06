"""Fit the temperature on human-labelled states and choose the threshold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torenia.outputs import refuse_existing, write_new

from .fit import read_states
from .report import calibrated
from .tables import STOP_SHARE


def main() -> None:
    parser = argparse.ArgumentParser(
        description=sys.modules[__package__].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True, help="probabilities at temperature 1")
    parser.add_argument("--max-false-stops", type=int, default=0)
    parser.add_argument(
        "--false-stop-limit", type=float, default=0.05, help="the bound the acceptance test has to show"
    )
    parser.add_argument(
        "--stop-share", type=float, default=STOP_SHARE, help="the share of the sufficient states that stop"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    refuse_existing(args.output)

    states = read_states(args.records, args.predictions)
    report = calibrated(states, args.max_false_stops, args.false_stop_limit, args.stop_share)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        write_new(args.output, text + "\n")
    print(text)
