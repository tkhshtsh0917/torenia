"""Fit the temperature on human-labelled states and choose the threshold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torenia.outputs import refuse_existing, write_new

from .fit import at_bound, fit_asymmetric, nll, pairs_of, read_states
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
    parser.add_argument(
        "--soften-negative", action="store_true", help="also fit a second temperature below 0.5 for diagnosis"
    )
    args = parser.parse_args()
    refuse_existing(args.output)

    states = read_states(args.records, args.predictions)
    report = calibrated(states, args.max_false_stops, args.false_stop_limit, args.stop_share)
    if args.soften_negative:
        pairs = pairs_of(states)
        scale = fit_asymmetric(pairs)
        report["asymmetric"] = dict(
            below_half=scale.below_half,
            at_or_above_half=scale.at_or_above_half,
            below_half_at_bound=at_bound(scale.below_half),
            below_half_states=sum(z < 0 for z, _ in pairs),
            below_half_sufficient=sum(z < 0 and y for z, y in pairs),
            nll_on_fit=nll([(scale.transform(z), y) for z, y in pairs], 1.0),
        )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        write_new(args.output, text + "\n")
    print(text)
