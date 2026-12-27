"""The ``torenia`` command: one command per module, imported only when it is used.

A command is one or two words (``torenia score``, ``torenia synth settings``). The rest of the line goes to
the module's own parser, so ``torenia synth settings --help`` lists that command's options. Most commands
need only the standard library; ``check shortcuts`` needs the ``checks`` dependency group, ``train``,
``predict --export`` and the GGUF export need the ``model`` or ``train`` group, and ``synth evidence`` and
``synth verify`` need vLLM on a GPU machine.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from typing import NamedTuple


class Command(NamedTuple):
    module: str
    help: str


COMMANDS = {
    "synth settings": Command("torenia.synth.settings", "draw fictional settings"),
    "synth twins": Command("torenia.synth.twins", "give settings a twin: the same snippets under another question"),
    "synth evidence": Command("torenia.synth.evidence", "have a generator model write the question and snippets"),
    "synth states": Command("torenia.synth.states", "build the states and their labels from the written settings"),
    "synth verify": Command("torenia.synth.verify", "have a verifier model judge the states blind"),
    "synth accept": Command("torenia.synth.accept", "keep the states the verifiers do not overturn"),
    "synth shape": Command("torenia.synth.shape", "give the evidence the shapes real search results have"),
    "synth instructions": Command("torenia.synth.instructions", "have a generator model word the questions"),
    "synth vocabulary": Command("torenia.synth.vocabulary", "write, approve or check the vocabulary tables"),
    "check overlap": Command("torenia.synth.overlap", "check that splits share no contrast group or evidence text"),
    "check shortcuts": Command("torenia.synth.shortcuts", "check that nothing but the evidence tells the label"),
    "records": Command("torenia.records", "turn accepted rows into training and evaluation records"),
    "train": Command("torenia.training.train", "train the decision model"),
    "average": Command("torenia.training.merge", "average the weights of several exports"),
    "serve": Command("torenia.serve", "verify a released GGUF for its task and start llama-server"),
    "predict": Command("torenia.evaluation.predict", "score records with an export or a llama-server"),
    "research": Command("torenia.evaluation.research", "run or replay a web search loop with a decision model"),
    "research report": Command(
        "torenia.evaluation.research.report", "report search outcomes by domain and question type"
    ),
    "audit rankings": Command(
        "torenia.evaluation.review_budget", "compare review policies on saved rankings and judgments"
    ),
    "score": Command("torenia.evaluation.score", "metrics of the stop decision"),
    "calibrate": Command("torenia.evaluation.calibrate", "fit the temperature and choose the threshold"),
    "compare": Command("torenia.evaluation.compare", "compare two models on the same states (AUC, bootstrap)"),
    "screen": Command("torenia.evaluation.screen", "compare training runs on a fixed yardstick"),
    "stress": Command("torenia.evaluation.stress", "make stress records (evidence in another order)"),
    "export gguf": Command("torenia.export.gguf", "convert an export to GGUF with the decision metadata"),
    "check gguf": Command("torenia.export.parity", "check a served GGUF against the Transformers export"),
}


def installed_version() -> str:
    """The version of the installed package, or "unknown" when it runs from a tree that was never installed."""
    try:
        return version("torenia")
    except PackageNotFoundError:
        return "unknown"


def overview_parser() -> argparse.ArgumentParser:
    """The parser behind ``torenia --help``: the command list, without the commands' own options."""
    parser = argparse.ArgumentParser(
        prog="torenia",
        description="Japanese retrieval decisions, offline evaluation, training and export.",
        epilog="Run 'torenia <command> --help' for the options of a command.",
    )
    parser.add_argument("--version", action="version", version=f"torenia {installed_version()}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    for name, command in COMMANDS.items():
        commands.add_parser(name, help=command.help, add_help=False)

    return parser


def matched(arguments: list[str]) -> tuple[str, int] | None:
    """The command the arguments start with, two words before one, and how many arguments name it."""
    for words in (2, 1):
        name = " ".join(arguments[:words])
        if len(arguments) >= words and name in COMMANDS:
            return name, words

    return None


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of the ``torenia`` command."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    found = matched(arguments)
    if found is None:
        overview_parser().parse_args(arguments[:1])  # prints help or an error and exits
        return

    name, words = found
    module = importlib.import_module(COMMANDS[name].module)
    # Each command's main() reads sys.argv; give it the command's own arguments and restore the caller's after.
    saved = sys.argv
    sys.argv = [f"torenia {name}", *arguments[words:]]
    try:
        module.main()
    finally:
        sys.argv = saved
