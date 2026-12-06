"""Write the command reference of the documentation, docs/reference/cli.md, from the commands' own help.

Each command's section is what `torenia <command> --help` prints, at a fixed width, so the page says what
the code does. `tests/test_cli_reference.py` fails when the page is out of date; then run:

    uv run --frozen --no-sync python scripts/cli_reference.py

argparse wraps help text differently from one Python version to another: write the page with the Python of
.python-version (3.12), which CI uses.
"""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path

from torenia.cli.main import COMMANDS
from torenia.cli.main import main as torenia

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "reference" / "cli.md"
WIDTH = "100"

HEAD = """# Commands

Every step is one command of `torenia`. This page is written from the commands' own `--help`
(`scripts/cli_reference.py`); `torenia <command> --help` prints the same.

No command overwrites a file: an output that exists is refused before any work is done. `synth evidence`
and `synth verify` continue a run directory whose manifest matches, and `synth vocabulary` writes the sheet and
the approval it is asked to write.
"""


def help_of(command: str) -> str:
    """What `torenia COMMAND --help` prints, at the fixed width."""
    out = io.StringIO()
    previous = os.environ.get("COLUMNS")
    os.environ["COLUMNS"] = WIDTH

    try:
        with contextlib.redirect_stdout(out), contextlib.suppress(SystemExit):
            torenia([*command.split(), "--help"])
    finally:
        if previous is None:
            del os.environ["COLUMNS"]
        else:
            os.environ["COLUMNS"] = previous

    return out.getvalue().rstrip() + "\n"


def page() -> str:
    """The whole page: a section per command, in the order of `torenia --help`."""
    sections = [
        f"## `torenia {name}`\n\n{command.help[:1].upper() + command.help[1:]}.\n\n```text\n{help_of(name)}```\n"
        for name, command in COMMANDS.items()
    ]
    return HEAD + "\n" + "\n".join(sections)


def main() -> None:
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(page(), encoding="utf-8")
    print(PAGE.relative_to(ROOT), len(COMMANDS), "commands")


if __name__ == "__main__":
    main()
