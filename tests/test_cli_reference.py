"""The command reference of the documentation is what the commands' own help prints."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


# argparse wraps the help differently from one Python to the next; the page is written with .python-version's.
@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="the page is written with Python 3.12")
def test_the_command_reference_is_up_to_date() -> None:
    spec = importlib.util.spec_from_file_location("cli_reference", ROOT / "scripts" / "cli_reference.py")
    assert spec is not None and spec.loader is not None
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)

    written = reference.PAGE.read_text(encoding="utf-8")
    assert written == reference.page(), "run: uv run --frozen --no-sync python scripts/cli_reference.py"
