"""Reading JSON Lines files, and resuming one that a stopped run was appending to."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def lines(text: str) -> list[str]:
    """The non-empty lines of JSON Lines text, split at "\\n" only.

    str.splitlines also splits at U+2028, U+2029 and U+0085, which JSON written with ensure_ascii=False keeps
    inside strings: a generated text holding one of them would break its line in two.
    """
    return [line for line in text.split("\n") if line.strip()]


def read_rows(path: Path) -> list[dict[str, Any]]:
    """One object per line of a UTF-8 file."""
    return [json.loads(line) for line in lines(path.read_text(encoding="utf-8"))]


def resume_rows(path: Path) -> list[dict[str, Any]]:
    """The rows of a file a run appends to, after cutting off a last line the run did not finish.

    A run stopped while writing leaves a last line without its newline. That line is dropped from the file,
    with a message, so that the resumed run appends after the last whole row. A broken line elsewhere is an
    error.

    Raises:
        json.JSONDecodeError: if a line other than an unfinished last one is not JSON.
    """
    if not path.exists():
        return []

    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        whole = data.rfind(b"\n") + 1
        print(f"{path}: dropping an unfinished last line of {len(data) - whole} bytes")
        with path.open("r+b") as f:
            f.truncate(whole)

    return read_rows(path)
