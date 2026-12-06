"""Outputs are never overwritten: a command refuses an output that exists, before it does any work.

Two commands continue a directory on purpose: `torenia synth evidence` and `torenia synth verify` resume a
run whose manifest matches. `torenia synth vocabulary` rewrites the sheet and the approval it maintains.
"""

from __future__ import annotations

from pathlib import Path


def refuse_existing(*paths: Path | None) -> None:
    """Stop if an output is already there. Call it before the work, with every file the command writes.

    Raises:
        FileExistsError: naming the first path that exists.
    """
    for path in paths:
        if path is not None and path.exists():
            raise FileExistsError(f"{path} exists; choose a new output or move the old one away")


def write_new(path: Path, text: str) -> None:
    """Write a new UTF-8 text file. An existing file is never replaced.

    Raises:
        FileExistsError: if the path exists.
    """
    with path.open("x", encoding="utf-8") as f:
        f.write(text)
