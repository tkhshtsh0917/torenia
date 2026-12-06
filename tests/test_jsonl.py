"""JSON Lines files keep U+2028, U+2029 and U+0085 inside strings (ensure_ascii=False) and are read back whole."""

from __future__ import annotations

import json
from pathlib import Path

from torenia.jsonl import read_rows


def test_line_separators_inside_strings_survive_a_round_trip(tmp_path: Path) -> None:
    rows = [dict(id=str(i), text=f"前半{sep}後半") for i, sep in enumerate((" ", " ", "\u0085", "\r"))]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    assert read_rows(path) == rows


def test_resume_drops_an_unfinished_last_line(tmp_path: Path) -> None:
    from torenia.jsonl import resume_rows

    path = tmp_path / "generations.jsonl"
    path.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c", "te', encoding="utf-8")
    assert [r["id"] for r in resume_rows(path)] == ["a", "b"]
    assert path.read_text(encoding="utf-8") == '{"id": "a"}\n{"id": "b"}\n'
    assert resume_rows(tmp_path / "missing.jsonl") == []
