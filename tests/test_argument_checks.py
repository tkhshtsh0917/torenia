"""Commands refuse options that cannot work before they write anything (records, synth settings, train, average)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from torenia.cli.main import main

VARIANT = dict(id="v", question="sufficient", criteria={"false": "no", "true": "yes"}, instructions="答えられるか")


def refused(arguments: list[str], output: Path) -> None:
    with pytest.raises(SystemExit) as stop:
        main(arguments)
    assert stop.value.code == 2 and not output.exists()


def test_records_refuses_no_rows_and_missing_variants(tmp_path: Path) -> None:
    rows, instructions, out = tmp_path / "rows.jsonl", tmp_path / "instructions.jsonl", tmp_path / "out.jsonl"
    rows.write_text(json.dumps({"kind": "single"}) + "\n", encoding="utf-8")
    instructions.write_text(json.dumps(VARIANT) + "\n", encoding="utf-8")

    refused(["records", "--rows", str(rows), "--exclude-kinds", ".", "--output", str(out)], out)
    common = ["records", "--rows", str(rows), "--instructions", str(instructions), "--output", str(out)]
    refused([*common, "--polarity", "reversed"], out)
    refused([*common, "--requirements", "one"], out)


def test_settings_refuses_one_domain_and_shares_out_of_range(tmp_path: Path) -> None:
    out = tmp_path / "settings.jsonl"
    common = ["synth", "settings", "--seed", "s", "--count", "3", "--output", str(out)]
    refused([*common, "--domains", "施設"], out)
    refused([*common, "--bridge", "2"], out)
    refused(["synth", "settings", "--seed", "s", "--count", "-3", "--output", str(out)], out)


def test_train_refuses_steps_windows_and_fraction(tmp_path: Path) -> None:
    out = tmp_path / "run"
    common = ["train", "--train", "t.jsonl", "--validation", "v.jsonl", "--output", str(out)]
    refused([*common, "--max-steps", "0"], out)
    refused([*common, "--average-from", "0.501", "0.504"], out)
    refused([*common, "--fraction", "0"], out)


def test_average_refuses_an_existing_output_before_reading(tmp_path: Path) -> None:
    pytest.importorskip("safetensors")
    out = tmp_path / "merged"
    out.mkdir()
    with pytest.raises(FileExistsError):
        main(["average", "--exports", str(tmp_path / "missing-a"), str(tmp_path / "missing-b"), "--output", str(out)])
