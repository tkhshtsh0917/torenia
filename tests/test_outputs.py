"""No command overwrites: an output that exists is refused before any input is read."""

from __future__ import annotations

from pathlib import Path

import pytest

from torenia import outputs
from torenia.cli import main

MISSING = "no-such-input"
"""Every input of the commands below. A command that read it first would fail with another error."""

COMMANDS = {
    "score": "score --records {m} --predictions {m} --output {o}",
    "screen": "screen --records {m} --runs {m} --output {o}",
    "stress": "stress order --records {m} --output {o}",
    "predict": "predict --records {m} --server http://127.0.0.1:9 --output {o}",
    "calibrate": "calibrate --records {m} --predictions {m} --output {o}",
    "records": "records --rows {m} --output {o}",
    "settings": "synth settings --seed s --count 1 --output {o}",
    "twins": "synth twins --input {m} --output {o}",
    "shape": "synth shape --input {m} --seed s --output {o}",
    "states": "synth states --settings {m} --generations {m} --output {o}",
    "accept": "synth accept --states {m} --verifier {m} --settings {m} --split dev --output {o}",
    "parity": "check gguf --export {m} --server s --rows {m} --renderer {m} --template {m} --output {o}",
}
COMPANIONS = {"records": ".manifest.json", "states": ".verifier.jsonl", "accept": ".boundary.jsonl"}


def run(name: str, output: Path) -> None:
    main(COMMANDS[name].format(m=MISSING, o=output).split())


def test_refuse_existing_names_the_first_output_that_exists(tmp_path: Path) -> None:
    there = tmp_path / "there.json"
    there.write_text("kept")

    outputs.refuse_existing(None, tmp_path / "new.json")

    with pytest.raises(FileExistsError, match=r"there\.json"):
        outputs.refuse_existing(tmp_path / "new.json", None, there)


def test_write_new_never_replaces_a_file(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    outputs.write_new(path, "第一\n")

    with pytest.raises(FileExistsError):
        outputs.write_new(path, "second\n")

    assert path.read_text(encoding="utf-8") == "第一\n"


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_a_command_refuses_an_existing_output_before_reading_its_inputs(name: str, tmp_path: Path) -> None:
    output = tmp_path / "out.jsonl"
    output.write_text("kept")

    with pytest.raises(FileExistsError):
        run(name, output)

    assert output.read_text() == "kept"


@pytest.mark.parametrize("name", sorted(COMPANIONS))
def test_a_command_refuses_when_only_its_second_file_exists(name: str, tmp_path: Path) -> None:
    output = tmp_path / "out.jsonl"
    output.with_suffix(COMPANIONS[name]).write_text("kept")

    with pytest.raises(FileExistsError):
        run(name, output)

    assert not output.exists()
