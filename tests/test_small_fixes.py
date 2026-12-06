"""Small behaviours found by review: pairs under a seed with a colon, unknown site readings, the command's argv."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from torenia.cli.main import main
from torenia.synth.accept.verdicts import mates
from torenia.synth.settings.entities import host_of


def test_mates_of_a_seed_with_a_colon() -> None:
    assert mates("set-v1:a-00001:pair_x_yes") == ["set-v1:a-00001:pair_x_no"]
    assert mates("s:b-00002:square_no") == ["s:b-00002:square_yes", "s:b-00002~t:square_yes", "s:b-00002~t:square_no"]


def test_a_site_name_without_a_reading_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="no reading"):
        host_of("港町タイムズ")


def test_a_command_leaves_sys_argv_as_it_was(capsys: pytest.CaptureFixture[str]) -> None:
    before = list(sys.argv)
    with pytest.raises(SystemExit):
        main(["score", "--help"])
    assert sys.argv == before
    capsys.readouterr()

    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.startswith("torenia ")


def test_predict_leaves_no_output_when_the_server_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from torenia.evaluation import predict

    records, out = tmp_path / "records.jsonl", tmp_path / "pred.jsonl"
    records.write_text('{"id": "a"}\n{"id": "b"}\n', encoding="utf-8")
    answers = iter([0.5])

    def ask(server: str, record: dict) -> float:
        return next(answers)  # the second call raises StopIteration, as a failing server would raise

    monkeypatch.setattr(predict, "ask", ask)
    with pytest.raises(StopIteration):
        main(["predict", "--records", str(records), "--server", "http://x/", "--output", str(out)])
    assert not out.exists()


def test_screen_measures_of_nothing_are_none() -> None:
    from torenia.evaluation.screen.measures import margins, order_stability

    assert margins([], {}) == dict(groups=0, negative=0, p05=None, median=None)
    assert order_stability([], {}, {})["mean_abs_dz"] is None


def test_every_verifier_instruction_name_has_a_text() -> None:
    from torenia.synth.verify import INSTRUCTIONS
    from torenia.synth.verify.cli import INSTRUCTION_NAMES

    assert set(INSTRUCTION_NAMES.values()) == set(INSTRUCTIONS) and INSTRUCTION_NAMES["base"] == "v1"
