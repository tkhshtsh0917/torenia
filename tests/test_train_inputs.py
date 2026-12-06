"""train --predict refuses two files of the same name before reading anything: their predictions would share a file."""

from __future__ import annotations

from pathlib import Path

import pytest

from torenia.training.train.session import scoring_sets


def test_predict_files_must_have_different_names(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="different names"):
        scoring_sets([tmp_path / "dev.jsonl", tmp_path / "other" / "dev.jsonl"], None, {}, None)  # type: ignore[arg-type]
