"""Merging exports: the mean of the floating tensors, the other files checked and copied."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from torenia.training import merge as merge_weights  # noqa: E402


def write_export(path: Path, weight: float, config: str = "{}") -> None:
    path.mkdir()
    (path / "config.json").write_text(config)
    tensors = dict(
        w=torch.full((2, 3), weight, dtype=torch.bfloat16),
        ids=torch.tensor([1, 2, 3], dtype=torch.int64),
    )
    safetensors_torch.save_file(tensors, str(path / "model.safetensors"), metadata=dict(format="pt"))


def test_merge_is_the_mean_and_keeps_shape_and_type(tmp_path: Path) -> None:
    for name, weight in (("a", 1.0), ("b", 2.0), ("c", 6.0)):
        write_export(tmp_path / name, weight)

    record = merge_weights.merge([tmp_path / n for n in "abc"], tmp_path / "out")
    merged = safetensors_torch.load_file(str(tmp_path / "out" / "model.safetensors"))

    assert merged["w"].dtype == torch.bfloat16 and merged["w"].shape == (2, 3)
    assert torch.equal(merged["w"], torch.full((2, 3), 3.0, dtype=torch.bfloat16))
    assert torch.equal(merged["ids"], torch.tensor([1, 2, 3]))
    assert (tmp_path / "out" / "config.json").read_text() == "{}"
    assert record["tensors"] == 2 and len(record["export_sha256"]) == 3


def test_exports_that_differ_elsewhere_are_refused(tmp_path: Path) -> None:
    write_export(tmp_path / "a", 1.0)
    write_export(tmp_path / "b", 2.0, config='{"x": 1}')

    with pytest.raises(ValueError):
        merge_weights.merge([tmp_path / "a", tmp_path / "b"], tmp_path / "out")
    assert not (tmp_path / "out").exists()
