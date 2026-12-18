"""Check the release formats and the conversion contract without loading a real model."""

from __future__ import annotations

import subprocess
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from torenia.export.gguf import QUANTIZATIONS, build_parser, quantize


def test_formats() -> None:
    args = ["--export", "source", "--llama-cpp", "upstream", "--output-dir", "output"]
    parser = build_parser()
    assert parser.parse_args(args).quantizations == ["Q8_0", "Q6_K"]
    names = [
        "BF16",
        "Q8_0",
        "Q6_K",
        "Q5_K_M",
        "Q5_K_S",
        "Q4_K_M",
        "Q4_K_S",
        "Q3_K_L",
        "Q3_K_M",
        "Q3_K_S",
        "Q2_K",
        "Q5_0",
        "Q4_0",
        "IQ4_XS",
        "IQ4_NL",
    ]
    assert set(QUANTIZATIONS) == set(names[1:])
    assert parser.parse_args([*args, "--quantizations", *names[1:]]).quantizations == names[1:]
    assert parser.parse_args([*args, "--quantizations"]).quantizations == []
    with pytest.raises(SystemExit):
        parser.parse_args([*args, "--quantizations", "BF16"])


@pytest.mark.parametrize("error", ["", "source", "file type", "names", "shapes", "duplicate", "decision", "tokenizer"])
def test_quantize_from_bf16(error: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bf16 = tmp_path / "test-BF16.gguf"
    bf16.write_bytes(b"source")
    kinds = ["Q4_K_M", "Q5_K_M"]
    types = dict(MOSTLY_BF16=32, MOSTLY_Q4_K_M=15, MOSTLY_Q5_K_M=17)

    def field(value: Any) -> Any:
        return SimpleNamespace(contents=lambda: value)

    def read(path: Path) -> Any:
        src = path == bf16
        value = types["MOSTLY_" + path.stem.split("-")[-1]]
        if (src and error == "source") or (not src and error == "file type"):
            value = 7
        fields = {
            "general.file_type": field(value),
            "qwen35.decision.type": field("pplx-decider"),
            "tokenizer.chat_template.systemone": field("template"),
        }
        tensors = [
            SimpleNamespace(name="output.weight", shape=[12, 32]),
            SimpleNamespace(name="embed.weight", shape=[12, 32]),
        ]
        if not src:
            tensors[0].shape = [12, 32, 1, 1]
            if error == "names":
                tensors[0].name = "other"
            if error == "shapes":
                tensors[1].shape = [32, 12]
            if error == "duplicate":
                tensors[1].name = tensors[0].name
            if error == "decision":
                fields.pop("qwen35.decision.type")
            if error == "tokenizer":
                fields["tokenizer.chat_template.systemone"] = field("modified")
        return SimpleNamespace(tensors=tensors, fields=fields, get_field=fields.get)

    def run(cmd: list[str], check: bool) -> None:
        assert check and Path(cmd[1]) == bf16
        Path(cmd[2]).write_text(cmd[3])

    monkeypatch.setattr(subprocess, "run", run)
    module = SimpleNamespace(GGUFReader=read, LlamaFileType=SimpleNamespace(**types))

    def convert() -> dict[str, Any]:
        return quantize(Namespace(name="test", quantizations=kinds, threads=2), bf16, Path("quantize"), module)

    if error:
        with pytest.raises(ValueError, match="BF16" if error == "source" else error):
            convert()
    else:
        assert set(convert()) == {bf16.name, "test-Q4_K_M.gguf", "test-Q5_K_M.gguf"}
