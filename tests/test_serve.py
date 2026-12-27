"""The release digests select the task even when filenames and sizes match."""

from __future__ import annotations

import hashlib
import io
import json
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from torenia import serve
from torenia.cli import main
from torenia.evaluation import predict

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
STOP = "torenia-stop-v0.1.0-Q8_0"
GENERAL = "torenia-general-v0.3.0-Q8_0"


def test_published_digests() -> None:
    stop, general = serve.DIGESTS["stop"], serve.DIGESTS["general"]
    assert stop["Q8_0"] == "63bd86adbc006d3c9a44f24742acafb38743c8a554c026a3e7bad4e2f921c9d5"
    assert general["Q8_0"] == "9589aec994789995d52fc260c75d904c5152ee909cc574b60abc91a5693e70b5"
    assert general["Q4_K_M"] == "b5ea4212f82f7662347894ef5f6d8b21fa12ccd6a32dbdd77128a1817aeee9ae"
    assert len(stop) == 2 and len(general) == 15
    digests = set(stop.values()) | set(general.values())
    assert len(digests) == 17 and all(len(bytes.fromhex(d)) == 32 for d in digests)


@pytest.fixture
def launch(monkeypatch: pytest.MonkeyPatch) -> Mock:
    for k in list(os.environ):
        if k.startswith("LLAMA_ARG_"):
            monkeypatch.delenv(k)
    for role, data in [("stop", b"old"), ("general", b"new")]:
        monkeypatch.setitem(serve.DIGESTS[role], "Q8_0", hashlib.sha256(data).hexdigest())
    execute = Mock()
    monkeypatch.setattr(os, "execvp", execute)
    return execute


@pytest.mark.parametrize(
    "role,data,other,name,context,port",
    [("stop", b"old", "general", STOP, "8192", "8099"), ("general", b"new", "stop", GENERAL, "2048", "8100")],
)
def test_profile_follows_bytes(
    tmp_path: Path,
    launch: Mock,
    capsys: pytest.CaptureFixture[str],
    role: str,
    data: bytes,
    other: str,
    name: str,
    context: str,
    port: str,
) -> None:
    model = tmp_path / "shared file.gguf"
    model.write_bytes(data)
    path = tmp_path / "torenia-4b-Q8_0.gguf"
    path.symlink_to(model)
    main(["serve", role, str(path), "--check-only"])
    assert name in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        main(["serve", other, str(path)])
    assert f"found {name}, expected {other}" in capsys.readouterr().err
    launch.assert_not_called()
    main(["serve", role, str(path)])
    launch.assert_called_once_with(
        "llama-server",
        [
            "llama-server",
            "-m",
            str(model.resolve()),
            "--alias",
            name,
            "-c",
            context,
            "--parallel",
            "1",
            "--flash-attn",
            "on",
            "--no-context-shift",
            "--host",
            "127.0.0.1",
            "--port",
            port,
        ],
    )


def test_bad_file_and_overrides_never_launch(tmp_path: Path, launch: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "torenia-4b-Q8_0.gguf"
    cmd = ["serve", "stop", str(path)]
    for target in (path, tmp_path):
        with pytest.raises(SystemExit, match="2"):
            main([*cmd[:2], str(target)])
    path.write_bytes(b"bad")
    (tmp_path / "SHA256SUMS").write_text(hashlib.sha256(b"bad").hexdigest() + "  " + path.name)
    with pytest.raises(SystemExit, match="2"):
        main(cmd)
    path.write_bytes(b"old")
    for arg in ("--port", "--model", "--alias"):
        with pytest.raises(SystemExit, match="2"):
            main([*cmd, arg, "other"])
    monkeypatch.setenv("LLAMA_ARG_HF_REPO", "other")
    with pytest.raises(SystemExit, match="2"):
        main(cmd)
    launch.assert_not_called()


def respond(payload: object) -> Mock:
    return Mock(return_value=io.BytesIO(json.dumps(payload).encode()))


@pytest.mark.parametrize(
    "role,name", [("stop", STOP), ("general", GENERAL), ("general", "torenia-general-v0.3.0-Q4_K_M")]
)
def test_check_alias(monkeypatch: pytest.MonkeyPatch, role: str, name: str) -> None:
    info = respond({"data": [{"id": name}]})
    monkeypatch.setattr(serve, "urlopen", info)
    serve.check_server("http://localhost:9999/", role)
    info.assert_called_once_with("http://localhost:9999/v1/models", timeout=10)


@pytest.mark.parametrize(
    "data",
    [
        None,
        [],
        [{}],
        [{"id": "torenia-4b-Q8_0.gguf"}],
        [{"id": GENERAL}, {"id": STOP}],
        [{"id": GENERAL + "-fake"}],
        [{"id": "torenia-general-v0.1.0-Q8_0"}],
    ],
)
def test_require_one_exact_alias(monkeypatch: pytest.MonkeyPatch, data: object) -> None:
    monkeypatch.setattr(serve, "urlopen", respond({"data": data}))
    with pytest.raises(ValueError):
        serve.check_server("http://localhost", "general")


@pytest.mark.parametrize(
    "example", ["rank_passages", "select_passages", "review_evidence", "ask_llama_server", "search_loop"]
)
def test_example_rejects_crossed_server_before_scoring(
    monkeypatch: pytest.MonkeyPatch, example: str, capsys: pytest.CaptureFixture[str]
) -> None:
    alias = GENERAL if example in {"ask_llama_server", "search_loop"} else STOP
    monkeypatch.syspath_prepend(str(EXAMPLES))
    args = [example, "--server", "http://localhost", "--check-server"]
    if example == "search_loop":
        args.extend(["--threshold", "0.0407"])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(serve, "urlopen", respond({"data": [{"id": alias}]}))
    requests = Mock(side_effect=AssertionError("inference attempted"))
    monkeypatch.setattr(predict, "urlopen", requests)
    with pytest.raises(SystemExit, match="2"):
        runpy.run_path(str(EXAMPLES / (example + ".py")), run_name="__main__")
    assert alias in capsys.readouterr().err
    requests.assert_not_called()


def test_predict_checks_before_output_and_preserves_unchecked_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "input"
    src.write_text("")
    dest = tmp_path / "out"
    cmd = ["predict", "--records", str(src), "--output", str(dest)]
    info = Mock(
        side_effect=[
            OSError("down"),
            io.BytesIO(b"invalid"),
            io.BytesIO(json.dumps({"data": [{"id": GENERAL}]}).encode()),
        ]
    )
    monkeypatch.setattr(serve, "urlopen", info)
    with pytest.raises(SystemExit, match="2"):
        main([*cmd, "--export", "x", "--expect-role", "stop"])
    info.assert_not_called()
    for _ in range(3):
        with pytest.raises(SystemExit, match="2"):
            main([*cmd, "--server", "http://localhost", "--expect-role", "stop"])
        assert not dest.exists() and not (tmp_path / "out.part").exists()
    main([*cmd, "--server", "http://localhost"])
    assert dest.exists() and info.call_count == 3


@pytest.mark.parametrize("checked", [True, False])
def test_predict_checks_once_per_batch_and_keeps_legacy_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checked: bool,
) -> None:
    info = respond({"data": [{"id": STOP}]})
    monkeypatch.setattr(serve, "urlopen", info)
    answers = Mock(side_effect=[io.BytesIO(b'{"answers":{"q":{"noul":0.75}}}') for _ in range(2)])
    monkeypatch.setattr(predict, "urlopen", answers)
    records = tmp_path / "records.jsonl"
    dest = tmp_path / "predictions.jsonl"
    options = [{"label": v, "description": v} for v in ("false", "true")]
    question = {"type": "noul", "state": {}, "instructions": "stop?", "options": options}
    records.write_text("".join(json.dumps({"id": i, "input": question}) + "\n" for i in ("a", "b")))
    cmd = ["predict", "--server", "http://localhost/", "--records", str(records), "--output", str(dest)]
    main([*cmd, "--expect-role", "stop"] if checked else cmd)
    assert info.call_count == int(checked)
    assert [call.args[0].full_url for call in answers.call_args_list] == ["http://localhost/v1/systemone"] * 2
    assert [json.loads(line) for line in dest.read_text().splitlines()] == [{"id": i, "p": 0.75} for i in ("a", "b")]
