"""The v0.2.0 passage contract and the v0.1.0 stop contract stay separate."""

from __future__ import annotations

import io
import json
import runpy
from pathlib import Path
from typing import Any
from urllib.request import Request

import pytest

from torenia.evaluation import predict
from torenia.relevance import MAX_INPUT_TOKENS, rank, records

legacy = runpy.run_path(str(Path(__file__).parents[1] / "examples/ask_llama_server.py"))
QUESTION = "両館の開館年は？"


def passage(uid: str) -> dict[str, Any]:
    return {
        "id": uid,
        "source": "example.org",
        "title": "沿革",
        "text": "青谷図書館は1987年に開館した。",
        "number": 99,
        "grade": 1,
    }


def test_rank_all_with_stable_ties() -> None:
    passages = [passage(k) for k in ("z", "b", "a")]
    scores = iter((0.1, 0.8, 0.8))
    assert rank(QUESTION, passages, lambda _: next(scores)) == [
        {"id": "b", "original_rank": 2, "score": 0.8},
        {"id": "a", "original_rank": 3, "score": 0.8},
        {"id": "z", "original_rank": 1, "score": 0.1},
    ]
    assert passages[0]["number"] == 99


def test_passage_request(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = []

    def reply(req: Request, timeout: int) -> io.BytesIO:
        assert req.full_url == "http://localhost/v1/systemone" and isinstance(req.data, bytes)
        sent.append(json.loads(req.data))
        return io.BytesIO(b'{"usage":{"input_tokens":2048},"answers":{"q":{"noul":0.75}}}')

    monkeypatch.setattr(predict, "urlopen", reply)
    rank(
        QUESTION,
        [passage("a"), passage("b")],
        lambda r: predict.ask("http://localhost", r, max_tokens=MAX_INPUT_TOKENS),
    )
    expected: dict[str, Any] = {
        "state": {
            "question": QUESTION,
            "evidence": [dict(number=1, source="example.org", title="沿革", text="青谷図書館は1987年に開館した。")],
        },
        "questions": {
            "q": {
                "type": "noul",
                "instructions": "この一件に質問への答えの少なくとも一部が明記されているか。",
                "criteria": {"false": "いいえ", "true": "はい"},
            }
        },
    }
    assert sent == [expected, expected]
    assert list(sent[0]["questions"]["q"]["criteria"]) == ["false", "true"]
    assert (
        legacy["decision_record"](legacy["EXAMPLE"])["input"]["instructions"]
        != expected["questions"]["q"]["instructions"]
    )


@pytest.mark.parametrize("count", [0, -1, 2049, True, "2048", None])
def test_usage_required_for_ranking_only(monkeypatch: pytest.MonkeyPatch, count: Any) -> None:
    def reply(req: Request, timeout: int) -> io.BytesIO:
        data = {"usage": {"input_tokens": count}, "answers": {"q": {"noul": 0.75}}}
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(predict, "urlopen", reply)
    with pytest.raises(ValueError, match="input length"):
        predict.ask("http://localhost", records(QUESTION, [passage("a")])[0], max_tokens=MAX_INPUT_TOKENS)
    assert predict.ask("http://localhost", legacy["decision_record"](legacy["EXAMPLE"])) == 0.75


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        [passage("a"), passage("a")],
        [{}],
        [passage("")],
        [dict(passage("a"), text=" ")],
        [dict(passage("a"), source=None)],
    ],
)
def test_bad_input_before_inference(invalid: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError):
        rank(QUESTION, invalid, lambda _: pytest.fail("called model"))
    with pytest.raises(ValueError):
        records(" ", [passage("a")])


@pytest.mark.parametrize("score", [True, -0.1, 1.1, float("nan"), float("inf"), [0.1, 0.9]])
def test_bad_score(score: float | list[float]) -> None:
    with pytest.raises(ValueError):
        rank(QUESTION, [passage("a")], lambda _: score)


def test_export_dtype(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from torenia import decision

    settings: dict[str, Any] = {}

    class LocalModel:
        def __init__(self, path: Path, device: str, dtype: Any = None) -> None:
            settings.update(path=path, device=device, dtype=dtype)

        def predict(self, inp: dict[str, Any]) -> dict[str, Any]:
            assert inp["type"] == "noul"
            return {"probabilities": [0.125, 0.875]}

    monkeypatch.setattr(decision, "DecisionModel", LocalModel)
    for mode in (None, object()):
        call = predict.export_predictor(tmp_path, "cpu", dtype=mode)
        assert settings == {"path": tmp_path, "device": "cpu", "dtype": mode}
        assert call(records(QUESTION, [passage("a")])[0]) == 0.875
