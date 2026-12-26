"""Research uses local model calls and a separately priced, replayable search provider."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from torenia.cli import main
from torenia.evaluation import research
from torenia.evaluation.research import loop, provider
from torenia.evaluation.research.journal import MODEL, Journal, Json, pinned
from torenia.evaluation.research.provider import documents


def cited(facts: list[str]) -> Json:
    text = ""
    annotations = []
    for i, x in enumerate(facts, 1):
        text += "- " + x + " "
        url = f"https://{i}.example/"
        mark = f"([source]({url}))"
        annotations.append(
            dict(
                type="url_citation", start_index=len(text), end_index=len(text) + len(mark), url=url, title=f"page {i}"
            )
        )
        text += mark + "\n"
    return dict(type="output_text", text=text, annotations=annotations)


def test_citations() -> None:
    content = cited(["2024年", "2点"])
    content["annotations"].append(content["annotations"][0])
    assert [r["text"] for r in documents(content)] == ["2024年", "2点"]
    content["annotations"][1]["url"] = "file:///tmp/disallowed"
    assert len(documents(content)) == 1
    assert not documents(dict(text="https://test.example/", annotations=[]))


def test_live_and_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = []

    def provider_stub(payload: Json) -> Json:
        assert "secret-token" not in str(payload) and payload["store"] is False
        prompts.append(payload)
        data = payload["input"]
        output: list[Json] = []
        if "tools" in payload:
            assert payload["max_tool_calls"] == 1
            output.append(dict(type="web_search_call", action=dict(queries=[data])))
            content = cited(["対象の高さ", "未記載", "町は青町", "除外"]) if len(prompts) == 1 else cited(["答えは5m"])
        else:
            role = payload["text"]["format"]["name"]
            if role == "plan":
                assert "町は青町" in data and "除外" not in data
                result: Json = {"query": "青町 高さ"}
            elif role == "answer":
                assert "5m" in data and "未記載" not in data
                result = dict(answer="5m", citations=[1])
            else:
                assert role == "judge"
                assert set(json.loads(data)) == {"answer", "reference", "question"}
                result = dict(grade="correct", reason="matches")
            content = dict(type="output_text", text=json.dumps(result))
        output.append(dict(type="message", content=[content]))
        return dict(status="completed", model=MODEL, usage=dict(input_tokens=100, output_tokens=50), output=output)

    def fake_model(url: str, item: Json) -> float | list[float]:
        inp = item["input"]
        if inp["type"] == "score":
            text = inp["state"]["evidence"][0]["text"]
            point = {"答えは5m": 3, "町は青町": 2, "対象の高さ": 1, "未記載": 0}[text]
            return [float(point == j) for j in range(4)]
        return 0.85 if "5m" in str(inp) else 0.1

    monkeypatch.setenv("OPENAI_API_KEY", "secret-token")
    monkeypatch.setattr(provider, "responses", provider_stub)
    monkeypatch.setattr(loop, "ask", fake_model)
    monkeypatch.setattr(research, "model", lambda *_: "digest")
    q = tmp_path / "q.jsonl"
    q.write_text('{"id":"q","question":"高さは？"}\n')
    ref = tmp_path / "ref.jsonl"
    ref.write_text('{"id":"q","answer":"5m"}\n')
    args = [
        "research",
        "--run",
        "a",
        "--questions",
        str(q),
        "--directory",
        str(tmp_path),
        "--threshold",
        "0",
        "--references",
        str(ref),
    ]
    main([*args, "--live", "--budget-usd", "1", "--gguf", "example"])
    root = tmp_path / "runs/a"
    result = json.loads((root / "q.json").read_text())
    assert result["reason"] == "sufficient" and len(result["trace"]) == 2
    assert result["trace"][1]["query"] == "青町 高さ"
    assert result["trace"][1]["keep"] == [4, 3, 1]
    assert result["citations"] == ["https://1.example/"]
    assert json.loads((root / "q.grade.json").read_text())["grade"] == "correct"
    from torenia.evaluation.research.report import report

    stats = report(tmp_path, research.questions(q), ["a"])["a"]["all"]
    assert stats["grades"] == {"correct": 1} and stats["mean_searches"] == 2
    assert len(prompts) == 5
    db = tmp_path / "calls.sqlite3"
    assert b"secret-token" not in db.read_bytes()
    with sqlite3.connect(db) as con:
        assert con.execute("select sum(usd) from costs").fetchone()[0] == pytest.approx(0.0215)

    from torenia.evaluation.research.pairs import cached

    folder = tmp_path / "pairs/a"
    assert not folder.exists()
    original = root / "q.json"
    saved = original.read_bytes()
    original.write_text("{}")
    with pytest.raises(ValueError, match="mismatch"):
        main([*args, "--pair-percent", "100"])
    assert not folder.exists()
    original.write_bytes(saved)
    main([*args, "--pair-percent", "100"])
    assert len(list(folder.glob("*.input.json"))) == 1
    assert cached(tmp_path, folder) == dict(sampled=1, missing_answer=1)
    assert len(prompts) == 5 and json.loads((root / "q.json").read_text()) == result

    # Derive a first-round answer from the journal without exposing later evidence.
    def earlier(payload: Json) -> Json:
        assert "tools" not in payload and "5m" not in payload["input"]
        assert payload["text"]["format"]["name"] == "answer"
        assert "町は青町" in payload["input"]
        msg = dict(type="output_text", text=json.dumps(dict(answer="不明", citations=[])))
        return dict(
            status="completed",
            model=MODEL,
            usage=dict(input_tokens=10, output_tokens=5),
            output=[dict(type="message", content=[msg])],
        )

    monkeypatch.setattr(provider, "responses", earlier)
    short = [
        "research",
        "--questions",
        str(q),
        "--directory",
        str(tmp_path),
        "--run",
        "a1",
        "--from-run",
        "a",
        "--answer-at",
    ]
    live = ["--live", "--budget-usd", "1"]
    with pytest.raises(ValueError, match="stopped before"):
        main([*short, "3", *live])
    with pytest.raises(ValueError, match="together"):
        main(short[:-1])
    main([*short, "1", *live])
    first = json.loads((tmp_path / "runs/a1/q.json").read_text())
    assert first["trace"] == result["trace"][:1] and first["answer"] == "不明"
    assert len(first["evidence"]) == 3 and "5m" not in str(first)
    summary = report(tmp_path, research.questions(q), ["a", "a1"], by_round=True)
    assert summary["a"]["by_round"]["complete"] == 0
    assert summary["a1"]["by_round"]["steps"][0]["mean_sufficiency"] == 0.1

    def fail(*args: Any) -> None:
        pytest.fail("an offline replay tried to make a call")

    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr(provider, "responses", fail)
    monkeypatch.setattr(loop, "ask", fail)
    main(args)
    main([*short, "1"])
    with pytest.raises(ValueError, match="original torenia"):
        main([*short[:6], "nested", "--from-run", "a1", "--answer-at", "1"])
    with pytest.raises(ValueError, match="mismatch"):
        main([*args, "--threshold", "1"])
    with sqlite3.connect(db) as con:
        con.execute("update calls set checksum='changed'")
    with pytest.raises(ValueError, match="damaged"):
        main(args)
    with pytest.raises(ValueError, match="damaged"):
        main([*short, "1"])


def test_round_cohorts() -> None:
    from torenia.evaluation.research.rounds import trajectory

    doc = {"source": "s", "title": "t", "text": "a", "url": "https://s.test/"}
    empty: Json = dict(documents=[], keep=[])
    first: Json = dict(documents=[doc], keep=[1], p=0.75)
    second: Json = dict(documents=[doc, doc | {"text": "b"}], keep=[2], p=0.2)
    rows = [dict(trace=s) for s in [[first, second], [first], [empty, first], [first, first]]]
    summary = trajectory(rows, 2)
    assert summary["complete"] == 3 and summary["scored"] == 2
    a, b = summary["steps"]
    assert a["reached"] == 4 and b["reached"] == 3
    assert b["mean_candidates"] == pytest.approx(4 / 3) and b["mean_distinct_urls"] == 1
    assert b["mean_new_selected"] == pytest.approx(2 / 3)
    assert a["mean_sufficiency"] == 0.75 and b["mean_sufficiency"] == pytest.approx(0.475)
    assert (b["increased"], b["decreased"], b["unchanged"]) == (0, 1, 1)


def test_reserve_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    file = tmp_path / "calls.sqlite3"
    j = Journal(file, live=True, budget=0.5)
    body = {"model": MODEL, "max_output_tokens": 500}

    def broken() -> Json:
        raise TimeoutError

    with pytest.raises(TimeoutError):
        j.invoke("test", body, broken, paid=True)
    assert j.cost() == 0.35
    with pytest.raises(ValueError, match="budget"):
        j.invoke("test", body, broken, paid=True)
    assert j.invoke("local", {}, lambda: {"ok": 1}) == {"ok": 1}
    j.close()
    cache = Journal(file, live=False)
    assert cache.invoke("local", {}, broken) == {"ok": 1}
    with pytest.raises(ValueError, match="offline"):
        cache.invoke("local", {"changed": 1}, broken)
    cache.close()


def test_empty_search_and_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    j = Journal(tmp_path / "calls.sqlite3", live=True, budget=1)

    def no_results(journal: Journal, role: str, data: Json) -> Json:
        assert role in ("plan", "search")
        return {"documents": [], "queries": []} if role == "search" else {"query": "別表現"}

    monkeypatch.setattr(loop, "call", no_results)
    result = loop.run("公開質問", 2, j, None)
    assert len(result["trace"]) == 2 and not result["citations"] and result["reason"] == "limit"
    j.close()


@pytest.mark.parametrize(
    "text",
    [
        '{"id":"../file","question":"test"}',
        '{"id":"CONFIG","question":"test"}',
        '{"id":"a","question":"test","label":1}',
        '{"id":"a","question":"test"}\n{"id":"a","question":"test"}',
    ],
)
def test_bad_questions(tmp_path: Path, text: str) -> None:
    path = tmp_path / "q.jsonl"
    path.write_text(text)
    with pytest.raises(ValueError):
        research.questions(path)
    with pytest.raises(ValueError):
        research.model("https://not-local.example", path)
    with pytest.raises(ValueError):
        loop.check_ids([1, 1], 2)
    with pytest.raises(ValueError):
        loop.check_ids([3], 2)
    with pytest.raises(ValueError, match="mismatch"):
        _changed(tmp_path)


def _changed(tmp_path: Path) -> None:
    p = tmp_path / "manifest.json"
    pinned(p, {"id": 1}, replay=False)
    pinned(p, {"id": 2}, replay=False)


def test_paired_review(tmp_path: Path) -> None:
    from torenia.evaluation.research.journal import key
    from torenia.evaluation.research.report import report

    items = [dict(id=i, question=f"問{i}") for i in "123"]
    pinned(tmp_path / "protocol.json", dict(questions=key(items), rounds=3), replay=False)
    for arm, answers in (("base", "abc"), ("other", "adc")):
        folder = tmp_path / "runs" / arm
        folder.mkdir(parents=True)
        pinned(folder / "config.json", dict(policy="torenia"), replay=False)
        for item, text in zip(items, answers, strict=True):
            uid = item["id"]
            trace = [{"documents": [uid]}] * (1 if arm == "base" else 2)
            r = dict(id=uid, answer=text, trace=trace, reason="sufficient", citations=[])
            pinned(folder / f"{uid}.json", r, replay=False)
            grade = dict(answer=key(text), reference=key(uid), grade="wrong" if text == "d" else "correct")
            pinned(folder / f"{uid}.grade.json", grade, replay=False)
    path = tmp_path / "blind.jsonl"
    names = ["other", "base"]
    auto = report(tmp_path, items, names, baseline="base", blind=path)
    assert auto["other"]["paired"] == dict(baseline="base", wins=[], losses=["2"], delta_mean_searches=1)
    records = list(map(json.loads, path.read_text().splitlines()))
    assert len(records) == 4
    assert all(
        set(r) == {"id", "question", "reference_sha256", "answer", "correct"} and r["correct"] is None for r in records
    )
    with pytest.raises(FileExistsError):
        report(tmp_path, items, names, blind=path)
    with pytest.raises(ValueError, match="boolean"):
        report(tmp_path, items, names, reviewed=path)

    def save(values: list[Json]) -> None:
        path.write_text("".join(json.dumps(r | dict(correct=r["answer"] != "b")) + "\n" for r in values))

    save(records)
    checked = report(tmp_path, items, names, baseline="base", reviewed=path)
    assert checked["other"]["paired"]["wins"] == ["2"] and checked["base"]["all"]["grades"]["not_correct"] == 1
    assert report(tmp_path, items, names, baseline="base") == auto
    save(records[:-1])
    with pytest.raises(ValueError, match="incomplete review"):
        report(tmp_path, items, names, reviewed=path)
    save(records + [records[0]])
    with pytest.raises(ValueError, match="repeated"):
        report(tmp_path, items, names, reviewed=path)
    records[0]["reference_sha256"] = "changed"
    save(records)
    with pytest.raises(ValueError, match="unexpected"):
        report(tmp_path, items, names, reviewed=path)
    with pytest.raises(ValueError, match="baseline"):
        report(tmp_path, items, names, baseline="missing")
    f = folder / "1.json"
    data = json.loads(f.read_text())
    data["trace"][0]["documents"] = []
    f.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="initial search"):
        report(tmp_path, items, names, baseline="base")
    (folder / "1.grade.json").unlink()
    with pytest.raises(ValueError, match="complete grades"):
        report(tmp_path, items, names, blind=path)


def test_requirements_and_reservation() -> None:
    for parts in [[], ["one"], ["a", " a "], ["a", " "], ["a", "b", "c", "d"], ["x" * 401, "y"]]:
        assert loop.requirements({"requirements": parts}) == []
    with pytest.raises(ValueError):
        loop.requirements({"requirements": "ab"})
    assert loop.requirements({"requirements": [" a ", "b"]}) == ["a", "b"]
    assert loop.reserve([1, 3, 2, 1], []) == [1, 2, 0]
    # Tied probabilities use utility and retrieval order. A shared witness takes one slot.
    assert loop.reserve([1, 3, 2, 1], [[1, 1, 0, 0], [1, 0, 0, 1], [0, 0, 0, 1]]) == [1, 0, 3]
    assert loop.reserve([1, 3, 2, 1], [[0, 0, 0, 1]] * 3) == [1, 2, 3]


def test_focus_and_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    roles: list[str] = []

    def stub(payload: Json) -> Json:
        output: list[Json] = []
        if "tools" in payload:
            role = "search"
            output.append(dict(type="web_search_call", action=dict(queries=["Q"])))
            content = cited(["A", "A2", "A3"] if not roles else ["B"])
        else:
            role = payload["text"]["format"]["name"]
            data = json.loads(payload["input"])
            if role == "split":
                assert data == {"question": "Q"}
                result: Json = dict(requirements=["A?", "B?"])
            elif role == "plan":
                assert data["missing_requirements"] == ["B?"]
                result = dict(query="find B")
            else:
                assert role == "answer" and set(data) == {"question", "evidence"}
                result = dict(answer="answer", citations=[1])
            content = dict(type="output_text", text=json.dumps(result))
        roles.append(role)
        output.append(dict(type="message", content=[content]))
        return dict(status="completed", model=MODEL, usage=dict(input_tokens=10, output_tokens=5), output=output)

    def predict(url: str, item: Json) -> float | list[float]:
        inp = item["input"]
        state = inp["state"]
        text = state["evidence"][0]["text"]
        if inp["instructions"] == loop.SUBQUERY:
            return 0.5 if state["question"] == text + "?" else 0.1
        if inp["type"] == "score":
            return [1, 0, 0, 0] if text == "B" else [0, 0, 0, 1]
        return 0.99

    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setattr(provider, "responses", stub)
    monkeypatch.setattr(loop, "ask", predict)
    db = tmp_path / "calls.sqlite3"
    live = Journal(db, live=True, budget=2)
    try:
        retain = loop.run("Q", 3, live, loop.Torenia(live, "", "model", 0, "retain"))
        assert len(retain["trace"]) == 1 and retain["trace"][0]["missing"] == ["B?"]
        result = loop.run("Q", 3, live, loop.Torenia(live, "", "model", 0, "focus"))
        first, second = result["trace"]
        assert not first["stop"] and first["p"] == 0.99
        assert second["stop"] and second["keep"] == [1, 2, 4] and not second["missing"]
        assert roles == ["search", "split", "answer", "plan", "search", "answer"]
    finally:
        live.close()
    offline = Journal(db, live=False)
    try:
        assert loop.run("Q", 3, offline, loop.Torenia(offline, "", "model", 0, "focus")) == result
    finally:
        offline.close()


@pytest.mark.parametrize(
    "threshold,probability,seek,stop",
    [(-2, 0.1, False, False), (-2, 0.25, True, False), (-2, 0.5, False, True), (0, 0.25, False, False)],
)
def test_uncertain_changes_only_low_confidence_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threshold: float, probability: float, seek: bool, stop: bool
) -> None:
    requests = []

    def stub(j: Journal, role: str, data: Json) -> Json:
        if role == "split":
            return {"requirements": ["A?", "B?"]}
        if role == "search":
            return {"documents": [dict(url="https://a.example/", source="a", title="A", text="A")]}
        if role == "plan":
            requests.append(data)
            return {"query": "follow-up"}
        assert role == "answer"
        return dict(answer="A", citations=[1])

    j = Journal(tmp_path / "q.sqlite", live=True, budget=1)
    pick = loop.Torenia(j, "", "digest", threshold, "uncertain")

    def scores(q: str, docs: list[Json], rank: bool, *, subquery: bool = False) -> list[float]:
        if rank:
            return [0, 0, 1, 0]
        if subquery:
            return [0, 1] if q == "A?" else [1, 0]
        return [1 - probability, probability]

    monkeypatch.setattr(pick, "predict", scores)
    monkeypatch.setattr(loop, "call", stub)
    try:
        result = loop.run("Q", 2, j, pick)
        first = result["trace"][0]
        assert first["stop"] is stop and first["seek_missing"] is seek
        assert len(requests) == int(not stop)
        if requests:
            assert requests[0].get("missing_requirements") == (["B?"] if seek else None)
    finally:
        j.close()


def test_policy_abbreviation() -> None:
    parser = research.parser()
    args = ["--directory", "study", "--questions", "q.jsonl", "--run", "a"]
    assert parser.parse_args(args).policy == "torenia"
    assert parser.parse_args([*args, "--p", "reader"]) == parser.parse_args([*args, "--policy", "reader"])
    sampled = parser.parse_args([*args, "--pair-percent", "5"])
    assert sampled.pair_percent == 5 and sampled.policy == "torenia"
