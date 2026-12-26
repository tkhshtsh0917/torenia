"""Paired evaluation must include stops without disclosing the gate to the worker."""

import json
from pathlib import Path

import pytest

from torenia.evaluation.research.journal import Json
from torenia.evaluation.research.pairs import MissingObservation, capture, collect, outcomes, packets


def doc(n: int) -> Json:
    return dict(source="site", title=f"page{n}", url=f"https://site/{n}", text=f"fact{n}", private="hidden")


def save(path: Path, stop: bool = True, rate: int = 100, i: str = "item") -> None:
    capture(
        path,
        rate,
        {"model": "v"},
        dict(id=i, question="Q"),
        dict(stop=stop, p=float(stop), keep=[2 if stop else 1], documents=[doc(1), doc(2)]),
    )


def worker(role: str, data: Json) -> Json:
    assert "hidden" not in str(data)
    if role == "search":
        assert data == {"query": "more"}
        return {"documents": [doc(1), doc(3)]}
    assert set(data) == ({"question", "evidence", "past_queries"} if role == "plan" else {"question", "evidence"})
    assert [e["text"] for e in data["evidence"]][:2] == ["fact1", "fact2"]
    if role == "plan":
        return {"query": "more"}
    n = len(data["evidence"])
    return dict(answer=f"A{n}", citations=[n])


def test_both_paths(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for path, stop in [(a, True), (b, False)]:
        save(path, stop)
        save(path, stop)
        assert collect(path, "one", worker) == dict(sampled=1, complete=1)
        assert collect(path, "one", lambda *_: pytest.fail("repeated"))["complete"] == 1
        assert outcomes(path, "one", [])[0]["delta"] is None
        review = packets(path, "one")
        assert len(review) == 2 and all(set(x) == {"question", "token", "answer", "citations"} for x in review)
        assert all(x["citations"][0]["text"] == "fact" + x["answer"][-1] for x in review)
        for sign in [-1, 1]:
            votes = [
                dict(token=x["token"], grade="complete" if (x["answer"] == "A3") == (sign == 1) else "citation")
                for x in review
            ]
            assert outcomes(path, "one", votes)[0]["delta"] == sign
            with pytest.raises(ValueError):
                outcomes(path, "one", votes * 2)
        with pytest.raises(ValueError):
            outcomes(path, "one", [dict(token="unknown", grade="wrong")])
    left, right = packets(a, "one"), packets(b, "one")
    assert sorted(p["answer"] for p in left) == sorted(p["answer"] for p in right)
    with pytest.raises(ValueError):
        outcomes(b, "one", [dict(token=left[0]["token"], grade="wrong")])
    with pytest.raises(ValueError):
        save(a, False)
    with pytest.raises(ValueError):
        save(a, True, 10)
    f = next(a.glob("*.input.json"))
    f.write_text(json.dumps(json.loads(f.read_bytes()) | dict(stop=False)))
    with pytest.raises(ValueError, match="damaged"):
        collect(a, "one", worker)


def test_missing_retry(tmp_path: Path) -> None:
    a = tmp_path / "private"
    save(a)
    capture(a, 100, {"model": "v"}, dict(id="blank", question="empty"), dict(documents=[], stop=False, keep=[]))

    def missing(role: str, data: Json) -> Json:
        if role == "search":
            raise MissingObservation(role)
        return worker(role, data)

    assert collect(a, "v", missing) == dict(sampled=2, empty=1, missing_search=1)
    assert not packets(a, "v")
    assert [r["delta"] for r in outcomes(a, "v", [])] == [None, None]

    def resume(role: str, data: Json) -> Json:
        assert role == "search"
        return dict(documents=[])

    assert collect(a, "v", resume) == dict(sampled=2, empty=1, complete=1, no_addition=1)
    assert len(packets(a, "v")) == 1
    assert not packets(a, "other")
    assert outcomes(a, "v", [dict(token=packets(a, "v")[0]["token"], grade="wrong")])[0]["delta"] == 0
    with pytest.raises(ValueError):
        collect(a, "bad", lambda *_: dict(answer="bad", citations=[99]))
    assert collect(a, "bad", worker)["complete"] == 1


def test_sampling(tmp_path: Path) -> None:
    for stop in (True, False):
        for i in range(50):
            save(tmp_path / str(stop), stop, 30, str(i))
    ids = [{f.name for f in d.glob("*.input.json")} for d in tmp_path.iterdir()]
    assert ids[0] == ids[1] and 0 < len(ids[0]) < 50


def test_example_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy
    import subprocess
    import sys

    from torenia.evaluation.research.pairs import save_text

    path = Path(__file__).resolve().parents[1] / "examples/paired_search.py"
    binary = tmp_path / "llama-completion"
    binary.write_text("first")
    binary.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    folder = tmp_path / "study"
    save(folder)
    corpus = tmp_path / "docs"
    corpus.write_text(json.dumps(doc(3)))
    monkeypatch.setattr(sys, "argv", [str(path), str(folder), str(corpus), str(binary)])
    script = runpy.run_path(str(path))
    model = tmp_path / "model"
    model.write_text("first")
    sys.argv[-1] = str(model)
    engine, _ = script["local"](model, corpus)
    outputs = iter([b"{", b'{"answer":"","citations":[]}', b'{"answer":"ok","citations":[]}'])

    def fake(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess([], 0, next(outputs))

    monkeypatch.setattr(subprocess, "run", fake)
    for _ in range(2):
        script["main"]()
        assert not packets(folder, engine)
    script["main"]()
    script["main"]()
    assert len(packets(folder, engine)) == 1
    review = next(f for f in folder.glob("*.review.jsonl") if f.stat().st_size)
    with pytest.raises(ValueError):
        save_text(review, "changed")
    assert json.loads(review.read_bytes()) == packets(folder, engine)[0]
    binary.write_text("second")
    assert engine != script["local"](model, corpus)[0]
    grades = tmp_path / "grades"
    grades.write_text("")
    binary.unlink()
    monkeypatch.setattr(sys, "argv", [*sys.argv[:2], "--grades", str(grades), "--engine", engine])
    script["main"]()


def test_missing_review_key(tmp_path: Path) -> None:
    folder = tmp_path / "study"
    save(folder)
    collect(folder, "test", worker)
    metadata = next(folder.glob("*/engine.json"))
    metadata.unlink()
    with pytest.raises(ValueError, match="restore"):
        collect(folder, "test", worker)
    assert not metadata.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"id": 0},
        {"id": " "},
        {"question": None},
        {"question": ""},
        {"stop": "false"},
        {"stop": 1},
        {"p": True},
        {"p": 12},
        {"p": -0.1},
        {"p": float("nan")},
        {"p": "0.5"},
        {"keep": [0]},
        {"keep": [2]},
        {"keep": [1, 1]},
        {"keep": [True]},
        {"keep": [[1]]},
        {"documents": [{}]},
        {"documents": None},
    ],
)
def test_invalid_snapshot(tmp_path: Path, change: Json) -> None:
    item = dict(id="q", question="Q")
    first = dict(stop=False, keep=[1], documents=[doc(1), doc(1)])
    folder = tmp_path / "study"
    with pytest.raises(ValueError):
        capture(folder, 100, {}, item | change, first | change)
    assert not folder.exists()


def test_step_restore_across_engines(tmp_path: Path) -> None:
    from torenia.evaluation.research.journal import key

    folder = tmp_path / "study"
    save(folder)
    collect(folder, "a", worker)
    a, b = (folder / key(["pairs-v1", name]) for name in ("a", "b"))

    def unavailable(role: str, data: Json) -> Json:
        raise MissingObservation(role)

    assert collect(folder, "b", unavailable)["missing_answer"] == 1
    for step in a.glob("*.step.json"):
        (b / step.name).write_bytes(step.read_bytes())
    with pytest.raises(ValueError, match="incompatible engine"):
        collect(folder, "b", worker)
    assert not packets(folder, "b")
    assert len(packets(folder, "a")) == 2


def test_uncited_grade(tmp_path: Path) -> None:
    folder = tmp_path / "study"
    save(folder)

    def uncited(role: str, data: Json) -> Json:
        result = worker(role, data)
        if role == "answer" and result["answer"] == "A3":
            result["citations"] = []
        return result

    collect(folder, "v", uncited)
    tokens = {p["answer"]: p["token"] for p in packets(folder, "v")}
    first = dict(token=tokens["A2"], grade="wrong")

    def vote(grade: str) -> Json:
        return dict(token=tokens["A3"], grade=grade)

    with pytest.raises(ValueError, match="requires at least one citation"):
        outcomes(folder, "v", [first, vote("complete")])
    for grade in ("wrong", "hold", "citation"):
        assert outcomes(folder, "v", [first, vote(grade)])[0]["delta"] == 0
    assert outcomes(folder, "v", [first])[0]["delta"] is None


@pytest.mark.parametrize("field", ["grade", "token"])
def test_duplicate_grade_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    import runpy
    import sys

    folder = tmp_path / "study"
    save(folder)
    collect(folder, "v", worker)
    token = packets(folder, "v")[0]["token"]
    grades = tmp_path / "votes.jsonl"
    grades.write_text('{"' + field + '":"wrong","token":"' + token + '","grade":"complete"}\n')
    path = Path(__file__).resolve().parents[1] / "examples/paired_search.py"
    monkeypatch.setattr(sys, "argv", [str(path), str(folder), "--grades", str(grades), "--engine", "v"])
    with pytest.raises(ValueError, match="duplicate"):
        runpy.run_path(str(path), run_name="__main__")


def test_recheck_saved_decision(tmp_path: Path) -> None:
    from torenia.evaluation.research.journal import key

    folder = tmp_path / "study"
    save(folder)
    path = next(folder.glob("*.input.json"))
    row = json.loads(path.read_bytes())
    del row["checksum"]
    row["stop"] = "false"
    path.write_text(json.dumps(dict(row, checksum=key(row))))
    with pytest.raises(ValueError, match="boolean stop"):
        outcomes(folder, "v", [])


def test_unbound_step_rejected(tmp_path: Path) -> None:
    from torenia.evaluation.research.journal import key

    folder = tmp_path / "study"
    save(folder)
    collect(folder, "v", worker)
    request = ["search", {"query": "more"}]
    path = folder / key(["pairs-v1", "v"]) / (key(request) + ".step.json")
    step = json.loads(path.read_bytes())
    step["checksum"] = key([*request, step["value"]])
    path.write_text(json.dumps(step))
    with pytest.raises(ValueError, match="incompatible engine"):
        collect(folder, "v", worker)
    # A completed pair is independently bound to the engine and still reviewable.
    assert len(packets(folder, "v")) == 2
