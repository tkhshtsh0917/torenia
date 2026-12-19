from pathlib import Path
from unittest.mock import Mock

import pytest

from torenia.evaluation import citations
from torenia.evaluation.research import provider, verified
from torenia.evaluation.research.journal import MODEL, Journal, Json
from torenia.evaluation.research.loop import Torenia


def test_route() -> None:
    assert verified.route(0.3, 0.2, 0.5) == (True, True)
    assert verified.route(0.19, 0.2, 0.7) == (False, True)
    assert verified.route(0.95, 0.2, 0.7) == (True, False)
    assert verified.route(0.01, 0.2, 0.7) == (False, False)
    for z in (-3, -2, -1, 0, 1):
        assert (verified.calibrate(z, 2, 4) >= verified.calibrate(-2, 2, 4)) == (z >= -2)
    with pytest.raises(ValueError):
        verified.calibrate(1, 0, 2)


def test_pages_and_dependent(monkeypatch: pytest.MonkeyPatch) -> None:
    annotations = [dict(type="url_citation", url=f"https://example.org/{i}", start_index=4 + i) for i in range(2)]
    content = dict(text="abc [a][b]", annotations=annotations)
    assert "urls" not in provider.documents(content)[0]
    assert len(provider.documents(content, True)[0]["urls"]) == 2
    j = Mock()
    monkeypatch.setattr(
        verified, "call", Mock(return_value={"requirements": ["Xの作者", "その出身地"], "dependent": False})
    )
    assert verified.split(j, "q") == []
    assert verified.required_host("日本語版Wikipediaの「山」の記事で") == "ja.wikipedia.org"
    assert verified.required_host("日本語版ウィキペディアができた年") is None
    assert verified.draft(j, "日本語版Wikipediaで調べて", [dict(source="en.wikipedia.org")]) == {"rejection": "host"}


@pytest.mark.parametrize("reply,expected", [(False, "abstain"), (None, "abstain"), (True, "answer")])
def test_routes_and_forcing(reply: bool | None, expected: str, monkeypatch: pytest.MonkeyPatch) -> None:
    j = Mock(trace=[])
    model = Torenia(j, "", "digest", -2)
    monkeypatch.setattr(model, "predict", lambda q, docs, rank, **kw: [0, 0, 0, 1] if rank else [0.6, 0.4])

    def fake(journal: Journal, role: str, payload: Json, **kwargs: object) -> Json:
        if role == "search":
            return dict(documents=[dict(source="a", title="b", text="fact", urls=["https://a/1"])])
        if role == "plan":
            assert payload["missing_requirements"] == ["a", "b"]
            return dict(query="more")
        if role == "decompose":
            return dict(requirements=["a", "b"], dependent=False)
        if role == "delegate":
            return dict(sufficient=reply)
        if role == "claims":
            return dict(claims=[dict(text="fact", citations=[1])])
        assert role == "verify"
        return dict(complete=True, labels=["支持"])

    monkeypatch.setattr(verified, "call", fake)
    natural = verified.run_verified(model, "q", policy="redirect")
    forced = verified.run_verified(model, "q", policy="redirect", force=True)
    assert natural["decision"] == expected
    assert len(forced["trace"]) == 3
    assert natural["trace"] == forced["trace"][: natural["rounds"]]
    assert (natural["rounds"], natural["answer"]) == ((1, "fact") if reply else (3, ""))


def test_cache_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    raw = dict(
        model=MODEL,
        usage=dict(input_tokens=10, output_tokens=10),
        status="completed",
        output=[dict(type="message", content=[dict(type="output_text", text='{"requirements":[]}')])],
    )
    send = Mock(side_effect=[dict(raw, status="incomplete"), raw, TimeoutError()])
    monkeypatch.setattr(provider, "responses", send)
    j = Journal(tmp_path / "calls", live=True, budget=2)
    try:
        with pytest.raises(ValueError, match="incomplete"):
            provider.call(j, "split", {})
        assert provider.call(j, "split", {}) == {"requirements": []}
        assert provider.call(j, "split", {}) == {"requirements": []}
        for _ in range(2):
            assert provider.call(j, "delegate", {}, prompt="check", schema={"ok": {"type": "boolean"}}) == {}
        assert send.call_count == 3
        assert 0.70 < j.cost() < 0.71
    finally:
        j.close()


def test_invalid_passage(monkeypatch: pytest.MonkeyPatch) -> None:
    passage = dict(start=20, text="abc")
    source = dict(url="https://a", host="a", sha256="digest", passages=[passage])
    ballot = dict(question="q", claims=[dict(text="a", sources=[source])])
    monkeypatch.setattr(citations, "call", Mock(return_value=dict(complete=True, claim1=dict(label="支持", ids=[2]))))
    assert not citations.screen(Mock(), ballot)["accepted"]
    monkeypatch.setattr(citations, "call", Mock(return_value=dict(complete=True, claim1=dict(label="支持", ids=[1]))))
    assert citations.screen(Mock(), ballot)["reviews"][0]["anchors"][0][0]["start"] == 20


@pytest.mark.parametrize(
    "invalid",
    [
        {"complete": True, "claim2": "支持"},
        {"complete": True, "claim1": "支持", "claim2": "支持"},
        {"complete": True, "claim1": "yes"},
        {"complete": 1, "claim1": "支持"},
    ],
)
def test_keyed_verdict(monkeypatch: pytest.MonkeyPatch, invalid: Json) -> None:
    claims = [dict(text="fact", citations=[1, 2])]
    checker = Mock(side_effect=[invalid, {"complete": True, "claim1": "不足"}, {"complete": True, "claim1": "支持"}])
    monkeypatch.setattr(verified, "call", checker)
    assert verified.verify_fields(Mock(), "q", [], claims)["rejection"] == "invalid verdict"
    assert not verified.verify_fields(Mock(), "q", [], claims)["accepted"]
    assert verified.verify_fields(Mock(), "q", [], claims)["accepted"]
    assert checker.call_args.args[2]["claims"] == {"claim1": claims[0]}


def test_task_scaling() -> None:
    ps = [0.0, 0.1, 0.9, 0.0]
    assert verified.rescale(ps, 1) == ps
    assert verified.rescale(ps, 2) == pytest.approx([0, 0.25, 0.75, 0])
    for t in (0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            verified.rescale(ps, t)


@pytest.mark.parametrize("policy", ["reader", "guard"])
def test_keyed_paths(policy: str, monkeypatch: pytest.MonkeyPatch) -> None:
    model = Torenia(Mock(trace=[]), "", "x", -2)
    predict = Mock(side_effect=lambda q, docs, rank, **kw: [0, 0, 0, 1] if rank else [0, 1])
    monkeypatch.setattr(model, "predict", predict)

    def fake(journal: Journal, role: str, payload: Json, **kwargs: object) -> Json:
        if role == "search":
            return dict(documents=[dict(source="a", title="b", text=str(i), urls=[f"https://a/{i}"]) for i in range(3)])
        if role == "plan":
            if policy == "guard":
                assert payload["check"] == {"gap": "month"}
            return dict(query="more")
        if role == "decompose":
            return dict(requirements=[], dependent=True)
        if role == "reader":
            return dict(keep=[3, 1], stop=True)
        if role == "claims":
            return dict(claims=[dict(text="answer", citations=[1])])
        if role == "check_fields":
            return dict(complete=True, claim1="支持")
        assert role == "constraint"
        return dict(gap="month")

    monkeypatch.setattr(verified, "call", fake)
    result = verified.run_verified(model, "q", policy=policy, keyed=True)
    if policy == "reader":
        predict.assert_not_called()
        assert result["claims"][0]["sources"][0]["text"] == "2"
    else:
        assert result["decision"] == "abstain" and result["rounds"] == 3


def test_duplicate_verdict_keys() -> None:
    with pytest.raises(ValueError, match="duplicate response key"):
        provider.unique_fields([("claim1", "不足"), ("claim1", "支持")])


def test_reader_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Torenia(Mock(trace=[]), "", "x", 0)

    def fake(journal: Journal, role: str, payload: Json, **kwargs: object) -> Json:
        if role == "search":
            return dict(
                documents=[
                    dict(source="a", title="b", text=payload["query"] + str(i), urls=["https://a"]) for i in range(3)
                ]
            )
        if role == "plan":
            return dict(query="more")
        if role == "reader":
            return dict(keep=[1], stop=False) if len(payload["evidence"]) == 3 else dict(keep=[6, 2, 3, 1], stop=True)
        if role == "claims":
            return dict(claims=[dict(text="fact", citations=[1])])
        assert role == "check_fields"
        return dict(complete=True, claim1="支持")

    monkeypatch.setattr(verified, "call", fake)
    step = verified.run_verified(model, "q", policy="reader", keyed=True)["trace"][-1]
    assert step["requested"] == [6, 2, 3, 1]
    assert step["keep"] == [6, 2, 3]


def test_scoped_passages(monkeypatch: pytest.MonkeyPatch) -> None:
    src = dict(url="https://a", host="a", sha256="digest", passages=[dict(start=1, text="abc")])
    ballot = dict(question="q", claims=[dict(text="a", sources=[src]), dict(text="b", sources=[src, src])])

    def support(token: str) -> Json:
        return dict(label="支持", ids=[token])

    check = Mock(
        side_effect=[
            dict(complete=True, claim1=support("claim2_p1"), claim2=support("claim2_p2")),
            dict(complete=True, claim1=support("claim1_p1"), claim2=support("claim2_p2")),
        ]
    )
    monkeypatch.setattr(citations, "call", check)
    assert not citations.assess(Mock(), ballot, 0, scoped=True)["accepted"]
    assert citations.assess(Mock(), ballot, 0, scoped=True)["accepted"]
    schema = check.call_args.kwargs["schema"]
    assert schema["claim1"]["properties"]["ids"]["items"]["enum"] == ["claim1_p1"]
    assert schema["claim2"]["properties"]["ids"]["items"]["enum"] == ["claim2_p1", "claim2_p2"]
