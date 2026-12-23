"""Prefix-only recovery never overrides verification or grants access to a new source."""

import hashlib
import json
from pathlib import Path

import pytest

from torenia.evaluation.refine.citations import ballot, excerpts
from torenia.evaluation.refine.policy import attributed
from torenia.evaluation.refine.queries import replacement, source_host, targeted
from torenia.evaluation.refine.recovery import observe, plan, prepare, swaps
from torenia.evaluation.research.journal import Json, key


def card(i: int, host: str = "example.org") -> Json:
    return dict(id=str(i), urls=[f"https://{host}/{i}"], source=host, title="report", text=f"Rainfall in district {i}")


def prefix(
    q: str, pages: Path, *, error: str = "", redirect: str = "", text: str = "Rainfall reached 250 mm. " * 160
) -> Json:
    d = card(1)
    url = d["urls"][0]
    data = dict(url=url, final=redirect or url, sha256="0" * 64, text=text, error=error)
    (pages / (hashlib.sha256(url.encode()).hexdigest() + ".json")).write_text(json.dumps(data))
    claims = [dict(text="Rainfall reached 250 mm.", citations=[1])]
    entries = ballot(q, attributed(claims, [d]), pages)["claims"]
    vote = dict(snapshot=key(entries), supported=[False], accepted=False)
    return dict(
        action="continue",
        candidate=dict(claims=claims, originals=vote, accepted=False),
        documents=[d],
        query=q,
        stop=True,
        selected=[d],
        requirements=[],
        missing=[],
        values=[2.0],
        requirement_scores=[],
        keep=[1],
    )


def test_projection_and_reread(tmp_path: Path) -> None:
    q = "Rainfall?"
    step = prefix(q, tmp_path)
    x = plan(q, [step], tmp_path)
    step.update(uid="hidden", step_hash="hidden", outcome="hidden", gold="hidden", calls=["hidden"])
    assert plan(q, [step], tmp_path) == x
    assert "hidden" not in json.dumps(x)
    assert x["menu"] == [dict(action="hold"), dict(action="reread", index=0)]
    assert x["request"]["decomposition"] == "unresolved"
    r = x["rereads"][0]
    branch = prepare(x, 1)
    assert branch["action"] == "review" and "accepted" not in branch
    assert branch["source"]["passages"] == r["original"]["passages"] + r["alternative"]["passages"][:1]
    with pytest.raises(ValueError):
        prepare(x, -1)
    for a in r["alternative"]["passages"]:
        assert all(a["end"] <= p["start"] or a["start"] >= p["end"] for p in r["original"]["passages"])
    assert plan(q, [step], tmp_path, conflict=True)["menu"] == [dict(action="hold")]
    assert plan(q, [step], tmp_path, fixed_url="https://example.org/2")["menu"] == [dict(action="hold")]
    with pytest.raises(ValueError):
        plan(q, [step, dict(step, action="answer")], tmp_path)
    step["candidate"]["originals"]["snapshot"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        observe(q, [step], tmp_path)


@pytest.mark.parametrize(
    ("error", "redirect", "expected"),
    [("403", "", "unavailable"), ("", "https://other.org/a", "source_mismatch"), ("", "", "window")],
)
def test_no_unsupported_retry(tmp_path: Path, error: str, redirect: str, expected: str) -> None:
    q = "site:example.org Rainfall?"
    s = prefix(q, tmp_path, error=error, redirect=redirect, text="api_key " * 500)
    x = plan(
        q, [s], tmp_path, fixed_url=s["selected"][0]["urls"][0], search=("Rainfall", "Rainfall", "Rainfall report")
    )
    assert x["menu"] == [dict(action="hold")]
    assert x["request"]["failed"][0]["sources"] == [dict(citations=[1], has_passages=False, status=expected)]
    assert not x["rereads"]


def test_shorter_window_and_invalid_citation(tmp_path: Path) -> None:
    q = "Rainfall?"
    s = prefix(q, tmp_path, text="Rainfall " * 34 + "@ " * 400)
    x = observe(q, [s], tmp_path)
    assert x["rereads"][0]["alternative"]["passages"][0]["end"] == 230
    s["candidate"]["claims"][0]["citations"] = [0]
    with pytest.raises(ValueError):
        observe(q, [s], tmp_path)
    with pytest.raises(ValueError):
        excerpts(q, q, "text", exclude=((0, 5),))


def test_swap_one_only(tmp_path: Path) -> None:
    q = "site:example.org Rainfall?"
    pool = [card(i) for i in range(6)]
    pool[-1]["urls"].append("https://other.org/1")
    pool[-2] = card(4, "other.org")
    s = dict(
        action="continue",
        query=q,
        documents=pool,
        selected=pool[:3],
        keep=[1, 2, 3],
        values=[3, 2, 1, 0.3, 0.2, 0.1],
        requirements=["part"],
        missing=[],
        requirement_scores=[[0, 0, 0.8, 0, 0, 0]],
        candidate={},
        stop=False,
    )
    result = swaps(q, pool, s, protected={"1"})
    assert result == [dict(added=4, removed=1, keep=[2, 3, 4])]
    assert plan("Rainfall?", [s], tmp_path)["swaps"][0]["keep"] == [1, 3, 4]
    redraft = prepare(plan("Rainfall?", [s], tmp_path), 1)
    assert redraft == dict(action="redraft", question="Rainfall?", selected=[pool[0], pool[2], pool[3]])
    assert not swaps(q, pool, s, protected={"0", "1"})
    assert not swaps(q, pool, s, protected=set(), incoming={"4", "5"})
    with pytest.raises(ValueError):
        swaps(q, pool, dict(s, keep=[3, 2, 1]), protected=set())


def test_target_is_not_a_replacement(tmp_path: Path) -> None:
    q = "日本語版Wikipediaによると、2020年の東京の人口と面積は？"
    assert source_host(q) == "ja.wikipedia.org"
    with pytest.raises(ValueError):
        source_host("日本語版Wikipediaの記事以外を使う")
    assert source_host("英語版Wikipediaの記事に基づき") == "en.wikipedia.org"
    with pytest.raises(ValueError):
        source_host("英語版Wikipediaと日本語版Wikipediaの記事")
    s = dict(
        action="continue",
        query=q,
        selected=[],
        documents=[],
        requirements=["人口", "面積"],
        missing=["人口"],
        candidate={},
        stop=False,
    )
    x = plan(q, [s], tmp_path, search=("人口", "東京", "東京 2020年 人口"))
    assert x["menu"][-1]["query"] == "site:ja.wikipedia.org 東京 2020年 人口"
    for term in ["東京 人口", "2020年 人口", "東京 2020年 面積", "site:en.wikipedia.org 東京 2020年 人口", q]:
        assert targeted(x["request"], "人口", "東京", term) is None
    assert targeted(x["request"], "面積", "東京", "東京 2020年 面積") is None
    assert targeted(x["request"], "人口", "東京", "東京 2020年 人口", anchors=("23区",)) is None


@pytest.mark.parametrize(
    ("a", "b", "ok"),
    [
        ("3分以上", "180秒以上", True),
        ("2kg未満", "2000g未満", True),
        ("1.5m以下", "150cm以下", True),
        ("1分30秒超", "90秒以上", False),
        ("10kg以下", "10g以下", False),
        ("20分以下", "20分", False),
        ("使わない", "使う", False),
        ("日本語版Wikipedia", "英語版Wikipedia", False),
        ("site:a.jp", "site:b.jp", False),
    ],
)
def test_replacement(a: str, b: str, ok: bool) -> None:
    assert replacement(a, b, probability=0.999, threshold=0.99) is ok
    assert not replacement(a, b, probability=0.8, threshold=0.99)
