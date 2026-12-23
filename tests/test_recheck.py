import pytest

from torenia.evaluation.refine.branch import Goal
from torenia.evaluation.refine.recheck.requirements import assess, requirement_gaps
from torenia.evaluation.refine.recheck.retarget import Residual, retarget
from torenia.evaluation.research.journal import Json, key


def draft(answer: str, passage: str) -> tuple[Json, list[Json]]:
    url = "https://example.org/x"
    src = dict(url=url, final=url, host="example.org", passages=[dict(text=passage)])
    entries = [dict(text=answer, sources=[src])]
    candidate = dict(
        accepted=True,
        verdict=dict(complete=True, claim1="支持"),
        claims=[dict(text=answer, citations=[1])],
        originals=dict(accepted=True, supported=[True], snapshot=key(entries)),
    )
    return dict(candidate=candidate, selected=[dict(urls=[url])], stop=True), entries


@pytest.mark.parametrize(
    ("q", "good", "bad", "source", "flag"),
    [
        ("開業年月は？", "２０２５年５月", "2025年", "2025年5月に開業", "date_precision"),
        ("何年何月何日？", "2021-03-02", "2021-03", "2021-03-02", "date_precision"),
        ("何月何日？", "5月2日", "2日", "5月2日", "date_precision"),
        ("正式な表記は？", "「Sea Salt」", "「Salted」", "Sea Salt", "unverified_quote"),
        ("所在区は？", "北市青葉区です。", "北市若葉区です。", "北市青葉区", "unverified_location"),
    ],
)
def test_precision(q: str, good: str, bad: str, source: str, flag: str) -> None:
    assert not requirement_gaps(q, draft(good, source)[1])
    assert requirement_gaps(q, draft(bad, source)[1]) == [flag]


def test_source_anchors() -> None:
    assert requirement_gaps("第7回の会期は？", draft("7月7日", "第17回 7月7日")[1]) == ["unverified_edition"]
    assert not requirement_gaps("第7回の会期は？", draft("7月7日", "第７回 7月7日")[1])
    q = "旧方式の締切は？"
    claim = "旧方式は4月9日"
    assert requirement_gaps(q, draft(claim, "新方式 旧方式 4月9日 4月20日")[1]) == ["column_alignment"]
    assert not requirement_gaps(q, draft(claim, "旧方式の締切は4月9日")[1])


def test_below_gate_does_not_bypass_either_review() -> None:
    t, e = draft("A", "A")
    t["stop"] = False
    assert not assess("記号は？", t, e)["accept"]
    assert assess("記号は？", t, e, try_draft=True)["accept"]
    t.update(delegated=True, reply=False)
    assert not assess("記号は？", t, e, try_draft=True)["accept"]
    t.update(delegated=False)
    t["candidate"]["verdict"]["complete"] = False
    assert not assess("記号は？", t, e, try_draft=True)["accept"]
    t["candidate"]["verdict"]["complete"] = True
    t["candidate"]["originals"]["supported"] = [False]
    assert not assess("記号は？", t, e, try_draft=True)["accept"]
    e[0]["text"] = "B"
    with pytest.raises(ValueError, match="ballot"):
        assess("記号は？", t, e)


def test_ballot_and_host_binding() -> None:
    t, e = draft("A", "A")
    assert not assess("日本語版Wikipediaによると記号は？", t, e)["accept"]
    t["selected"][0]["urls"] = ["https://other.example.org"]
    with pytest.raises(ValueError, match="sources"):
        assess("記号は？", t, e)
    t, e = draft("A", "")
    assert "unavailable" in assess("記号は？", t, e)["issues"]


def request() -> Json:
    q = "日本語版Wikipediaによると2020年の甲市と2021年の乙市の人口は？"
    return dict(
        request=dict(
            question=q,
            required_host="ja.wikipedia.org",
            reason="originals",
            past_queries=[q],
            failed=[dict(number=1, claim="乙市の人口は推定999万人")],
            missing_requirements=[],
            evidence=[],
        ),
        rereads=[dict(claim_number=1, original=dict(url="https://ja.wikipedia.org/x"))],
    )


GOALS = [Goal("甲市", "人口", ("2020年",)), Goal("乙市", "人口", ("2021年",))]


def test_failed_claim_is_not_a_source_of_terms() -> None:
    state = request()
    plan = retarget(state, "compare", GOALS, Residual())
    opts = plan["options"]
    assert plan["target"] == 2 and opts["query"] == "site:ja.wikipedia.org 乙市 人口 2021年"
    assert opts["actions"] == ["hold", "append", "search"] and opts["rule"] == "append"
    state["request"]["past_queries"].append(opts["query"])
    assert retarget(state, "compare", GOALS, Residual())["reason"] == "repeated"
    assert retarget(state, "compare", GOALS, Residual((1,)))["target"] == 1


def test_no_unscoped_or_conflicting_search() -> None:
    state = request()
    assert retarget(state, "compare", GOALS, Residual(conflict=True))["options"]["actions"] == ["hold"]
    assert retarget(state, "compare", GOALS, Residual(unclear=True))["target"] is None
    assert retarget(state, "compare", GOALS, Residual(), fixed_url="https://ja.wikipedia.org/x")["target"] is None
    state["request"]["failed"][0]["claim"] = "両市の人口が同じ"
    assert not retarget(state, "compare", GOALS, Residual())["options"]["query"]
    state["request"]["missing_requirements"] = ["甲市の人口"]
    assert retarget(state, "compare", GOALS, Residual())["target"] == 1
    state["request"]["reason"] = "source_mismatch"
    assert retarget(state, "compare", GOALS, Residual())["options"]["actions"] == ["hold"]


def test_protect_supported_side_and_refutation() -> None:
    d = dict(claims=[dict(text="乙市の人口"), dict(text="甲市の人口")], originals=dict(supported=[True, False]))
    assert retarget(request(), "compare", GOALS, Residual(), draft=d)["target"] == 1
    d["verdict"] = dict(claim2="反証")
    assert retarget(request(), "compare", GOALS, Residual(), draft=d)["options"]["actions"] == ["hold"]
    with pytest.raises(ValueError):
        retarget(request(), "compare", GOALS, Residual((3,)))
    with pytest.raises(ValueError):
        retarget(request(), "compare", [Goal("丙市", "人口")], Residual())
    with pytest.raises(ValueError):
        retarget(request(), "compare", GOALS[::-1], Residual())


def test_relative_order_does_not_cover_missing_quantity() -> None:
    d = dict(
        claims=[dict(text="乙市のほうが多い"), dict(text="乙市の人口は2万人")], originals=dict(supported=[True, False])
    )
    assert retarget(request(), "compare", GOALS, Residual(), draft=d)["target"] == 2


def test_check_both_dates_when_requested() -> None:
    q = "どちらが先？両方の開業年月は？"
    assert requirement_gaps(q, draft("甲は2000年5月、乙は2001年", "")[1]) == ["date_precision"]
    assert not requirement_gaps(q, draft("甲は2000年5月、乙は2001年7月", "")[1])
    assert not requirement_gaps(q, draft("いずれも2000年5月", "")[1])
