"""Pre-retrieval choices and literal, scoped residual queries."""

import pytest

from torenia.evaluation.refine.branch import Goal, choose, dispatch, menu, sealed
from torenia.evaluation.research.journal import Json


def test_scope_is_bound_before_query() -> None:
    q = "日本語版Wikipediaによると2020年の甲市と2021年の乙市の人口は？"
    goal = Goal("甲市", "人口", ("2020年",))
    assert goal.query(q, []) == "site:ja.wikipedia.org 甲市 人口 2020年"
    assert goal.query(q, ["site:ja.wikipedia.org 甲市 人口 2020年"]) is None
    for bad in [
        "甲市 人口",
        "乙市 人口 2020年",
        "甲市 人口 2021年",
        "甲市 人口 2020年 25万人",
        "site:x.test 甲市 人口 2020年",
    ]:
        assert goal.query(q, [], proposal=bad) is None
    assert Goal("未確認の答え", "人口").query(q, []) is None


@pytest.mark.parametrize(
    ("bound", "valid", "invalid"),
    [
        ("90秒以上", "90秒以上", "90秒超"),
        ("3分以下", "180秒以下", "180秒未満"),
        ("2kg未満", "2000g未満", "2000g以下"),
        ("初版", "初版", "改訂版"),
        ("含まない", "含まない", "含む"),
        ("10cm", "100mm", "10mm"),
    ],
)
def test_qualifiers(bound: str, valid: str, invalid: str) -> None:
    q = f"候補Aの条件は{bound}"
    g = Goal("候補A", "条件", (bound,))
    assert g.query(q, [], proposal=f"条件 候補A {valid}")
    assert not g.query(q, [], proposal=f"条件 候補A {invalid}")


def options() -> Json:
    req = dict(
        question="甲の重さは？",
        required_host=None,
        failed=[dict(number=1)],
        reason="originals",
        past_queries=["甲の重さは？"],
        missing_requirements=[],
        evidence=[],
    )
    return dict(request=req, rereads=[dict(claim_number=1, original=dict(url="https://x.test"))])


def test_common_menu_and_integrity() -> None:
    data = options()
    goal = Goal("甲", "重さ")
    opts = menu(data, "single", [goal])
    assert opts["actions"] == ["hold", "append", "search"] and opts["rule"] == "append"

    def prefer(item: Json) -> list[float]:
        assert "rule" not in item["state"]
        return [float("再検索" in x["description"]) for x in item["options"]]

    model = choose(opts, prefer, salt="trial")
    assert model["action"] == "search" and model["reason"] == "agreed"
    assert model["votes"][0]["order"] == model["votes"][1]["order"][::-1]
    other = choose(opts, lambda x: [1.0, 0.0, 0.0], salt="trial")
    assert other["action"] == "append" and other["reason"] == "order"
    assert choose(opts, lambda x: None, salt="trial")["reason"] == "length"
    assert choose(opts, lambda x: [0.5, 0.5, 0], salt="trial")["reason"] == "tie"
    with pytest.raises(ValueError):
        choose(opts, lambda x: [0.0, 1.0], salt="trial")
    p = sealed(opts, dict(half=model, untrained=other))
    assert set(dispatch(p, lambda action: dict(action=action))) == set(opts["actions"])
    p["options"]["query"] = "edited"
    with pytest.raises(ValueError):
        dispatch(p, lambda action: {})


def test_constraints_and_missing() -> None:
    d = options()
    g = [Goal("甲", "重さ")]
    assert menu(d, "single", g, conflict=True)["actions"] == ["hold"]
    assert menu(d, "single", g, fixed_url="https://other.test")["actions"] == ["hold"]
    d["request"]["missing_requirements"] = ["another"]
    assert menu(d, "multi", g)["rule"] == "search"
    d["request"]["failed"].append(dict(number=2))
    assert menu(d, "unresolved", g)["actions"] == ["hold"]
    assert menu(d, "multi", g)["actions"] == ["hold", "search"]


def test_title_suffix_does_not_merge_with_duration() -> None:
    g = Goal("作品part1", "分秒")
    assert g.query("作品part1の分秒は？", [], proposal="分秒 作品part1")
    assert not g.query("作品part1の分秒は？", [], proposal="分秒 作品part1 90秒")
