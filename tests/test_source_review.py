import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from torenia.evaluation import source_review as review
from torenia.evaluation.research.loop import Torenia


def test_enrichment(tmp_path: Path) -> None:
    url = "https://ja.wikipedia.org/test"
    question = "日本語版Wikipediaで設立年月を教えてください"
    doc = {"urls": [url], "text": "設立は1957年"}
    assert review.enrich(question, doc, tmp_path) == doc
    p = tmp_path / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    raw = "a" * 390 + "会社の設立年月は1957年6月" + "b" * 200
    page = dict(text=raw, url=url, sha256="hash")
    p.write_text(json.dumps(page))
    new = review.enrich(question, doc, tmp_path)
    x = new["excerpt"]
    assert x["text"] == raw[x["start"] : x["end"]]
    assert "1957年6月" in new["text"] and new["summary"] == doc["text"]
    p.write_text(json.dumps(dict(page, final="https://example.org/other")))
    assert review.enrich(question, doc, tmp_path) == doc
    p.write_text(json.dumps(dict(page, url="https://example.org/other")))
    with pytest.raises(ValueError, match="wrong source"):
        review.enrich(question, doc, tmp_path)


def test_follow_up() -> None:
    q = "site:example.org それぞれの開始年月"
    reason, query = review.follow_up(q, "2015年と2015年5月", 1)
    assert reason == "month" and query and query.startswith("site:example.org ")
    assert not review.date_gap(q, "2015年５月と2015年10月")
    assert not review.date_gap("開始年", "2015年")
    assert review.follow_up(q, "", 3) == ("incomplete", None)
    assert review.follow_up("実施年", "2016年度", 2)[0] == "fiscal"
    assert review.follow_up("実施年", "2017年", 1) == ("", None)
    assert review.follow_up("実施年", "2017年", 1, doubt=True)[0] == "doubt"
    with pytest.raises(ValueError):
        review.follow_up(q, "", 0)


def test_compare_even_if_both_decline(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Torenia(Mock(trace=[]), "", "model", 0)
    monkeypatch.setattr(model, "predict", Mock(return_value=[0.9, 0.1]))
    docs = [dict(source="a", title="b", text="evidence")]
    judge = Mock(return_value={"sufficient": False})
    draft = Mock(return_value=dict(accepted=True, claims=[dict(text="answer")]))
    monkeypatch.setattr(review, "call", judge)
    monkeypatch.setattr(review, "draft", draft)
    result = review.compare_stops(model, "q", docs)
    assert not result["provisional"] and not result["judge"]["sufficient"]
    assert result["answer"] == "answer"
    assert set(judge.call_args.args[2]) == {"question", "evidence"}
    draft.assert_called_once_with(model.journal, "q", docs, keyed=True)
    with pytest.raises(ValueError):
        review.compare_stops(model, "q", docs * 4)


def test_reserve_fresh() -> None:
    assert review.reserve_fresh([3, 2, 1], 3, 6, has_parts=False) == [3, 2, 4]
    assert review.reserve_fresh([3, 2, 1], 3, 6, has_parts=True) == [3, 2, 1]
    assert review.reserve_fresh([3, 2, 1], 3, 3, has_parts=False) == [3, 2, 1]
    assert review.reserve_fresh([1, 4, 3], 3, 6, has_parts=False) == [1, 4, 3]
    with pytest.raises(ValueError):
        review.reserve_fresh([0], 3, 6, has_parts=False)
