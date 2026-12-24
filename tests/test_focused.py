"""Local HTML and model fixtures. No web client needed."""

from __future__ import annotations

import pytest

from torenia.evaluation.focused import extract_content, retrieve, shortlist
from torenia.evaluation.passages import extract
from torenia.evaluation.predict import Record
from torenia.evaluation.retrieval import Page


def page(body: str) -> Page:
    return Page("https://example.org/", "digest", extract_content(body))


def test_navigation_date_and_short_values() -> None:
    p = page("""<title>資料館</title><section><h2>沿革</h2>
    <div role="navigation"><div>開館年の嘘</div></div>
    <ul class="breadcrumbs"><li>誤り</li></ul>
    <p>開館時間 10:00～16:00</p>
    <p>開館日 <time datetime="2000-01-02T09:00:00">1月2日</time></p>
    <table><tr><th>面積</th><td>80 m<sup>2</sup></td></tr></table></section>""")
    assert len(p.blocks) == 3
    assert shortlist(p, "資料館の開館年")[0] == 1
    assert "2000-01-02" in p.blocks[1].text
    assert "2000" not in p.blocks[-1].heading
    assert shortlist(p, "資料館の面積（m²）")[0] == 2
    assert p.blocks[2].text == "面積 ｜ 80 m²"
    assert p.blocks[2].line == 6


def test_author_and_foreign_heading() -> None:
    p = page("<title>Paper XYZ</title><p>cs.CV</p><p>Authors: S. Lee and K. Kim</p>")
    assert shortlist(p, "論文「Paper XYZ」の筆頭著者名")[0] == 1
    assert not shortlist(p, "資料館の面積")
    assert not shortlist(page("<p>Read more</p>"), "Read more")
    assert extract("<p role='navigation'>文</p>") and not extract_content("<p role='navigation'>文</p>")


def test_shortlist_keeps_provenance_and_budget() -> None:
    p = page("<title>資料館</title>" + "".join(f"<p>資料館の開館年は{i}年です。</p>" for i in range(2001, 2007)))
    query = "資料館の開館年"
    seen = []

    def score(r: Record) -> float:
        seen.append(r)
        return float(r["id"] == "2")

    hits = retrieve([query], lambda _: [p], score)
    assert len(hits) == 1 and len(seen) == 3
    assert hits[0].block_index == 2 and hits[0].block is p.blocks[2]
    assert hits[0].digest == p.digest and hits[0].query == query
    assert not retrieve([query], lambda _: [], lambda r: pytest.fail())
    assert len(retrieve([query, query + "は"], lambda _: [p] * 4)) == 1
    with pytest.raises(ValueError):
        retrieve([query, query], lambda _: pytest.fail())
    with pytest.raises(ValueError):
        shortlist(p, query, 4)


def test_competing_sources_and_editions_remain_distinguishable() -> None:
    query = "青い本の初版の発売年"
    first = page("<title>青い本</title><p>再版の発売は2005年</p><p>初版の発売は1999年</p>")
    other = Page("https://other.example/", "other", extract_content("<p>青い本の初版の発売は1998年</p>"))
    assert set(shortlist(first, query)) == {0, 1}
    hits = retrieve(
        [query], lambda _: [first, other], lambda r: float("初版" in r["input"]["state"]["evidence"][0]["text"])
    )
    assert [(h.digest, h.block_index) for h in hits] == [("digest", 1), ("other", 0)]
