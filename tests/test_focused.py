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


@pytest.mark.parametrize("root", ["html", "body"])
@pytest.mark.parametrize("attr", ['class="vector-feature-toc-pinned-clientpref-1"', 'id="vector-toc-available"'])
def test_root_navigation_flags_preserve_article(root: str, attr: str) -> None:
    body = """<title>資料館</title>
    <div class="toc"><div>誤った目次</div></div>
    <section role="navigation"><p>メニュー</p></section>
    <h2>沿革</h2>
    <p>開館日 <time datetime="2000-01-02">1月2日</time></p>
    <table><tr><th>面積</th><td>80 m<sup>2</sup></td></tr></table>"""
    reference = page(f"<{root}>{body}</{root}>")
    candidate = page(f"<{root} {attr}>{body}</{root}>")
    assert candidate == reference
    assert len(candidate.blocks) == 2
    assert candidate.blocks[0].line == 5 and "2000-01-02" in candidate.blocks[0].text
    assert candidate.blocks[1].line == 6 and "沿革" in candidate.blocks[1].heading
    (hit,) = retrieve(["資料館の面積（m²）"], lambda _: [candidate])
    assert hit.block_index == 1 and hit.block.text == "面積 ｜ 80 m²"
    assert hit.url == candidate.url and hit.digest == candidate.digest


@pytest.mark.parametrize("tag", ["div", "section", "aside"])
def test_navigation_class_still_hidden_below_root(tag: str) -> None:
    assert not extract_content(f'<{tag} id="toc"><p>目次</p></{tag}>')


def test_explicit_role_still_filtered_on_root() -> None:
    assert not extract_content('<body class="vector-toc-available" role="navigation"><p>メニュー</p></body>')
