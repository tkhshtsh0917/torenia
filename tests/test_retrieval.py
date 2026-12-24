"""Regression checks on local fixtures, including negative and partial results."""

import pytest

from torenia.evaluation.passages import extract
from torenia.evaluation.retrieval import Page, retrieve, select


def test_preserve_units_labels_and_scopes() -> None:
    html = """<title>記録</title><nav>広告</nav><h2>面積</h2>
    <p>12 km<sup>2</sup><sup class="reference">[7]</sup> と CO<sub>2</sub></p>
    <table><caption>発売</caption><tr><th>国</th><th>年</th></tr>
    <tr><td rowspan="2"><img alt="日本の旗"></td><td>2000</td></tr>
    <tr><td>2001<br>再販</td></tr></table>
    <h2>別項</h2><dl><dt>担当</dt><dd>会社A</dd></dl>
    <script>無視</script>"""
    prose, first, second, end = extract(html)
    assert prose.text == "12 km² と CO₂" and prose.heading == "記録 / 面積"
    assert first.kind == "row" and first.heading == "記録 / 面積 / 発売"
    assert first.text == "国＝【日本の旗】 ｜ 年＝2000"
    assert second.text == "国＝【日本の旗】 ｜ 年＝2001 ｜ 再販"
    assert end.heading == "記録 / 別項 / 担当" and end.text == "会社A"


def test_table_boundaries() -> None:
    html = (
        """<table><tr><th colspan="2">日本</th></tr>
    <tr><th>発売日<td>4月<table><tr><td>内表</td></tr></table></tr>
    <tr><th>発売日</th><td>"""
        + "3" * 480
        + "</td></tr></table><p>本文</p>"
    )
    row, prose = extract(html)
    assert row.text == "発売日 ｜ 4月" and row.heading == "日本"
    assert prose.text == "本文" and not prose.heading


def page(s: str) -> Page:
    return Page("https://example.org/", "hash", extract(s))


def test_interleave_deduplicate_and_keep_two_blocks_from_one_url() -> None:
    both = page("<p>面積は1</p><p>人口は2</p>")
    seen = []

    def search(q: str) -> list[Page]:
        seen.append(q)
        return [both, page("<p>人口と面積</p>"), page(f"<p>{q}の補足</p>"), page(f"<p>{q}の次</p>")]

    pool = retrieve(["面積", "人口"], search)
    assert seen == ["面積", "人口"]
    assert [h.block.text for h in pool] == ["面積は1", "人口は2", "人口と面積", "面積の補足", "人口の補足"]
    assert [h.rank for h in pool] == [1, 1, 2, 3, 3]
    assert not retrieve(["開業"], lambda q: [both])
    assert not select([], seen, lambda r: pytest.fail()).positions
    with pytest.raises(ValueError):
        retrieve(["人口", "人口"], search)


def test_scores_do_not_expose_search_metadata() -> None:
    qs = ["東京", "大阪"]
    pool = retrieve(qs, lambda q: [page(f"<p>東京と大阪 {i}</p>") for i in range(3)])
    scores = iter([0.8, 0.6, 0.2, 0.9, 0.1, 0.7])
    assert select(pool, qs, lambda r: next(scores)).positions == [0, 2]
    assert select(pool, qs, lambda r: 0.5).positions == [0, 1]
    assert select(pool[:1], qs, lambda r: 0.5).positions == [0]
    assert (
        select(pool, qs, lambda r: float("個別" in r["input"]["instructions"]), subquery=True).scores == [[1] * 3] * 2
    )
    assert pool[0].evidence() == dict(source="example.org", title="", text="東京と大阪 0")
    with pytest.raises(ValueError):
        select(pool, qs, lambda r: float("nan"))


def test_multilevel_heading_and_rowspan() -> None:
    (block,) = extract("""<table><tr><th rowspan="2">区</th><th colspan="2">2010年</th><th colspan="2">2011年</th></tr>
    <tr><th>人口</th><th>世帯</th><th>人口</th><th>世帯</th></tr>
    <tr><th>北</th><td>300</td><td>100</td><td>600</td><td>200</td></tr></table>""")
    assert (
        block.text == "区＝北 ｜ 2010年 / 人口＝300 ｜ 2010年 / 世帯＝100 ｜ 2011年 / 人口＝600 ｜ 2011年 / 世帯＝200"
    )


def test_attribute_in_heading_or_row() -> None:
    p = page("<h2>東京の人口</h2><p>10万人</p>")
    assert retrieve(["東京の人口"], lambda q: [p])[0].block.text == "10万人"
    q = "東京の人口を教えてください。"
    p = page(f"<p>{q}</p><p>東京の人口は10万人。</p>")
    assert retrieve([q], lambda q: [p])[0].block.text == "東京の人口は10万人。"
    p = page("<title>製品A</title><p>製品Aの発売日を発表</p><table><tr><th>発売日</th><td>3月1日</td></tr></table>")
    assert retrieve(["製品Aの発売日"], lambda q: [p])[0].block.kind == "row"


def test_no_stale_heading_or_false_binding() -> None:
    blocks = extract("""<h1>会社</h1><section><h2>旧社屋</h2><p>東京</p></section><p>大阪</p>
    <table><tr><th>所在地</th><th>設立</th></tr>
    <tr><td colspan="2">2023年移転</td></tr></table>""")
    assert [(b.heading, b.text) for b in blocks] == [("会社 / 旧社屋", "東京"), ("会社", "大阪")]
