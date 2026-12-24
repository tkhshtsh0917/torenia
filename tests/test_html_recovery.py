import runpy
from dataclasses import replace
from pathlib import Path

import pytest

from torenia.evaluation.focused import extract_content, retrieve
from torenia.evaluation.html_recovery import extract, supplement
from torenia.evaluation.passages import Passage
from torenia.evaluation.retrieval import Hit, Page

PROSE = "この資料館は海沿いの地区で開館し、地域の歴史を伝える写真や資料を常設展示しています。"


def layout(data: str) -> str:
    return f"<title>地域史</title>\n<table><tr><td><table><tr><td>\n{data}\n</td></tr></table></td></tr></table>"


def test_standard_extraction_has_priority() -> None:
    html = "<p>公開情報</p>\n<form><main>別の情報</main></form>" + layout(f"<p>{PROSE}</p>")
    result = extract(html)
    assert result.method == "standard" and result.blocks == tuple(extract_content(html))
    assert result.blocks == (Passage("", "公開情報", "text", 1),)


def test_form_preserves_context_and_position() -> None:
    html = """<title>資料館</title>
<form>別の本文<h1>広告</h1><img alt="ロゴ">
<main><h2>沿革</h2>
<table><tr><th>面積</th><td>35 m<sup>2</sup></td></tr></table>
<p>開館 <time datetime="2001-10-01">10月1日</time></p>
</main>無関係な内容</form>"""
    assert not extract_content(html)
    x = extract(html)
    assert x.method == "form_main"
    assert x.blocks == (
        Passage("資料館 / 沿革", "面積 ｜ 35 m²", "row", 4),
        Passage("資料館 / 沿革", "開館 [2001-10-01] 10月1日", "text", 5),
    )
    page = Page("https://museum.example/history", "doc", x.blocks)
    (hit,) = retrieve(["資料館の面積（m²）"], lambda _: [page])
    assert (hit.block_index, hit.block.line, hit.digest, hit.rank) == (0, 4, "doc", 1)


@pytest.mark.parametrize(
    "blocked",
    [
        '<input type="hidden" value="値">',
        "<button>値</button>",
        "<label>値</label>",
        "<script>値</script>",
        "<nav><div>値</div></nav>",
        '<div class="toc">値</div>',
        '<p role="navigation">値</p>',
        "<div hidden><div>値</div></div>",
        '<div aria-hidden="TRUE">値</div>',
        '<div style="COLOR:red; display: none !important">値</div>',
        "<section inert>値</section>",
        "<footer>値</footer>",
        "<template>値</template>",
        "<svg><title>値</title></svg>",
    ],
)
def test_controls_hidden_content_and_chrome(blocked: str) -> None:
    result = extract(f"<form><main>{blocked}<p>残す</p></main></form>")
    assert result.blocks == (Passage("", "残す", "text", 1),)


@pytest.mark.parametrize(
    "html",
    [
        "",
        "<form><p>検索条件</p></form>",
        "<form><main>本文</main>",
        "<form><main>本文</form>",
        "<form><main>本文</main><main>別</main></form>",
        "<form><form><main>本文</main></form></form>",
        "<form hidden><main>本文</main></form>",
        "<form><main hidden>本文</main></form>",
        "<form><main><table><tr><td>値</td></tr></main></form>",
        layout("12"),
        layout("<p>短い値</p>"),
        layout(f"<p hidden>{PROSE}</p>"),
        layout(f"<p>{PROSE}"),
        layout(f"<p>{PROSE}</p>").replace("</td>", "", 1),
        layout(f"<p>{PROSE}</p>").replace("<td>", "<th>", 1),
        layout(f"<p>{PROSE}</p>").replace("<table>", '<table role="navigation">', 1),
        layout("<p>" + "あ" * 481 + "</p>"),
    ],
)
def test_unsupported_or_incomplete_shapes_stay_empty(html: str) -> None:
    assert extract(html).method == "empty"


def test_layout_only_complete_paragraphs_and_no_header_guessing() -> None:
    body = layout(f"合計<p>{PROSE}</p>単位<p>23</p>")
    result = extract(body)
    assert result.method == "layout_prose"
    assert result.blocks == (Passage("地域史", PROSE, "text", 3),)


def test_empty_records_observations_only() -> None:
    assert extract("<script>run()</script>").observations == ("script",)
    assert "form" in extract("<form>入力</form>").observations
    assert "nested_table" in extract(layout("数字")).observations
    assert "rejected_structure" in extract("<form><main>本文</form>").observations


def test_supplement_keeps_originals_and_deduplicates_by_evidence() -> None:
    hit = Hit("https://a.example/1", "origin", Passage("表題", "値", "text", 2), "A", 1, 0)
    other = replace(hit, url="https://b.example/1")
    duplicate = replace(hit, url="https://a.example/2", digest="another", query="B", rank=2)
    different = replace(hit, block=replace(hit.block, heading="別"))
    more = [replace(hit, block=replace(hit.block, text=str(i))) for i in range(5)]
    original = [hit]
    result = supplement(original, [duplicate, other, other, different, *more])
    assert result == [hit, other, different, *more[:2]] and result[0] is hit and original == [hit]
    assert supplement(result, more) == result
    assert supplement([], more) == more
    with pytest.raises(ValueError, match="five"):
        supplement([*more, hit], [])


@pytest.mark.parametrize(
    "field",
    [
        "<input>",
        '<input type="email">',
        "<textarea>値</textarea>",
        "<select><option>値</option></select>",
        "<div contenteditable>値</div>",
    ],
)
def test_editable_main_is_not_a_static_article(field: str) -> None:
    result = extract(f"<form><main><p>連絡先</p><label>入力</label>{field}</main></form>")
    assert not result.blocks and "editable" in result.observations


@pytest.mark.parametrize("field", ['<input name="email">', "<textarea></textarea>", "<select></select>"])
def test_labels_wrapping_form_fields_prevent_recovery(field: str) -> None:
    html = f"<form><main><p>お問い合わせ</p><label>入力{field}</label></main></form>"
    result = extract(html)
    assert result.method == "empty" and "editable" in result.observations


def test_local_example_recovers_the_second_library() -> None:
    demo = runpy.run_path(str(Path(__file__).parents[1] / "examples/recover_passages.py"))
    result = demo["recover_passages"]()
    assert (result["before"], result["after"]) == (1, 2)
    assert [(p["method"], p["line"], p["text"]) for p in result["passages"]] == [
        ("standard", 1, "青谷図書館は1987年に開館した。"),
        ("form_main", 2, "白浜図書館は1997年に開館した。"),
    ]
