"""The sections of the sheet about names, styles, wording and dates."""

from __future__ import annotations

from typing import Any


def names_section(t: dict[str, Any]) -> list[str]:
    """The parts that fictional names are built from."""
    city = t["place_formats"]["city"].format(prefecture="○○", place="△△", town="□□")
    lines = [
        "",
        "## 名前の部品",
        "",
        f"- 地名の1文字目：{''.join(t['name_first'])}",
        f"- 地名の2文字目：{''.join(t['name_second'])}",
        f"- 使わない組み合わせ（実在の地名）：{'、'.join(t['real_places'])}",
        "- 県名：市名と同じ部品から作る架空の名前です。市名から決まるので、同じ市はいつも同じ県になります。"
        f"書き方は「{city}」。",
        f"- 町名：{'、'.join(t['towns'])}",
        f"- 会場名：{'、'.join(t['venues'])}",
        f"- 製品のシリーズ名：{'、'.join(t['series'])}",
        "",
    ]

    return lines


def styles_section(t: dict[str, Any]) -> list[str]:
    """The styles of snippets and articles, and the sites they appear on."""
    lines: list[str] = []
    lines += [
        "## 文体と掲載サイト",
        "",
        f"- 断片の文体：{'、'.join(t['styles'])}",
        f"- 長い記事の文体：{'、'.join(t['article_styles'])}",
        f"- 掲載サイト名（{{p}}は地名）：{'、'.join(t['sites'])}",
        f"- 掲載サイトのホスト名（{{r}}は地名の読み。上のサイト名と同じ順）：{'、'.join(t['hosts'])}",
        "  - 末尾の `.example` は予約された名前（RFC 2606）で、実在のサイトにはなりません。",
        f"- 地名の読み：{'、'.join(f'{k}={v}' for k, v in t['readings'].items())}",
        "",
    ]

    return lines


def wording_section(t: dict[str, Any]) -> list[str]:
    """How questions are worded, and the boilerplate lines of web pages."""
    lines: list[str] = []
    lines += [
        "## 質問の書き方（`--question-styles` を付けたときだけ使う）",
        "",
        "生成役への指示に添える文です。設定ごとに1つ選びます（かっこ内は選ぶ割合）。学習データの文章そのものには入りません。",
        "",
    ]
    lines += [f"- （{w:.0%}）{q}" for q, w in t["question_styles"]]
    lines += [
        f"- 比較の質問の半分に添える文：{t['compare_style']}",
        "",
        "## Webページの決まり文句（`torenia.synth.shape` が使う）",
        "",
        "実際の検索結果に混ざる、どの対象についても何も述べていない行です。断片の前後に、役割と無関係に足します。",
        "",
        f"- {'、'.join(t['boilerplate'])}",
        f"- 事典ふうの断片の出所：{t['encyclopedia_host']}",
        "",
    ]

    return lines


def dates_section(t: dict[str, Any]) -> list[str]:
    """Which near-miss dates lie before the asked date, and which after."""
    lines: list[str] = []
    lines += [
        "## 日付の前後関係",
        "",
        "紛らわしい日付の属性を、本来の日付より前か後に置くための分類です。",
        f"- 本来の日付より前に置く：{'、'.join(t['dates_before'])}",
        f"- 本来の日付より後に置く：{'、'.join(t['dates_after'])}",
        "",
    ]

    return lines
