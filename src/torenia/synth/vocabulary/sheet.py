"""The tables as a Markdown sheet for the maintainer to read."""

from __future__ import annotations

from typing import Any

from .entities import domains_section, people_section, relations_section
from .language import dates_section, names_section, styles_section, wording_section
from .tables import digest, tables


def header(t: dict[str, Any]) -> list[str]:
    """The title, what the sheet is, and how it is approved."""
    lines = [
        "# 語彙表 / Vocabulary tables",
        "",
        "The Japanese words that `torenia.synth.settings` puts into the text of the data. The tables were written in"
        " code by a",
        "coding agent and are used only after the maintainer has read and approved them.",
        "The sheet is generated and lists Japanese words,",
        "so there is one version of it.",
        "",
        "`torenia.synth.settings` が学習データの文章に入れる語の一覧です。コーディングエージェントがコードに書いたもので、",
        "メンテナが確認して承認したものだけを使います。",
        "この一覧は `uv run torenia synth vocabulary --sheet docs/vocabulary.md` で作り直します。手では書き換えません。",
        "",
        f"- 表のハッシュ：`{digest()}`",
        "- 承認の手順：直したい語があれば `torenia.synth.settings` を直して一覧を作り直します。"
        "よければ `uv run torenia synth vocabulary --approve` を実行します。",
        "- 承認していない表では、`torenia.synth.evidence` は生成を始めません。",
        "",
    ]

    return lines


def sheet() -> str:
    """The sheet as Markdown (vocabulary.md)."""
    t = tables()
    sections = (
        header, domains_section, people_section, relations_section, names_section, styles_section,
        wording_section, dates_section,
    )  # fmt: skip

    return "\n".join(line for section in sections for line in section(t))
