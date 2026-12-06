"""The sections of the sheet about domains, attributes, people and relations."""

from __future__ import annotations

from typing import Any

from .cells import joined, spec_text


def domains_section(t: dict[str, Any]) -> list[str]:
    """The domains, their attributes, near misses and other names."""
    lines: list[str] = []
    lines += [
        "## 分野と属性",
        "",
        "「紛らわしい属性」は、質問の属性と取り違えやすいが別のものとして使います（根拠としては不十分）。",
        "「言い換え」は、質問の属性と同じ意味の別表記として使います（根拠として十分）。",
        "",
    ]
    for name, d in t["domains"].items():
        if name in t["default_domains"]:
            default = ""
        elif name == "制度":
            default = "（既定では使わない。dev専用の候補）"
        else:
            default = "（既定では使わない）"
        lines += [
            f"### {name}{default}",
            "",
            f"- 対象の種類：{'、'.join(d['types'])}",
            f"- 本文での指し方：{t['reference_words'][name]}",
            "",
            "| 属性 | 値 | 修飾語 | 紛らわしい属性 | 言い換え |",
            "|---|---|---|---|---|",
        ]
        for a in d["attributes"]:
            aliases = t["attribute_aliases"].get(a["name"], [])
            lines.append(
                f"| {a['name']} | {spec_text(a['kind'], a['spec'])} | {joined(a['qualifiers'])} | "
                f"{joined(a['near_misses'])} | {joined(aliases)} |"
            )
        lines.append("")

    return lines


def people_section(t: dict[str, Any]) -> list[str]:
    """The attributes whose value is a person, and the related entities."""
    lines: list[str] = []
    lines += [
        "## 人物の属性（`--people` を付けたときだけ使う）",
        "",
        "値が人物の属性です。「誰」を尋ねる質問を作るために、分野ごとに1つ足します。",
        "",
        "| 分野 | 属性 | 修飾語 | 紛らわしい属性 |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {d} | {a['name']} | {joined(a['qualifiers'])} | {joined(a['near_misses'])} |"
        for d, a in t["people"].items()
    ]
    lines += [
        "",
        f"- 人物の名：{'、'.join(t['given_names'])}（姓は地名と同じ部品から作る架空のもの。例：霞瀬恒一）",
        "",
        "## 関連する対象（`--near-misses` を付けたときだけ使う）",
        "",
        "尋ねられた対象と関係はあるが別の対象です。その対象についての事実は、尋ねられた対象の根拠としては不十分です。",
        "",
        "| 分野 | 名前の作り方（○○は尋ねられた対象の名前） |",
        "|---|---|",
    ]
    lines += [f"| {d} | {'、'.join(x.format(key='○○') for x in v)} |" for d, v in t["related"].items()]
    lines.append("")

    return lines


def relations_section(t: dict[str, Any]) -> list[str]:
    """Other names of qualifiers, and the relations of bridge questions."""
    lines: list[str] = []
    lines += ["## 修飾語の言い換え", "", "| 修飾語 | 同じ意味の別表記 |", "|---|---|"]
    lines += [f"| {q} | {'、'.join(v)} |" for q, v in t["qualifier_aliases"].items()]

    lines += [
        "",
        "## 橋渡し型の関係",
        "",
        "「Aの運営元の従業員数」のように、関係の先にある対象の属性を尋ねる質問に使います。",
        "「紛らわしい関係」は、質問の関係と取り違えやすいが別のものとして使います。",
        "",
        "| 分野 | 関係 | 先の分野 | 質問での指し方 | 先の対象の種類 | 紛らわしい関係 |",
        "|---|---|---|---|---|---|",
    ]
    for domain, relations in t["relations"].items():
        for name, target, refer, types, decoys in relations:
            lines.append(
                f"| {domain} | {name} | {target} | {refer.format(a='○○')} | "
                f"{'、'.join(types) if types else 'すべて'} | {'、'.join(decoys)} |"
            )

    return lines
