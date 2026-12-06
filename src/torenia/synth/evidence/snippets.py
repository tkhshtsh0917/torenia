"""Checks of the written snippets: each states its facts and nothing that changes the label."""

from __future__ import annotations

from typing import Any

from torenia.synth.settings import Setting

from .facts_check import own_facts
from .prompt import keys_of
from .question import check_article_titles, check_question
from .shapes import Entry, Issue, Output
from .shown import shown
from .text import norm
from .whole_check import chain, form, manner, nothing_else


def check_snippet(setting: Setting, out: Output, s: dict[str, Any]) -> list[Issue]:
    """One snippet or paragraph states its own facts as assigned, and nothing from the other facts."""
    issues: list[Issue] = []
    p = shown(setting, out, s, issues)
    main = setting["requirements"][0]["key"]

    if s.get("part") == "lead" and norm(main) not in p.text:
        issues.append((s["id"], "missing entity", main))

    return issues + own_facts(setting, p) + form(p) + nothing_else(setting, p) + chain(setting, p) + manner(out, p)


def check(setting: Setting, out: Output) -> list[Issue]:
    """Return issues as (where, kind, detail); empty means the text states exactly what was assigned."""
    issues = check_question(setting, out) + check_article_titles(setting, out)
    for s in setting["snippets"]:
        issues += check_snippet(setting, out, s)

    return issues


def real_issues(entry: Entry) -> list[Issue]:
    """The issues that fail a setting, without the notes."""
    return [i for i in entry["issues"] if not i[1].startswith("note")]


def failing(entry: Entry, setting: Setting) -> list[str]:
    """Keys to ask for again: everything if the output did not parse, else keys with a real issue."""
    if "output" not in entry:
        return keys_of(setting)
    if "twin_of" in setting:
        unasked = "question" not in entry["output"]
        return ["question"] if unasked or any(where == "question" for where, _, _ in real_issues(entry)) else []

    return sorted({where for where, _, _ in real_issues(entry)}, key=keys_of(setting).index)
