"""The states of every setting, with their evidence, labels and provenance."""

from __future__ import annotations

import random
from typing import Any

from torenia.synth.settings import Setting

from .kinds import states
from .labels import expected_label, label_of, roles, supported
from .pairs import paired
from .shapes import SCHEMA, Item, Role, Row


def build(
    settings: list[Setting], generations: dict[str, dict[str, Any]], manifest: dict[str, Any], policy: str = "kinds"
) -> list[Row]:
    """The states of every setting that has a generation, with their labels and provenance.

    `policy` is "kinds" (a state per kind of contrast) or "pairs" (pairs of states that differ in one piece).
    """
    make = {"kinds": states, "pairs": paired}[policy]
    gen_meta = {k: manifest[k] for k in ("model", "revision", "prompt_version", "prompt_sha256")}
    rows: list[Row] = []
    for setting in settings:
        record = generations.get(setting["id"])
        if record is not None:
            rows += setting_states(setting, record, gen_meta, make)

    return rows


def setting_states(setting: Setting, record: dict[str, Any], gen_meta: dict[str, Any], make: Any) -> list[Row]:
    """The states of one setting, each with the label its shown pieces give.

    Raises:
        ValueError: if a state of a pair or square does not have the label its kind says.
    """
    rng = random.Random(f"{setting['seed']}|contrast")
    role = roles(setting)
    rows = []
    for kind, items in make(setting, record, rng):
        shown: list[Item] = list(items)
        if not kind.startswith(("pair_", "square_")):  # a pair keeps its own order: the shared pieces stay in place
            rng.shuffle(shown)

        # The snippets and paragraphs behind the shown items; the label is read from them.
        parts = [p for item in shown for p in (item[1] if isinstance(item, tuple) else [item])]
        label = label_of(setting, parts, role)
        if kind.startswith(("pair_", "square_")) and label != expected_label(kind):
            raise ValueError(f"{setting['id']}:{kind} is {label}")

        evidence = shown_evidence(setting, record.get("output", {}), shown)
        rows.append(state_row(setting, record, gen_meta, (kind, label, evidence, parts), role))

    return rows


def shown_evidence(setting: Setting, out: dict[str, Any], shown: list[Item]) -> list[dict[str, Any]]:
    """The written pieces of a state. An article: its paragraphs in order, joined into one text; `parts`
    keeps them apart."""
    site = {s["id"]: s.get("site") for s in setting["snippets"]}
    site |= {d["id"]: d["site"] for d in setting.get("documents", [])}
    evidence = []

    for item in shown:
        if isinstance(item, tuple):
            article_id, paragraphs = item
            evidence.append(
                dict(
                    id=article_id,
                    site=site[article_id],
                    title=out[article_id]["title"],
                    text="\n".join(out[p]["text"] for p in paragraphs),
                    parts=[dict(id=p, text=out[p]["text"]) for p in paragraphs],
                )
            )
        else:
            evidence.append(dict(id=item, site=site[item], **out[item]))

    return evidence


def state_row(
    setting: Setting,
    record: dict[str, Any],
    gen_meta: dict[str, Any],
    state: tuple[str, str, list[dict[str, Any]], list[str]],
    role: dict[str, Role],
) -> Row:
    """One state as a row: its kind, label, evidence and the roles of the pieces it shows."""
    kind, label, evidence, parts = state
    row: Row = dict(
        schema=SCHEMA,
        id=f"{setting['id']}:{kind}",
        group=setting.get("twin_of", setting["id"]),  # a twin shares the snippets of its setting
        domain=setting["domain"],
        question_kind=setting["kind"],
        kind=kind,
        label=label,
        question=record.get("output", {})["question"],
        evidence=evidence,
        roles={s: role[s][0] for s in parts},
        provenance=dict(
            setting_seed=setting["seed"],
            generator=gen_meta | {"seed": record["seed"]},
            label_rule="support for every requirement; conflict makes it ambiguous",
        ),
    )
    if "question_style" in setting:
        row["question_style"] = setting["question_style"]  # for reports by how the question is worded
    if setting["schema"] != "torenia-setting-v1":
        # Later settings also carry the per-requirement answer, for requirement questions.
        row["form"] = setting.get("form", "snippets")
        row["supported"] = supported(setting, parts, role)

    return row
