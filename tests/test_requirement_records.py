"""Per-requirement records ask the requirement of their own setting, and their target is what the shown facts say.

Settings with twins, comparisons and one-snippet answers go through states, accept (the command, with verifiers that
confirm every label) and records with every requirement asked. Each record is checked against its setting alone:
the instruction names that setting's requirement, and the target is true exactly when a shown fact of that
requirement supports or corrects it and no conflict of it is left uncorrected. Also: a conflict moved to the other
entity of a comparison names that entity's requirement, and accept refuses a verifier run with missing answers.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from test_pipeline import read_jsonl, run, write_jsonl

Row = dict[str, Any]
VARIANTS: dict[str, list[Row]] = {}


def drawn_settings() -> list[Row]:
    """Settings of every question kind, with twins (`mirror`) and one-snippet answers (`direct`, comparisons)."""
    from torenia.synth import settings as draw_settings
    from torenia.synth import states as build_states
    from torenia.synth import twins as twin_settings

    drawn = [
        draw_settings.make(
            i, "req", draw_settings.CLASSIC, bridge=0.3, comparison=0.4, near=True, direct=True, mirror=True
        )
        for i in range(160)
    ]
    return [s for d in drawn for s in twin_settings.twinned(d) if not build_states.same_year(d)]


def generations_of(settings: list[Row]) -> dict[str, Row]:
    """Made-up texts (tests/selfcheck.py); a twin shows its setting's snippets under its own question."""
    import selfcheck

    out: dict[str, Row] = {}
    for s in settings:
        text = selfcheck.write(s)
        if "twin_of" in s:
            text = dict(out[s["twin_of"]]["output"], question=text["question"])
        out[s["id"]] = dict(id=s["id"], seed=0, output=text, issues=[])

    return out


def accepted_rows(tmp_path: Path, settings: list[Row]) -> list[Row]:
    """The states of the settings, accepted by `torenia.synth.accept` with two verifiers that agree with every label."""
    from torenia.synth import states as build_states
    from torenia.synth.states.cli import write_flat

    manifest = dict(model="m", revision="r", prompt_version="p", prompt_sha256="h")
    states = build_states.build(settings, generations_of(settings), manifest, policy="pairs")
    write_jsonl(tmp_path / "settings.jsonl", settings)
    write_jsonl(tmp_path / "states.jsonl", states)
    write_flat(states, tmp_path / "states.verifier.jsonl")

    flat = read_jsonl(tmp_path / "states.verifier.jsonl")
    digest = hashlib.sha256((tmp_path / "states.verifier.jsonl").read_bytes()).hexdigest()
    verifiers = []
    for name in ("v1", "v2"):
        (tmp_path / name).mkdir()
        meta = dict(data=digest, model=name, revision="r", runner="t")
        (tmp_path / name / "manifest.json").write_text(json.dumps(meta))
        write_jsonl(
            tmp_path / name / "predictions.jsonl", [dict(id=r["id"], prediction=dict(label=r["label"])) for r in flat]
        )
        verifiers += ["--verifier", tmp_path / name]

    run("-m", "torenia.synth.accept", "--states", tmp_path / "states.jsonl", *verifiers, "--settings",
        tmp_path / "settings.jsonl", "--split", "train", "--output", tmp_path / "rows.jsonl")  # fmt: skip
    return read_jsonl(tmp_path / "rows.jsonl")


def expected(row: Row, setting: Row, requirement: str) -> bool:
    """From the setting alone: is the requirement answered by its own facts among the pieces the row shows?"""
    facts = {f["id"]: f for f in setting["facts"]}
    carried = {s["id"]: s["facts"] for s in setting["snippets"]}
    pieces = [p["id"] for e in row["evidence"] for p in e.get("parts", [e])]
    roles = {facts[f]["role"] for p in pieces for f in carried[p] if facts[f].get("requirement") == requirement}

    return bool(roles & {"support", "correction"}) and not ("conflict" in roles and "correction" not in roles)


def test_each_record_asks_its_own_setting_and_is_answered_by_the_shown_facts(tmp_path: Path) -> None:
    from torenia import records as build_records

    asked = dict(id="v", polarity="direct", instructions="足りる？", criteria={"false": "いいえ", "true": "はい"})
    variants = {"sufficient": [asked], "requirement": [dict(asked, instructions=f"{build_records.PLACEHOLDER}は？")]}
    settings = drawn_settings()
    by_id = {s["id"]: s for s in settings}
    rows = accepted_rows(tmp_path, settings)

    twins = whole_without_question = 0
    for row in rows:
        setting = by_id[row["id"].rsplit(":", 1)[0]]
        assert row["requirements"] == setting["requirements"], row["id"]
        made = build_records.to_records(row, variants, "all")[1:]
        whole_without_question += any(r in ("direct", "comparison") for r in row["roles"].values()) and not made

        for record in made:
            requirement = next(r for r in setting["requirements"] if r["id"] == record["id"].split("#")[1])
            phrase = (
                requirement.get("phrase")
                or f"{requirement['entity']}の{requirement['qualifier']}{requirement['attribute']}"
            )
            assert record["input"]["instructions"] == f"{phrase}は？", record["id"]
            assert (record["target"]["probabilities"][1] == 1.0) == expected(row, setting, requirement["id"]), record[
                "id"
            ]
            twins += "twin_of" in setting

    assert twins > 50 and whole_without_question > 5  # the cases this test is about did occur


def test_a_conflict_moved_to_the_other_entity_names_its_requirement() -> None:
    from torenia.synth import settings as draw_settings

    moved = 0
    for s in (draw_settings.make(i, "edge", draw_settings.CLASSIC, comparison=1.0) for i in range(1500)):
        keys = {r["id"]: r["key"] for r in s["requirements"]}
        for f in s["facts"]:
            if f["role"] in ("conflict", "correction"):
                assert f["key"] == keys[f["requirement"]], (s["id"], f)
                moved += s["kind"] == "compare" and f["requirement"] != s["requirements"][0]["id"]

    assert moved > 0


def test_accept_refuses_a_verifier_run_with_missing_answers(tmp_path: Path) -> None:
    from torenia.synth.accept import load_verifier

    (tmp_path / "manifest.json").write_text(json.dumps(dict(data="d", model="v", revision="r", runner="t")))
    write_jsonl(tmp_path / "predictions.jsonl", [dict(id="a", prediction=dict(label="sufficient"))])
    assert load_verifier(tmp_path, "d", {"a"})[1].keys() == {"a"}
    with pytest.raises(ValueError, match="no answer for 1 of 2"):
        load_verifier(tmp_path, "d", {"a", "b"})
