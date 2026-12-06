"""CPU checks of the pipeline. Run before spending GPU time: `uv run pytest`."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args: object) -> str:
    """Run a script of the repository and return what it printed."""
    command = [sys.executable, *map(str, args)]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    return subprocess.run(command, cwd=ROOT, env=env, check=True, capture_output=True, text=True).stdout


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_selfcheck() -> None:
    """Every form of setting can be written, labels agree per requirement, and label-changing mistakes are caught."""
    import selfcheck

    selfcheck.main()


@pytest.mark.parametrize(
    "domains, expected",
    [
        ((), "b274ed7b67031b3bb398218e056452c143b69c4b9e01c176bef4082c33978a02"),
        (
            ("施設", "交通", "製品", "組織", "イベント"),
            "132eed90486af12ed7c1e12d27c84ec0ef140cada62074180ef17a4d46f6415e",
        ),
    ],
)
def test_classic_settings_unchanged(tmp_path: Path, domains: tuple[str, ...], expected: str) -> None:
    """Settings of the classic forms are pinned: a change to the code or to the vocabulary tables shows here.

    Update the values only together with a deliberate change of the code or of the tables.
    """
    out = tmp_path / "settings.jsonl"
    selected = ["--domains", *domains] if domains else []

    run("-m", "torenia.synth.settings", "--seed", "regression", "--count", 300, "--output", out, *selected)

    assert sha256(out) == expected


def test_vocabulary_sheet_is_current_and_approved() -> None:
    """The sheet in docs/ is the one the tables give, and the tables are the ones the maintainer approved."""
    from torenia.synth import vocabulary

    assert (ROOT / "docs" / "vocabulary.md").read_text(encoding="utf-8") == vocabulary.sheet()
    assert vocabulary.approved()


def rows_of_every_kind() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """States with one state per contrast kind, from settings of every form, and the same states as rows."""
    import selfcheck
    from torenia.synth import accept, settings, states

    made = [settings.make(i, "kinds", settings.CLASSIC, bridge=0.3, document=0.3) for i in range(90)]
    by_id = {s["id"]: s for s in made}
    generations = {s["id"]: dict(id=s["id"], seed=0, output=selfcheck.write(s), issues=[]) for s in made}
    manifest = dict(model="m", revision="r", prompt_version="p", prompt_sha256="h")
    built = states.build(made, generations, manifest)

    rows = []
    for state in built:
        row = dict(state, schema="torenia-row-v1", split="dev", target=float(state["label"] == "sufficient"))
        row["requirements"] = by_id[state["group"]]["requirements"]
        row["evidence"] = accept.with_facts(state, by_id[state["group"]])
        rows.append(row)

    return built, rows


def digest(rows: list[dict[str, Any]]) -> str:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return hashlib.sha256(text.encode()).hexdigest()


def test_states_of_every_kind_are_pinned() -> None:
    """One state per contrast kind, for classic, bridge and article settings: the states are pinned.

    Update the value only together with a deliberate change of the settings or of the states.
    """
    built, _ = rows_of_every_kind()

    assert len(built) == 810 and len({r["kind"] for r in built}) == 41
    # An article is shown as one piece of evidence that lists the paragraphs it is made of.
    assert sum("parts" in e for r in built for e in r["evidence"]) == 162
    assert digest(built) == "f3e573b173ca979da5844f3029dcc3919121844e2cb3990a2f0813d9aa058376"


def test_fixed_text_records_are_pinned() -> None:
    """The conversion with the fixed instruction texts, used for parity checks, is unchanged."""
    from torenia import records

    _, rows = rows_of_every_kind()

    assert digest([records.to_record(r) for r in rows]) == (
        "abd04a51c1f0dfe0fb3814da89f20ec0556329c26796c04526dbc69f3bd25837"
    )


def test_requirement_records_agree_with_labels() -> None:
    """Per-requirement answers never contradict the row's label, and a reversed variant flips the target."""
    from torenia import records

    criteria = {"false": "f", "true": "t"}
    variants = {
        "sufficient": [dict(id="a", question="sufficient", polarity="reversed", instructions="x", criteria=criteria)],
        "requirement": [dict(id="b", question="requirement", instructions="{requirement}", criteria=criteria)],
    }

    _, rows = rows_of_every_kind()
    for row in rows:
        main, *per = records.to_records(row, variants, requirements="all")
        asked = [r for r in row["requirements"] if not r.get("via")]  # the end of a bridge is the whole question

        assert main["target"]["probabilities"][1] == 1 - row["target"]
        assert len(per) == len(asked)
        if row["target"] == 1.0:
            assert all(r["target"]["probabilities"][1] == 1.0 for r in per)


def test_calibration_report_by_search_source(tmp_path: Path) -> None:
    """The command fits one temperature, and checks each search source with a fit that left it out."""
    rng = random.Random(0)
    records, predictions = [], []
    for i in range(120):
        sufficient = i % 3 == 0
        logit = rng.gauss(2.0 if sufficient else -2.0, 1.5) * 2.5  # too confident by a factor of 2.5
        meta = dict(label="sufficient" if sufficient else "insufficient", search="ab"[i % 2])
        target = dict(probabilities=[0.0, 1.0] if sufficient else [1.0, 0.0])
        records.append(dict(id=f"s{i}", group_id=f"q{i // 2}", target=target, metadata=meta))
        predictions.append(dict(id=f"s{i}", p=1 / (1 + math.exp(-logit))))
    write_jsonl(tmp_path / "records.jsonl", records)
    write_jsonl(tmp_path / "pred.jsonl", predictions)

    out = tmp_path / "report.json"
    printed = run(
        "-m", "torenia.evaluation.calibrate", "--records", tmp_path / "records.jsonl",
        "--predictions", tmp_path / "pred.jsonl", "--max-false-stops", 1, "--output", out,
    )  # fmt: skip
    report = json.loads(out.read_text())

    assert json.loads(printed) == report
    assert report["states"] == 120 and report["questions"] == 60 and 1.8 < report["temperature"] < 3.4
    assert report["nll_after"] < report["nll_before"]
    assert set(report["by_search"]) == {"a", "b"}
    assert all(1.5 < v["left_out"]["temperature"] < 4.0 for v in report["by_search"].values())
    assert report["chosen"]["false_stops"] <= 1


def test_false_stop_bound() -> None:
    """59 stops for <5% and 299 for <1% with no false stop."""
    from torenia.evaluation import score

    def bound(k: int, n: int) -> float:
        value = score.upper(k, n)
        assert value is not None
        return value

    assert bound(0, 59) < 0.05 <= bound(0, 58)
    assert bound(0, 299) < 0.01 <= bound(0, 298)


def test_false_stop_bound_matches_the_direct_sum_and_survives_large_counts() -> None:
    """The log-space sum equals the plain binomial sum, and large counts do not overflow."""
    from torenia.evaluation import score

    def direct(k: int, n: int, p: float) -> float:
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    for k, n, p in ((0, 59, 0.05), (3, 120, 0.02), (40, 200, 0.25), (199, 200, 0.9)):
        assert math.isclose(score.binomial_cdf(k, n, p), direct(k, n, p), rel_tol=1e-9)

    # math.comb(1500, 800) does not fit a float; the plain sum raised OverflowError here.
    large = score.upper(800, 1500)
    assert large is not None and 800 / 1500 < large < 0.6
    assert score.upper(0, 0) is None and score.upper(5, 5) == 1.0


def test_calibration_recovers_temperature() -> None:
    from torenia.evaluation import calibrate

    rng = random.Random(0)
    items = []
    for _ in range(4000):
        z = rng.gauss(0, 2)
        items.append((2.5 * z, rng.random() < 1 / (1 + math.exp(-z))))

    assert abs(calibrate.fit(items) - 2.5) < 0.25


def test_overlap_counts_shared_names_and_flags_leaks() -> None:
    from torenia.synth import overlap

    def row(group: str, question: str, entity: str, text: str) -> dict[str, Any]:
        return dict(
            group=group,
            question=question,
            evidence=[dict(title="題名", text=text)],
            requirements=[dict(entity=entity, attribute="開館日")],
        )

    train = [row("g1", "質問1", "茜里図書館", "本文1"), row("g2", "質問2", "白浦図書館", "本文2")]

    report = overlap.compare(dict(train=train, dev=[row("g3", "質問3", "茜里図書館", "本文3")]))
    shared = report["shared"]["train/dev"]
    assert report["leaks"] == 0 and shared["entities"] == 1 and shared["questions"] == 0

    leaking = overlap.compare(dict(train=train, dev=[row("g3", "質問3", "茜里図書館", "本文2")]))
    assert leaking["leaks"] == 1


def test_verifier_answers_are_checked_against_their_sources() -> None:
    """A quote must be in the source it names, and `sufficient` needs a quote."""
    from torenia.synth import verify

    evidence = ["茜里図書館の開館日は2041年3月5日です。", "白浦図書館は改装中です。"]

    def answer(label: str, *citations: tuple[int, str]) -> str:
        return json.dumps(dict(label=label, citations=[dict(source=s, quote=q) for s, q in citations]))

    assert verify.validate(answer("sufficient", (1, "開館日は2041年3月5日")), evidence)["label"] == "sufficient"
    assert verify.validate(answer("insufficient"), evidence)["citations"] == []

    for bad in (answer("sufficient"), answer("sufficient", (2, "開館日は2041年3月5日")), answer("maybe")):
        with pytest.raises(ValueError):
            verify.validate(bad, evidence)

    assert verify.unfence('```json\n{"a": 1}\n```') == ('{"a": 1}', True)
    assert verify.cut_reasoning("<|content_thinking|>x<|end_message|>{}<|end|>") == ("{}", True)


def test_stops_needed_for_a_false_stop_bound() -> None:
    from torenia.evaluation import calibrate

    # 0, 1, 2 and 3 false stops under a 5% one-sided 95% bound.
    assert [calibrate.stops_needed(k, 0.05) for k in range(4)] == [59, 93, 124, 153]

    rows = calibrate.acceptance_size(0.25, 0.05)
    assert [r["questions_needed"] for r in rows] == [236, 372, 496, 612]

    # No number of stops brings the bound down to zero.
    with pytest.raises(ValueError):
        calibrate.stops_needed(0, 0.0)


def test_threshold_table_counts_missed_stops() -> None:
    from torenia.evaluation import calibrate

    items = [(0.9, True, "a"), (0.8, False, "b"), (0.6, True, "c"), (0.2, True, "d"), (0.1, False, "e")]
    table = {row["threshold"]: row for row in calibrate.threshold_table(items)}

    assert (table[0.9]["stops"], table[0.9]["false_stops"], table[0.9]["missed_stops"]) == (1, 0, 2)
    assert (table[0.6]["stops"], table[0.6]["false_stops"], table[0.6]["missed_stops"]) == (3, 1, 1)
    assert (table[0.1]["stops"], table[0.1]["false_stops"], table[0.1]["missed_stops"]) == (5, 2, 0)


def test_compare_models_by_auc() -> None:
    from torenia.evaluation import compare as compare_models

    assert compare_models.auc([(0.9, True), (0.1, False)]) == 1.0
    assert compare_models.auc([(0.1, True), (0.9, False)]) == 0.0
    assert compare_models.auc([(0.5, True), (0.5, False)]) == 0.5
    assert compare_models.auc([(0.5, True), (0.6, True)]) is None

    rng = random.Random(0)
    states = []
    for i in range(200):
        y = i % 2 == 0
        good = (0.8 if y else 0.2) + rng.gauss(0, 0.15)
        noise = rng.random()
        states.append((good, noise, y, f"q{i}"))

    report = compare_models.compare(states, resamples=500, seed="t")
    assert report["auc_model"] > 0.95 and 0.35 < report["auc_baseline"] < 0.65
    assert report["clearly_better"] and report["difference_lower95"] > 0.2

    same = compare_models.compare([(a, a, y, g) for a, _, y, g in states], resamples=200, seed="t")
    assert same["difference"] == 0 and not same["clearly_better"]

    with pytest.raises(ValueError):
        compare_models.compare(states, resamples=0, seed="t")


def test_paired_states_balance_every_number_of_pieces() -> None:
    """A state and its partner share all pieces but one, so the count of pieces says nothing."""
    import selfcheck
    from torenia.synth import settings as draw_settings
    from torenia.synth import states as build_states

    settings = [draw_settings.make(i, "pairs", draw_settings.CLASSIC, bridge=0.3, comparison=0.5) for i in range(120)]
    generations = {s["id"]: dict(id=s["id"], seed=0, output=selfcheck.write(s), issues=[]) for s in settings}
    manifest = dict(model="m", revision="r", prompt_version="p", prompt_sha256="h")
    rows = {r["id"]: r for r in build_states.build(settings, generations, manifest, policy="pairs")}

    sizes: dict[tuple[int, str], int] = {}
    for key, row in rows.items():
        sizes[(len(row["evidence"]), row["label"])] = sizes.get((len(row["evidence"]), row["label"]), 0) + 1
        if not key.endswith("_yes"):
            continue

        other = rows[key.removesuffix("_yes") + "_no"]
        assert (row["label"], other["label"]) == ("sufficient", "insufficient")
        same = [a["id"] == b["id"] for a, b in zip(row["evidence"], other["evidence"], strict=True)]
        assert same.count(False) == (2 if "_beside_" in key else 1)

    counts = {n for n, _ in sizes} - {0}
    assert {3, 4, 5} <= counts
    assert all(sizes[(n, "sufficient")] == sizes[(n, "insufficient")] for n in counts)
    assert build_states.audit(list(rows.values()), settings)["count_shortcut_accuracy"] < 0.56


def test_every_site_name_has_a_reserved_host_name() -> None:
    """The source of a snippet can be written as a host name that cannot be a real site."""
    from torenia.synth import settings as draw_settings

    assert draw_settings.host_of("茜里観光ナビ") == "akanesato-kanko.example"
    assert draw_settings.host_of("暮らしのQ&A広場") == "qa.kurashi-hiroba.example"
    for pattern in draw_settings.SITES:
        assert draw_settings.host_of(pattern.format(p="澪丘")).endswith(".example")
    with pytest.raises(ValueError):
        draw_settings.host_of("実在新聞")


def test_shaped_evidence_keeps_its_facts() -> None:
    """The shape of real search results changes the form of a piece, never what it states."""
    import selfcheck
    from torenia.synth import settings as draw_settings
    from torenia.synth import shape as shape_states
    from torenia.synth import states as build_states

    settings = [
        draw_settings.make(i, "shape", draw_settings.CLASSIC, bridge=0.3, near=True, direct=True, people=True)
        for i in range(150)
    ]
    generations = {s["id"]: dict(id=s["id"], seed=0, output=selfcheck.write(s), issues=[]) for s in settings}
    manifest = dict(model="m", revision="r", prompt_version="p", prompt_sha256="h")
    by_id = {s["id"]: s for s in settings}
    rows = []
    for state in build_states.build(settings, generations, manifest, policy="pairs"):
        setting = by_id[state["group"]]
        facts = {f["id"]: f for f in setting["facts"]}
        carried = {s["id"]: s["facts"] for s in setting["snippets"]}
        rows.append(
            dict(state, evidence=[dict(e, facts=[facts[f] for f in carried[e["id"]]]) for e in state["evidence"]])
        )

    shaped = [shape_states.reshape(row, "t") for row in rows]
    assert shaped == [shape_states.reshape(row, "t") for row in rows]

    looks: dict[tuple[str, str], Any] = {}
    changes: set[str] = set()
    for before, after in zip(rows, shaped, strict=True):
        assert after["label"] == before["label"] and after["provenance"]["shape"]["seed"] == "t"
        for old, new in zip(before["evidence"], after["evidence"], strict=True):
            whole = new["title"] + "\n" + new["text"]
            was = old["title"] + "\n" + old["text"]
            assert all(x in whole for x in shape_states.assigned(old) if x in was), (after["id"], new)
            assert new["site_name"] == old["site"]
            # The same snippet has the same shape in every state of its setting.
            assert looks.setdefault((after["group"], new["id"]), new) == new
            changes |= set(new["shape"]["changes"])

    assert {"cut_end", "lines", "heading", "list_marks", "boilerplate", "no_title", "title_first"} <= changes
    assert sum(e["site"].endswith(".example") for r in shaped for e in r["evidence"]) > 0.8 * sum(
        len(r["evidence"]) for r in shaped
    )


def test_constructed_rule_keeps_the_label_and_the_pair() -> None:
    """Verifiers only set aside a sufficient state that all of them doubt, and its partner with it."""
    from torenia.synth import accept as accept_states

    def verdicts(*labels: str) -> list[Any]:
        return [
            (dict(model=f"m{i}", revision="r"), {"s": dict(prediction=dict(label=x))}) for i, x in enumerate(labels)
        ]

    yes, no = dict(id="s", label="sufficient", evidence=[1]), dict(id="s", label="insufficient", evidence=[1])
    # Under the earlier rule one contradiction is enough to set a state aside.
    assert not accept_states.decide(no, verdicts("sufficient", "insufficient"))[0]
    # The constructed label stands when verifiers stop on a state built as insufficient ...
    assert accept_states.decide(no, verdicts("sufficient", "sufficient"), "constructed")[0]
    assert accept_states.decide(yes, verdicts("insufficient", "sufficient"), "constructed")[0]
    # ... and gives way only when a state built as sufficient is doubted by every verifier.
    assert not accept_states.decide(yes, verdicts("insufficient", "insufficient"), "constructed")[0]

    assert accept_states.mates("set-a-00001:pair_r1_entity_swap_yes") == ["set-a-00001:pair_r1_entity_swap_no"]
    assert accept_states.mates("set-a-00001:conflict") == []
    # A square stands or falls as four states: two of the setting and two of its twin.
    assert accept_states.mates("set-a-00001~t:square_no") == [
        "set-a-00001:square_yes", "set-a-00001:square_no", "set-a-00001~t:square_yes"
    ]  # fmt: skip


def test_gates_find_what_says_too_much_about_the_label() -> None:
    """The number of pieces, the kind of question and the question alone must not tell the label."""
    from torenia.synth import shortcuts

    assert shortcuts.auc([(0.9, True), (0.1, False)]) == 1.0
    assert shortcuts.auc([(0.5, True), (0.5, False), (0.5, False)]) == 0.5
    assert shortcuts.auc([(0.2, True), (0.8, True), (0.5, False)]) == 0.5

    def row(pieces: int, label: str, kind: str = "single") -> dict[str, Any]:
        return dict(evidence=[0] * pieces, label=label, question_kind=kind)

    leaky = [row(3, "sufficient"), row(1, "insufficient")] * 20
    seen = {name: group(row(3, "sufficient", "bridge")) for name, group in shortcuts.GATES.items()}
    assert seen == dict(number_of_pieces="3", kind_of_question="bridge")
    assert {shortcuts.GATES["number_of_pieces"](r) for r in leaky} == {"1", "3"}


def test_twins_show_each_evidence_under_two_questions() -> None:
    """With twins, neither the evidence alone nor the question alone tells the label of a square."""
    import selfcheck
    from torenia.synth import settings as draw_settings
    from torenia.synth import states as build_states
    from torenia.synth import twins as twin_settings

    drawn = [
        draw_settings.make(i, "twin", draw_settings.CLASSIC, bridge=0.3, near=True, direct=True, mirror=True)
        for i in range(80)
    ]
    settings = [s for d in drawn for s in twin_settings.twinned(d) if not build_states.same_year(d)]
    assert any(s.get("square", {}).get("kind") == "named" for s in settings)

    generations: dict[str, dict[str, Any]] = {}
    for s in settings:
        out = selfcheck.write(s)
        if "twin_of" in s:
            out = dict(generations[s["twin_of"]]["output"], question=out["question"])
        generations[s["id"]] = dict(id=s["id"], seed=0, output=out, issues=[])

    manifest = dict(model="m", revision="r", prompt_version="p", prompt_sha256="h")
    rows = [r for r in build_states.build(settings, generations, manifest, policy="pairs") if "square" in r["kind"]]
    assert rows and len(rows) % 4 == 0

    by_evidence: dict[tuple[str, ...], list[str]] = {}
    by_question: dict[str, list[str]] = {}
    for row in rows:
        shown = (row["group"], *(e["id"] for e in row["evidence"]))
        by_evidence.setdefault(shown, []).append(row["label"])
        by_question.setdefault(row["question"], []).append(row["label"])

    assert all(sorted(v) == ["insufficient", "sufficient"] for v in by_evidence.values())
    assert all(sorted(v) == ["insufficient", "sufficient"] for v in by_question.values())
    # A twin belongs to the group of its setting, so the two never fall into different splits.
    assert {r["group"] for r in rows} <= {s["id"] for s in drawn}


def test_instruction_prompt_keeps_its_hash_and_takes_the_rules() -> None:
    """`--spec base` is the first prompt; `--spec rules` adds the rules and allows longer texts."""
    from torenia.synth import instructions as wi

    assert wi.prompt_sha256("base") == "9a0a8992595c8801d0223e96c2423be2d9be3164034a85f9ac5ef437ec39c229"
    assert wi.prompt_sha256("rules") != wi.prompt_sha256("base")
    assert wi.RULES not in wi.prompt("sufficient", "direct", 3)
    assert all(wi.RULES in wi.prompt(q, p, 3, "rules") for q, p in wi.SPEC)
    assert not any(c.isdigit() or c in "{}" for c in wi.RULES)

    long = {"instructions": "あ" * 400, "true": "い" * 20, "false": "う" * 20}
    assert wi.check(long, "sufficient", "rules") == []
    assert [issue[:2] for issue in wi.check(long, "sufficient")] == [("instructions", "length")]


def test_requirement_records_skip_a_link_that_the_question_does_not_ask() -> None:
    """A twin of a bridge setting names the bridge entity itself: only the end is asked, and it is the whole question."""
    from torenia import records as build_records

    criteria = {"false": "f", "true": "t"}
    variants = {
        "sufficient": [dict(id="a", question="sufficient", polarity="direct", instructions="x", criteria=criteria)],
        "requirement": [dict(id="b", question="requirement", instructions="{requirement}", criteria=criteria)],
    }
    row = dict(
        schema="torenia-row-v1", id="set-x-00001~t:square_yes", group="set-x-00001", domain="製品", kind="square_yes",
        label="sufficient", target=1.0, question="ミナモの出荷開始日はいつ？", split="train", provenance={},
        question_kind="single",
        evidence=[dict(site="a.example", title="t", text="x", facts=[])],
        requirements=[
            dict(id="r1", entity="A", key="A", attribute="製造元", qualifier=""),
            dict(id="r2", entity="B", key="B", attribute="出荷開始日", qualifier="", via="r1"),
        ],
        supported={"r2": True},
    )  # fmt: skip

    for mode in ("one", "all"):
        assert len(build_records.to_records(row, variants, requirements=mode)) == 1
    asked_link = dict(row, supported={"r1": True, "r2": True})
    assert len(build_records.to_records(asked_link, variants, requirements="one")) == 2


def test_statement_about_the_sibling_never_stands_beside_its_value() -> None:
    """「AはCを上回る」 with C's value would settle a comparison of A and B, so no state shows both."""
    import selfcheck
    from torenia.synth import settings as draw_settings
    from torenia.synth import states as build_states

    settings = [
        draw_settings.make(i, "sibling", draw_settings.CLASSIC, comparison=1.0, near=True, direct=True)
        for i in range(160)
    ]
    generations = {s["id"]: dict(id=s["id"], seed=0, output=selfcheck.write(s), issues=[]) for s in settings}
    manifest = dict(model="m", revision="r", prompt_version="p", prompt_sha256="h")
    by_id = {s["id"]: s for s in settings}

    stated = 0
    for row in build_states.build(settings, generations, manifest, policy="pairs"):
        role = build_states.roles(by_id[row["group"]])
        kinds = [role[e["id"]][2] for e in row["evidence"]]
        stated += "comparison_entity" in kinds
        assert not ("comparison_entity" in kinds and "entity" in kinds)

    assert stated >= 4


def variant_settings(count: int = 400) -> list[dict[str, Any]]:
    """Compare settings with every option on, each with a harmless second value."""
    from torenia.synth import settings as draw_settings

    domains = tuple("施設 交通 製品 組織 イベント 出版 建造物 商品 教育機関 製品系列".split())
    options: dict[str, Any] = dict(
        bridge=0.22, document=0.12, comparison=0.5, near=True, direct=True, people=True, styles=True
    )
    made = []

    for index in range(count):
        try:
            setting = draw_settings.make(index, "variant-test", domains, mirror=True, variants=1.0, **options)
        except draw_settings.Undrawable:
            continue
        if any(f["role"] == "variant" for f in setting["facts"]):
            made.append(setting)

    return made


def test_a_second_value_keeps_the_side_and_never_ties() -> None:
    """The second value lies strictly on the same side of the other entity's value as the first; the value
    that flips the comparison lies on the other side; and the conflict belongs to the entity it is about."""

    def number(text: str) -> int:
        return int("".join(c for c in text if c.isdigit()))

    settings = variant_settings()
    assert len(settings) > 30

    for setting in settings:
        assert setting["kind"] == "compare"
        variant = next(f for f in setting["facts"] if f["role"] == "variant")
        clash = next(f for f in setting["facts"] if f["role"] == "conflict")
        supports = [f for f in setting["facts"] if f["role"] == "support"]
        base = next(f for f in supports if f["key"] == variant["key"])
        rival = next(f for f in supports if f["key"] != variant["key"])

        mine, theirs = number(base["value"]), number(rival["value"])
        assert mine != theirs, setting["id"]
        assert number(variant["value"]) != theirs and (number(variant["value"]) > theirs) == (mine > theirs)
        assert number(clash["value"]) != theirs and (number(clash["value"]) > theirs) != (mine > theirs)
        assert clash["key"] == base["key"] and clash["requirement"] == base["requirement"] == variant["requirement"]


def test_states_with_a_second_value_differ_in_one_piece_and_in_the_label() -> None:
    """Through the whole build: the pair shares every piece but one, the side with the harmless value is
    sufficient, the side with the flipping value is ambiguous, and the stand-in question asks only which."""
    import selfcheck
    from torenia.synth import evidence as write_evidence
    from torenia.synth import states as build_states

    settings = variant_settings()
    generations = {}
    for s in settings:
        out = selfcheck.write(s)
        issues = selfcheck.issues(s, out)
        assert not [i for i in issues if i[0] == "question"], (s["id"], issues)
        generations[s["id"]] = dict(id=s["id"], seed=0, output=out, issues=issues)

    asks_values = dict(settings[0], facts=settings[0]["facts"])
    bad = dict(selfcheck.write(asks_values), question="AとBの入館料はそれぞれいくらですか。")
    assert any(
        kind == "asks more than which is larger" for _, kind, _ in write_evidence.check_question(asks_values, bad)
    )

    manifest = dict(model="m", revision="r", prompt_version="p", prompt_sha256="h")
    rows = {r["id"]: r for r in build_states.build(settings, generations, manifest, policy="pairs")}
    yes = {k: r for k, r in rows.items() if r["kind"] == "pair_variant_swap_yes"}
    assert len(yes) > 10

    for key, row in yes.items():
        other = rows[key.removesuffix("_yes") + "_no"]
        assert (row["label"], other["label"]) == ("sufficient", "ambiguous")
        mine, theirs = ([e["id"] for e in r["evidence"]] for r in (row, other))
        assert len(mine) == len(theirs) and sum(a != b for a, b in zip(mine, theirs, strict=True)) == 1


def test_requirement_records_leave_out_the_pair_of_a_second_value() -> None:
    """Whether one entity's value is given is not decided when it is given twice: no such record is made."""
    import selfcheck
    from torenia import records as build_records
    from torenia.synth import accept as accept_states
    from torenia.synth import states as build_states

    asked = dict(id="v", polarity="direct", instructions="足りる？", criteria={"false": "いいえ", "true": "はい"})
    one = dict(asked, instructions=f"{build_records.PLACEHOLDER}は？")
    variants = {"sufficient": [asked], "requirement": [one]}

    settings = variant_settings(200)
    by_id = {s["id"]: s for s in settings}
    generations = {s["id"]: dict(id=s["id"], seed=0, output=selfcheck.write(s), issues=[]) for s in settings}
    manifest = dict(model="m", revision="r", prompt_version="p", prompt_sha256="h")
    counts: dict[bool, set[int]] = {True: set(), False: set()}

    for state in build_states.build(settings, generations, manifest, policy="pairs"):
        if not state["kind"].startswith("pair_"):
            continue
        setting = by_id[state["id"].rsplit(":", 1)[0]]
        row = dict(state, schema="torenia-row-v1", split="train", target=float(state["label"] == "sufficient"))
        row["requirements"] = setting["requirements"]
        row["evidence"] = accept_states.with_facts(state, setting)
        # Other pairs get one requirement record, unless no requirement has an answer of its own (a snippet
        # that answers the whole question): then none is made (tests/test_requirement_records.py).
        answerable = any(not r.get("via") and r["id"] in state["supported"] for r in setting["requirements"])
        made = len(build_records.to_records(row, variants, "one"))
        variant = state["kind"].startswith("pair_variant_")
        counts[variant].add(made if variant or made == 1 + answerable else -made)

    assert counts == {True: {1}, False: {1, 2}}


def test_a_second_value_pair_keeps_its_label_when_every_verifier_doubts_it() -> None:
    """The verifiers call two values for one thing ambiguous; this pair is kept, any other is set aside."""
    from torenia.synth import accept as accept_states

    doubt = [(dict(model=name, revision="r"), {"s": dict(prediction=dict(label="ambiguous"))}) for name in ("a", "b")]
    evidence = [dict(id="s1", title="t", site="x", text="y")]

    pair = dict(id="s", kind="pair_variant_swap_yes", label="sufficient", evidence=evidence)
    kept, reason, records = accept_states.decide(pair, doubt, "constructed")
    assert kept and reason.startswith(accept_states.BY_CONSTRUCTION) and len(records) == 2

    other = dict(pair, kind="pair_r1_attribute_swap_yes")
    assert not accept_states.decide(other, doubt, "constructed")[0]
    assert not accept_states.decide(pair, doubt, "agree")[0]
