"""Run the pipeline's program steps on template text, without a model or a GPU.

A template writer stands in for the generator: it states each snippet's facts in one fixed sentence.
Its text is a test fixture only and never becomes data. The checks are the ones that matter before GPU
time is spent: every form of setting can be written so that the text check passes, the constructed
labels agree with the per-requirement answers, each contrast group holds both labels, and the checks
reject the mistakes that would silently change a label.

    uv run python tests/selfcheck.py
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

from torenia.synth import evidence as write_evidence
from torenia.synth import settings as draw_settings
from torenia.synth import states as build_states
from torenia.synth import twins
from torenia.synth.evidence import Issue, Output
from torenia.synth.settings import Fact, Setting

PAD = "詳しい内容は担当の窓口で案内しており、利用者からの問い合わせにも順次対応しているとのことです。"
MORE = "地域の人々にも親しまれ、これからの取り組みにも関心が寄せられています。"
DOMAINS = list(draw_settings.DOMAINS)

# Kinds whose label is fixed by their construction.
ALWAYS_SUFFICIENT = (
    "clean",
    "doc_full",
    "doc_trim",
    "doc_less_irrelevant",
    "conflict_corrected",
    "doc_conflict_corrected",
)


def sentence(fact: Fact, who: str) -> str:
    """One fixed sentence that states a fact about `who`."""
    w = write_evidence.written(fact)
    if "compares" in fact:
        return f"{w['qualifier']}{w['attribute']}を比べると、{who}は{fact['compares']['entity']}を上回っています。"

    text = f"{who}の{w['qualifier']}{w['attribute']}は{w['value']}です。"
    if "supersedes" in w:
        text += f"以前は{w['supersedes']}とされていましたが、{w['value']}に変更されました。"

    return text


def write(setting: Setting) -> Output:
    """Template output in the shape `torenia synth evidence` stores: question, snippets, article title and paragraphs."""
    facts = {f["id"]: f for f in setting["facts"]}

    if setting["kind"] == "bridge":
        want = setting["requirements"][1]
        question = f"{setting['bridge']['refer']}の{want['qualifier']}{want['attribute']}を教えてください。"
    elif any(f["role"] == "variant" for f in setting["facts"]):
        # A setting with a harmless second value is labelled for 「どちらが大きいか」 only.
        a, b = setting["entities"]
        c = setting["comparison"]
        question = f"{a}と{b}では、{c['qualifier']}{c['attribute']}はどちらが大きいですか。"
    else:
        wants = "、".join(f"{r['entity']}の{r['qualifier']}{r['attribute']}" for r in setting["requirements"])
        question = wants + "を教えてください。"

    out: Output = dict(question=question)
    main = setting["entities"][0]

    for d in setting.get("documents", []):
        out[d["id"]] = dict(title=f"{main}のあらまし")

    for s in setting["snippets"]:
        own = [facts[f] for f in s["facts"]]

        if "document" in s:
            lead = f"{main}は地域で広く知られています。" if s.get("part") == "lead" else ""
            stated = "".join(sentence(f, f["entity"]) for f in own)
            out[s["id"]] = dict(text=lead + stated + PAD + ("" if own else MORE))
            continue

        title_only = s.get("mention") == "title_only"
        text = "".join(sentence(f, s["reference"] if title_only else f["entity"]) for f in own) + PAD
        text += MORE if len(text) < 60 else ""  # the facts of real entities can be short (「四国の県の数は4」)
        out[s["id"]] = dict(title=f"{own[0]['entity']}について", text=text)

    return out


def issues(setting: Setting, out: Output) -> list[Issue]:
    """The issues of the generation check, without the notes."""
    return [i for i in write_evidence.check(setting, out) if not i[1].startswith("note")]


PAIRED: Counter[tuple[int, str]] = Counter()
"""States by number of pieces and label, over every setting checked."""


def check_pairs(setting: Setting, record: dict[str, Any], role: dict[str, build_states.Role]) -> None:
    """The two states of a pair have the same size, differ in one place, and have opposite labels."""
    made = list(build_states.paired(setting, record, random.Random(setting["seed"])))
    assert len({kind for kind, _ in made}) == len(made), setting["id"]
    if setting.get("form") == "document":
        return

    by_kind = dict(made)
    for kind, yes in made:
        label = build_states.label_of(setting, yes, role)
        PAIRED[(len(yes), label)] += 1

        if not kind.endswith("_yes"):
            continue
        no = by_kind[kind.removesuffix("_yes") + "_no"]
        differ = sum(a != b for a, b in zip(yes, no, strict=True))
        assert len(yes) == len(no) and differ == (2 if "_beside_" in kind else 1), (setting["id"], kind)
        assert label == "sufficient", (setting["id"], kind, label)
        assert build_states.label_of(setting, no, role) == "insufficient", (setting["id"], kind)
        assert all(build_states.supported(setting, yes, role).values()), (setting["id"], kind)


def check_settings(made: list[Setting]) -> tuple[Counter[str], Counter[str], Counter[str]]:
    """Every setting can be written cleanly, and its states have consistent labels.

    Returns the counts of settings by form, of states by form and kind, and of states by form and label.
    """
    forms: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    labels: Counter[str] = Counter()

    for setting in made:
        form = "bridge" if setting["kind"] == "bridge" else setting.get("form", "classic")
        forms[form] += 1

        out = write(setting)
        found = issues(setting, out)
        assert not found, (setting["id"], found)

        record = dict(id=setting["id"], seed=0, output=out, issues=[])
        role = build_states.roles(setting)
        group: Counter[str] = Counter()

        check_pairs(setting, record, role)

        for kind, shown in build_states.states(setting, record, random.Random(setting["seed"])):
            parts = [p for item in shown for p in (item[1] if isinstance(item, tuple) else [item])]
            label = build_states.label_of(setting, parts, role)
            answered = build_states.supported(setting, parts, role)

            # The label and the per-requirement answers come from the same roles and must agree.
            assert all(answered.values()) == (label == "sufficient"), (setting["id"], kind, label, answered)
            if kind.startswith(("doc_without", "missing_")):
                assert label == "insufficient", (setting["id"], kind, label)
            if kind in ALWAYS_SUFFICIENT:
                assert label == "sufficient", (setting["id"], kind, label)

            group[label] += 1
            kinds[f"{form}:{kind.replace('r1', 'rN').replace('r2', 'rN').replace('r3', 'rN')}"] += 1
            labels[f"{form}:{label}"] += 1

        assert group["sufficient"] and group["insufficient"], (setting["id"], dict(group))

    return forms, kinds, labels


def check_mistakes_are_caught(made: list[Setting]) -> None:
    """Mistakes that would change a label must be caught by the generation check."""
    bridge = next(s for s in made if s["kind"] == "bridge")
    out = write(bridge)

    # A bridge question that names the entity it should only point at.
    named = dict(out, question=out["question"].replace(bridge["bridge"]["refer"], bridge["bridge"]["target"]))
    assert any(i[1] == "names the bridge entity" for i in issues(bridge, named))

    # A question that asks another attribute than the setting does.
    asked = bridge["requirements"][1]["attribute"]
    astray = dict(out, question=out["question"].replace(asked, "別の何か"))
    assert any(i[1] == "does not ask the attribute" for i in issues(bridge, astray))

    # A snippet about one end of the chain that names the other end.
    facts = {f["id"]: f for f in bridge["facts"]}
    hop2 = next(
        s
        for s in bridge["snippets"]
        if facts[s["facts"][0]].get("requirement") == "r2" and facts[s["facts"][0]]["role"] == "support"
    )
    leak = dict(out)
    leak[hop2["id"]] = dict(
        out[hop2["id"]], text=out[hop2["id"]]["text"] + f"{bridge['entities'][0]}とも関わりがあります。"
    )
    assert any(i[1] == "names another entity of the chain" for i in issues(bridge, leak))

    # A link written with another relation's word. Bridges whose link snippet uses the relation's stem
    # elsewhere (発行日 for 発行元) cannot show it, so take the first one that can.
    caught = 0
    for chain_setting in (s for s in made if s["kind"] == "bridge"):
        written_out = write(chain_setting)
        by_id = {f["id"]: f for f in chain_setting["facts"]}
        hop1 = next(
            s
            for s in chain_setting["snippets"]
            if by_id[s["facts"][0]].get("requirement") == "r1" and by_id[s["facts"][0]]["role"] == "support"
        )
        link = by_id[hop1["facts"][0]]
        other = sorted(write_evidence.SIBLING_STEMS[link["attribute"]])[0]

        swapped = dict(written_out)
        for a in {link["attribute"], write_evidence.written(link)["attribute"]}:
            swapped[hop1["id"]] = {k: v.replace(a, other + "担当") for k, v in swapped[hop1["id"]].items()}
        if link["attribute"][:2] in "".join(swapped[hop1["id"]].values()):
            continue

        assert any(i[1] == "relation written as another relation" for i in issues(chain_setting, swapped))
        caught += 1
    assert caught, "no bridge setting could show a link written as another relation"

    # A comparison written the other way round.
    compared = next(s for s in made if any(f["role"] == "comparison" for f in s["facts"]))
    out = write(compared)
    fact = next(f for f in compared["facts"] if f["role"] == "comparison")
    snippet = next(s for s in compared["snippets"] if s["facts"] == [fact["id"]])
    ahead, behind = fact["entity"], fact["compares"]["entity"]
    turned = dict(out)
    turned[snippet["id"]] = dict(
        out[snippet["id"]],
        text=out[snippet["id"]]["text"].replace(ahead, "\0").replace(behind, ahead).replace("\0", behind),
    )
    assert any(i[1] == "comparison not stated as assigned" for i in issues(compared, turned))

    # A number in a fact-free paragraph of an article.
    doc = next(s for s in made if s.get("form") == "document")
    out = write(doc)
    filler = next(s for s in doc["snippets"] if s.get("part") == "background")
    numbered = dict(out)
    numbered[filler["id"]] = dict(text=out[filler["id"]]["text"] + "来場者は3000人でした。")
    assert any(i[1] == "unexpected numbers" for i in issues(doc, numbered))


SQUARES: Counter[str] = Counter()
"""Squares checked, by what the twin exchanges."""


def check_twins(made: list[Setting]) -> None:
    """A setting and its twin: the same snippets, two questions, and a square of states with opposite labels."""
    for setting in made:
        both = twins.twinned(setting)
        if len(both) == 1 or build_states.same_year(setting):
            continue

        first, twin = both
        assert twin["snippets"] == first["snippets"] and twin["twin_of"] == first["id"]
        out = write(first)
        # The twin takes the snippets as they are and gets a question of its own.
        twin_out = dict(out, question=write(twin)["question"])
        assert not issues(first, out), (first["id"], issues(first, out))
        assert not issues(twin, twin_out), (twin["id"], issues(twin, twin_out))
        assert write_evidence.keys_of(twin) == ["question"]

        states = {}
        for which, text in ((first, out), (twin, twin_out)):
            record = dict(id=which["id"], seed=0, output=text, issues=[])
            role = build_states.roles(which)
            for kind, shown in build_states.paired(which, record, random.Random(0)):
                parts = [p for item in shown for p in (item[1] if isinstance(item, tuple) else [item])]
                label = build_states.label_of(which, parts, role)
                assert (
                    label == ("sufficient" if kind.endswith("_yes") else "insufficient")
                    or "_" not in kind
                    or kind == "conflict"
                ), (which["id"], kind, label)
                states[(which["id"], kind)] = (shown, label)

        # The square: each set of evidence once with either label, and each question once with either label.
        a, b = first["id"], twin["id"]
        assert states[(a, "square_yes")][0] == states[(b, "square_no")][0], first["id"]
        assert states[(a, "square_no")][0] == states[(b, "square_yes")][0], first["id"]
        assert [states[(x, k)][1] for x in (a, b) for k in ("square_yes", "square_no")] == [
            "sufficient",
            "insufficient",
        ] * 2
        assert all(kind.startswith("square_") for (x, kind) in states if x == b)
        SQUARES[first["square"]["kind"]] += 1


def main() -> None:
    made = [draw_settings.make(i, "selfcheck", tuple(DOMAINS), bridge=0.3, document=0.3) for i in range(700)]

    # Compare settings with a statement of which entity is larger. Without the share, a setting is
    # the same as before.
    stated = [draw_settings.make(i, "selfcheck", tuple(DOMAINS), bridge=0.3, comparison=1.0) for i in range(700)]
    plain = [draw_settings.make(i, "selfcheck", tuple(DOMAINS), bridge=0.3) for i in range(700)]
    for with_statement, without in zip(stated, plain, strict=True):
        if any("compares" in f for f in with_statement["facts"]):
            assert with_statement["kind"] == "compare"
            count = len(without["facts"])
            assert [f["id"] for f in with_statement["facts"][:count]] == [f["id"] for f in without["facts"]]
        else:
            assert with_statement == without, with_statement["id"]
    made += [s for s in stated if any("compares" in f for f in s["facts"])]

    # Every kind of near miss, and the answer in the question's own words for bridges. The facts and
    # snippets of the plain setting come first and are the same.
    fuller = [
        draw_settings.make(i, "selfcheck", tuple(DOMAINS), bridge=0.3, near=True, direct=True) for i in range(700)
    ]
    for full, without in zip(fuller, plain, strict=True):
        count = len(without["facts"])
        assert len(full["facts"]) > count or full["kind"] == "bridge", full["id"]
        assert [f["id"] for f in full["facts"][:count]] == [f["id"] for f in without["facts"]]
        assert [s["facts"] for s in full["snippets"][: len(without["snippets"])]] == [
            s["facts"] for s in without["snippets"]
        ]
        if full["kind"] == "bridge":
            assert sum(f["role"] == "direct" for f in full["facts"]) == 1, full["id"]
    made += fuller

    # An attribute whose value is a person, and a near miss about a related entity. Every site name
    # has a host name.
    peopled = [
        draw_settings.make(i, "selfcheck", tuple(DOMAINS), bridge=0.3, near=True, direct=True, people=True, styles=True)
        for i in range(700)
    ]
    assert all(f"質問の書き方：{s['question_style']}" in write_evidence.prompt(s) for s in peopled)
    assert len({s["question_style"] for s in peopled}) >= len(draw_settings.QUESTION_STYLES) + 1
    asked = {r["attribute"] for s in peopled for r in s["requirements"]}
    assert {a[0] for a in draw_settings.PEOPLE.values()} <= asked
    assert any(f.get("near_miss") == "related" for s in peopled for f in s["facts"])
    assert all(draw_settings.host_of(x["site"]).endswith(".example") for s in peopled for x in s["snippets"])
    made += peopled

    # Mirrored settings ask what is elsewhere a near miss.
    turned = []
    for i in range(700):
        try:
            turned.append(
                draw_settings.make(
                    i, "selfcheck", tuple(DOMAINS), bridge=0.3, near=True, direct=True, people=True, mirror=True
                )
            )
        except draw_settings.Undrawable:
            pass
    decoys = {d for spec in draw_settings.DOMAINS.values() for a in spec["attrs"] for d in a[4]}
    assert any(r["attribute"] in decoys for s in turned for r in s["requirements"])
    assert any("base_key" not in s and f.get("near_miss") == "related" and f["key"] in s["requirements"][0]["key"]
               for s in turned for f in s["facts"])  # fmt: skip
    made += turned

    forms, kinds, labels = check_settings(made)
    check_mistakes_are_caught(made)
    check_twins(turned + peopled)
    before = sum(SQUARES.values())
    check_twins([s for s in made if s.get("form") == "document"])
    assert sum(SQUARES.values()) > before, "no long article formed a square with a twin"
    assert SQUARES["swap"] and SQUARES["named"]
    print("squares of a setting and its twin", dict(SQUARES))

    # At every number of pieces, as many sufficient states as insufficient ones.
    for size in sorted({n for n, _ in PAIRED} - {0}):
        yes, no = PAIRED[(size, "sufficient")], PAIRED[(size, "insufficient")]
        assert yes == no and yes, (size, yes, no)
    print("pairs by number of pieces", {n: PAIRED[(n, "sufficient")] for n in sorted({n for n, _ in PAIRED} - {0})})

    print("settings", dict(forms))
    print("labels", dict(sorted(labels.items())))
    for name, count in sorted(kinds.items()):
        print(f"  {name}: {count}")
    print("ok")


if __name__ == "__main__":
    main()
