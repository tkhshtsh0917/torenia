"""The prompt for one setting: the instruction, what the question asks, and the snippets and articles to write."""

from __future__ import annotations

from torenia.synth.settings import QUALIFIER_ALIASES, Fact, Setting

from .instruction import INSTRUCTION, PARTS
from .shapes import ALL
from .text import core


def written(fact: Fact) -> dict[str, str]:
    """How the snippet must write the fact: `surface` of `torenia-setting-v2`, else the canonical fields."""
    plain = dict(attribute=fact["attribute"], qualifier=fact["qualifier"], value=fact["value"])
    if "supersedes" in fact:
        plain["supersedes"] = fact["supersedes"]

    return plain | fact.get("surface", {})


def statement(fact: Fact) -> str:
    """The line of the prompt that tells the writer what to state."""
    w = written(fact)
    if "compares" in fact:
        other = fact["compares"]["entity"]
        return f"{w['qualifier']}{w['attribute']}を比べると、{fact['entity']}は{other}を上回る（数値は書かない）"

    line = f"{fact['entity']}の{w['qualifier']}{w['attribute']}は{w['value']}"
    if "supersedes" in w:
        line += f"（以前は{w['supersedes']}とされていたが、{w['value']}に訂正・変更された）"

    return line


def qualifier_forms(fact: Fact) -> set[str]:
    """Every way of writing a qualifier on the fact's axis, for snippets that must not qualify the value."""
    forms: set[str] = set()
    for q in fact.get("axis", []):
        forms |= {core(q)} | {core(a) for a in QUALIFIER_ALIASES.get(q, [])}

    return forms


def keys_of(setting: Setting, keys: list[str] | None = ALL) -> list[str]:
    """Output keys in writing order: the question, the separate snippets, then each article from title to closing."""
    if keys:
        return keys
    if "twin_of" in setting:
        return ["question"]  # a twin keeps the snippets of its setting, word for word (torenia.synth.twins)

    article = [k for d in setting.get("documents", []) for k in [d["id"]] + d["paragraphs"]]
    return ["question"] + [s["id"] for s in setting["snippets"] if "document" not in s] + article


def question_ask(setting: Setting) -> str:
    """What the question must ask."""
    if setting["kind"] == "compare":
        a, b = setting["entities"]
        c = setting["comparison"]
        ask = f"{a}と{b}の{c['qualifier']}{c['attribute']}を比べ、どちらが大きいか（長い・多い・高いなど自然な言い方で）を尋ねる。"
    elif setting["kind"] == "bridge":
        want = setting["requirements"][1]
        ask = (
            f"「{setting['bridge']['refer']}」の{want['qualifier']}{want['attribute']}を尋ねる。"
            f"{setting['bridge']['target']}は質問文に名前を書かない。"
        )
    else:
        wants = "、".join(f"{r['qualifier']}{r['attribute']}" for r in setting["requirements"])
        ask = f"{setting['entities'][0]}の{wants}を{'すべて' if len(setting['requirements']) > 1 else ''}尋ねる。"

    if any(f["role"] == "variant" for f in setting["facts"]):
        ask += "値そのものや差は尋ねず、「どちら」を使って、どちらが上かだけを尋ねる。"

    return ask


def snippet_lines(setting: Setting, keys: list[str]) -> list[str]:
    """The separate snippets to write, each with its style, site, manner and facts."""
    facts = {f["id"]: f for f in setting["facts"]}
    lines: list[str] = []
    for s in setting["snippets"]:
        if s["id"] not in keys or "document" in s:
            continue
        names = "」「".join(dict.fromkeys(facts[fid]["key"] for fid in s["facts"]))

        mention = ""
        if s.get("mention") == "title_only":
            mention = f"／「{names}」は題名だけに書き、本文では「{s['reference']}」と呼ぶ"
        mention += "／限定なし" if s.get("bare") else ""
        mention += "／訂正のお知らせ" if s.get("correction") else ""
        mention += "／比較" if s.get("compare") else ""
        mention += "／言い回しのまま" if s.get("descriptor") else ""

        lines.append(f"断片{s['id']}（文体：{s['style']}／掲載サイト：{s['site']}{mention}）")
        lines += [f"- {statement(facts[fid])}" for fid in s["facts"]]

    return lines


def article_lines(setting: Setting, keys: list[str]) -> list[str]:
    """The articles to write, paragraph by paragraph."""
    facts = {f["id"]: f for f in setting["facts"]}
    by_id = {s["id"]: s for s in setting["snippets"]}
    lines: list[str] = []
    for d in setting.get("documents", []):
        wanted = [p for p in d["paragraphs"] if p in keys]
        if d["id"] not in keys and not wanted:
            continue

        lines.append(
            f"記事{d['id']}（{setting['entities'][0]}についての記事／文体：{d['style']}／掲載サイト：{d['site']}）"
            + ("" if d["id"] in keys else "　題名は作成済み。下の段落だけを書く。")
        )
        for p in wanted:
            s = by_id[p]
            lines.append(f"段落{p}：" + (PARTS[s["part"]] if "part" in s else "次の事実を入れる"))
            lines += [f"- {statement(facts[fid])}" for fid in s["facts"]]

    return lines


def prompt(setting: Setting, keys: list[str] | None = ALL) -> str:
    """Full prompt, or a repair prompt that asks again only for the listed keys."""
    keys = keys_of(setting, keys)

    lines = [INSTRUCTION, "", f"質問の要件：{question_ask(setting)}"]
    lines += [f"質問の書き方：{setting['question_style']}"] if "question_style" in setting else []
    lines.append("")
    lines += snippet_lines(setting, keys) + article_lines(setting, keys)

    if "question" not in keys:
        lines += ["", "質問文は作成済みです。上の断片だけを書いてください。"]

    listed = ", ".join(f'"{k}"' for k in keys)
    lines += [
        "",
        f'形式：キー {listed} を持つJSON。各断片は {{"title": 題名, "text": 本文}}。'
        + ('記事は {"title": 題名}、段落は {"text": 本文}。' if setting.get("documents") else ""),
    ]

    return "\n".join(lines)
