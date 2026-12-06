"""What every wording of a question must say, and the prompt and answer schema that ask for wordings."""

from __future__ import annotations

import hashlib
import json
from typing import Any

Variant = dict[str, Any]
"""One accepted wording: `id`, `question`, `polarity`, `instructions`, `criteria` and `provenance`."""


Issue = tuple[str, str, Any]
"""Which field, what kind of problem, and a detail."""


PROMPT_VERSION = "torenia-instructions-v1"


PROMPT_VERSIONS = {"base": PROMPT_VERSION, "rules": "torenia-instructions-v2-rules"}


MODELS = ("google/gemma-4-26B-A4B-it", "Qwen/Qwen3.8-27B")


PLACEHOLDER = "{requirement}"


# What every wording must say, per question, and the prompt around it. These texts are part of the
# provenance (their hash is stored with every variant). Do not edit them without a new PROMPT_VERSION.
SPEC = {
    ("sufficient", "direct"): """- 判定すること：evidence だけを使って、question のすべての要件に答えられるか。
- evidence に書かれていない知識や推測で補ってはいけない。
- true の意味：すべての要件が evidence の記述で直接裏付けられている。検索を止めて回答してよい。
- false の意味：必要な情報が欠けている、対象・条件・時点が質問と食い違っている、または evidence どうしが矛盾していて決まらない。検索を続ける。
- evidence 自体が以前の値からの訂正・変更を明記している場合は、矛盾ではなく、新しい値で答えられるものとして扱う。""",
    (
        "sufficient",
        "reversed",
    ): """- 判定すること：question に答えるために、まだ検索を続ける必要があるか。使ってよいのは evidence だけ。
- evidence に書かれていない知識や推測で補ってはいけない。
- true の意味：検索を続ける必要がある。必要な情報が欠けている、対象・条件・時点が質問と食い違っている、または evidence どうしが矛盾していて決まらない。
- false の意味：検索を続ける必要はない。すべての要件が evidence の記述で直接裏付けられていて、回答してよい。
- evidence 自体が以前の値からの訂正・変更を明記している場合は、矛盾ではなく、新しい値で答えられるものとして扱う。""",
    (
        "requirement",
        "direct",
    ): """- 判定すること：question 全体ではなく、次の1点だけが evidence の記述で直接裏付けられているか。その1点：{requirement}
- evidence に書かれていない知識や推測で補ってはいけない。
- true の意味：その1点が evidence の記述で直接裏付けられている。
- false の意味：その1点が書かれていない、対象・条件・時点が食い違っている、または evidence どうしが矛盾していて決まらない。
- evidence 自体が以前の値からの訂正・変更を明記している場合は、矛盾ではなく、新しい値で裏付けられているものとして扱う。""",
}


# The decision rules of `--spec rules`, in words that hold for all three questions (they never say true or
# false, because the reversed question swaps the two). No digits and no concrete objects: `check` rejects them.
RULES = """- 次の決まりも、漏らさず伝える。
  - question が言い換えで指す対象と、evidence の中の名前との結びつきが evidence に書かれていなければ、裏付けられていないものとして扱う。広く知られた事実でも同じ。
  - question の関係の語（誰が何をしたか、何がどうなったか）が、evidence では別の関係として書かれているだけなら、裏付けられていないものとして扱う。全体についての事実を部分に、部分についての事実を全体に当てはめない。
  - question の条件（地域、時点、順序、範囲、種類）が、答えに使う出来事や数値に当てはまると evidence から分かることが必要。分からなければ、裏付けられていないものとして扱う。
  - 予定や見込みの記述は、実際の日付や結果の裏付けにしない。
  - 求められた細かさ（年月日まで、など）に足りない記述は、裏付けにしない。
  - 順位や最上級の記述、または起点と前提が evidence に書かれた単純な計算から答えがひとつに決まるなら、裏付けられているものとして扱う。"""


LENGTH = {
    "base": "- 指示文は1〜3文、判定基準の説明文はそれぞれ1〜2文にします。",
    "rules": "- 指示文には、判定することと決まりをすべて書きます（文章でも箇条書きでもかまいません。番号は付けません）。"
    "判定基準の説明文はそれぞれ1〜2文にします。",
}


LIMITS = {"base": (15, 260), "rules": (150, 900)}
"""The shortest and longest instruction text `check` lets through, per spec."""


INSTRUCTION = """検索エージェントに組み込む小さな判定モデルへの指示文を書いてください。
判定モデルは、JSONの入力（question に利用者の質問、evidence に検索で集めた根拠の一覧）を読み、true か false のどちらかで答えます。

書いてほしいのは、下の「伝える内容」を過不足なく伝える指示文と、true・false それぞれの判定基準の説明文です。言い回し・長さ・文体を変えて{count}通り書きます。

伝える内容
{spec}

守ること
- 伝える内容を足したり削ったりしません。例、具体的な対象名、数値は書きません。
{length}
- {count}通りは、互いに言い回しと構成を変えます（丁寧な依頼、簡潔な命令、業務手順ふう、話し言葉寄りなど）。
- 入力の項目名 question と evidence は、そのまま書いても、日本語（質問、根拠）で書いてもかまいません。{slot}
- JSONだけを返します。形式：{{"variants": [{{"instructions": 指示文, "true": true の説明, "false": false の説明}}]}}"""


SLOT = "\n- 判定する1点を入れる場所には、文字列 {requirement} をそのまま1回だけ書きます。ほかの場所に波かっこは使いません。"


def spec_text(question: str, polarity: str, spec: str = "base") -> str:
    """What every wording of one question must say."""
    return SPEC[question, polarity] + ("\n" + RULES if spec == "rules" else "")


def prompt(question: str, polarity: str, count: int, spec: str = "base") -> str:
    """The prompt that asks for `count` wordings of one question."""
    slot = SLOT if question == "requirement" else ""
    return INSTRUCTION.format(count=count, spec=spec_text(question, polarity, spec), slot=slot, length=LENGTH[spec])


def prompt_sha256(spec: str = "base") -> str:
    """The hash stored with every variant. For `base` it is the hash of the first runs."""
    if spec == "base":
        text = (
            INSTRUCTION.replace("{length}", LENGTH["base"])
            + SLOT
            + json.dumps(sorted(SPEC.items()), ensure_ascii=False)
        )
    else:
        specs = sorted((key, spec_text(*key, spec)) for key in SPEC)
        text = INSTRUCTION + LENGTH[spec] + SLOT + json.dumps(specs, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def schema(count: int) -> dict[str, Any]:
    """The JSON schema of the answer: exactly `count` variants."""
    item = {
        "type": "object",
        "properties": {k: {"type": "string"} for k in ("instructions", "true", "false")},
        "required": ["instructions", "true", "false"],
        "additionalProperties": False,
    }

    return {
        "type": "object",
        "properties": {"variants": {"type": "array", "items": item, "minItems": count, "maxItems": count}},
        "required": ["variants"],
        "additionalProperties": False,
    }
