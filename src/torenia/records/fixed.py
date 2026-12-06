"""Records with torenia's reference wording, for diagnostics and parity checks, and the server request."""

from __future__ import annotations

from typing import Any

from .shapes import PROTOCOL, QUESTION_ID, Record, Row

# The reference wording: the serve guide's example and what `torenia check gguf` asks with. It is not in the
# training data (training uses wordings from `torenia synth instructions`).
INSTRUCTIONS = (
    "検索で集めた根拠（evidence）だけを使って、質問（question）のすべての要件に答えられるかを判定してください。"
    "根拠に書かれていない知識で補ってはいけません。"
)


CRITERIA = {
    "false": "答えられない。必要な情報が欠けている、対象・条件・時点が質問と食い違う、または根拠どうしが矛盾しているので、検索を続ける。",
    "true": "答えられる。質問のすべての要件が根拠の記述で直接裏付けられているので、検索を止めて回答してよい。",
}


def state_of(row: Row) -> dict[str, Any]:
    """Question and evidence in shown order. Numbers are positions, never the internal snippet ids."""
    return {
        "question": row["question"],
        "evidence": [
            dict(number=i, source=e["site"], title=e["title"], text=e["text"]) for i, e in enumerate(row["evidence"], 1)
        ],
    }


def to_record(row: Row) -> Record:
    """The main question with the fixed diagnostic texts (protocol v1).

    Raises:
        ValueError: if the row has another schema or a target other than 0 or 1.
    """
    p = float(row["target"])
    if row["schema"] != "torenia-row-v1" or p not in (0.0, 1.0):
        raise ValueError(f"{row['id']}: unexpected schema or target")

    return {
        "id": row["id"],
        "parent_id": row["group"],
        "group_id": row["group"],
        "subset": f"torenia/{row['domain']}",
        "input": {
            "state": state_of(row),
            "instructions": INSTRUCTIONS,
            "type": "noul",
            "options": [dict(label=k, description=v) for k, v in CRITERIA.items()],
        },
        "target": {"probabilities": [1 - p, p]},
        "metadata": {
            "protocol": PROTOCOL,
            "label": row["label"],
            "kind": row["kind"],
            "question_kind": row["question_kind"],
            "split": row["split"],
        },
    }


def to_request(row: Row) -> dict[str, Any]:
    """The /v1/systemone request whose rendered prompt equals the training input of `to_record`."""
    return {
        "state": state_of(row),
        "questions": {QUESTION_ID: {"type": "noul", "instructions": INSTRUCTIONS, "criteria": dict(CRITERIA)}},
    }
