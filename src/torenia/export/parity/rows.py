"""One row compared between the Transformers export and the server, and the summary of all rows."""

from __future__ import annotations

import statistics
import time
from typing import Any

from torenia.records import QUESTION_ID, Row, to_record

from .server import logit, post

Result = dict[str, Any]


def compare(model: Any, server: str, row: Row, request: dict[str, Any], native_text: str) -> Result:
    """Compare one row between the Transformers export (`model`) and the server."""
    record = to_record(row)
    question = request["questions"][QUESTION_ID]
    options = [{"label": k, "description": question["criteria"][k]} for k in ("false", "true")]

    # 1. text
    trained = model.render(record["input"])
    served = model.render(
        {"state": request["state"], "type": "noul", "instructions": question["instructions"], "options": options}
    )

    # 2. tokens
    ids = model.tokenizer.encode(trained, add_special_tokens=False).ids
    tokenized = post(server + "/tokenize", {"content": trained, "add_special": False, "parse_special": True})
    server_ids = tokenized["tokens"]

    # 3. probabilities
    start = time.perf_counter()
    response = post(server + "/v1/systemone", request)
    seconds = time.perf_counter() - start

    p_server = response["answers"][QUESTION_ID]["noul"]
    p_torch = model.predict(record["input"])["probabilities"][1]

    return dict(
        id=row["id"],
        label=row["label"],
        target=row["target"],
        text_equal=trained == served == native_text,
        served_equal=trained == served,
        native_equal=trained == native_text,
        tokens=len(ids),
        token_ids_equal=ids == server_ids,
        input_tokens_equal=response["usage"]["input_tokens"] == len(ids),
        p_torch=p_torch,
        p_server=p_server,
        abs_diff=abs(p_torch - p_server),
        logit_diff=abs(logit(p_torch) - logit(p_server)),
        same_decision=(p_torch >= 0.5) == (p_server >= 0.5),
        server_seconds=seconds,
    )


def summarize(results: list[Result]) -> dict[str, Any]:
    """Counts of equal rows and the size of the probability differences."""
    diffs = [r["abs_diff"] for r in results]

    summary: dict[str, Any] = dict(
        rows=len(results),
        text_equal=sum(r["text_equal"] for r in results),
        native_equal=sum(r["native_equal"] for r in results),
        token_ids_equal=sum(r["token_ids_equal"] for r in results),
        input_tokens_equal=sum(r["input_tokens_equal"] for r in results),
        max_abs_diff=max(diffs),
        mean_abs_diff=statistics.fmean(diffs),
        p99_abs_diff=sorted(diffs)[int(0.99 * (len(diffs) - 1))],
        max_logit_diff=max(r["logit_diff"] for r in results),
        same_decision=sum(r["same_decision"] for r in results),
        mean_tokens=statistics.fmean(r["tokens"] for r in results),
        mean_server_seconds=statistics.fmean(r["server_seconds"] for r in results),
    )

    first_bad = next((r["id"] for r in results if not r["text_equal"]), None)
    if first_bad:
        summary["first_text_mismatch"] = first_bad

    return summary
