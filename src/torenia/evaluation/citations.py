"""Separate content and citation ballots. Never expose the routing decision or the answer key to source reviewers."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from .research.journal import Journal, Json, key
from .research.provider import call


def snippets(text: str, hint: str) -> list[Json]:
    """Find short candidate passages locally. Absence of a match is not a contradiction."""

    def grams(s: str) -> set[str]:
        return {s[i : i + 2] for i in range(len(s) - 1)}

    target = grams(hint)
    numbers = set(re.findall(r"\d+", hint))
    spans = []
    for start in range(0, len(text), 300):
        span = text[start : start + 440]
        score = len(target & grams(span)) + 5 * len(numbers & set(re.findall(r"\d+", span)))
        spans.append((score, start, span))
    return [dict(start=i, text=s) for _, i, s in sorted(spans, key=lambda v: -v[0])[:3]]


def ballots(item: Json, result: Json, ref: Json, pages: Path) -> tuple[Json, Json]:
    common = {"question": item["question"], "answer": result["answer"]}
    content = dict(**common, reference=ref["answer"], reference_hash=key(ref))
    claims = []
    for c in result["claims"]:
        evidence: dict[str, Json] = {}
        for d in c["sources"]:
            for uri in d["urls"]:
                path = pages / (hashlib.sha256(uri.encode()).hexdigest() + ".json")
                page = json.loads(path.read_text()) if path.exists() else {"url": uri, "error": "missing"}
                if page["url"] != uri:
                    raise ValueError("wrong source page")
                text = page.get("text", "")
                evidence[uri] = {k: v for k, v in page.items() if k != "text"} | dict(
                    host=urlsplit(page.get("final", uri)).hostname, passages=snippets(text, c["text"] + " " + d["text"])
                )
        claims.append(dict(text=c["text"], sources=list(evidence.values())))
    return content, dict(**common, claims=claims)


def assess(j: Journal, ballot: Json, reviewer: int, *, scoped: bool = False) -> Json:
    """Blind automated screening, with verbatim passage checks. Not independent human labels."""
    prompts = [
        "各主張の対象、数値、単位、時点を対応資料の抜粋で直接立証できるか。",
        "反証を探し、主体の取り違え、年月や条件の抜け、出典指定の誤りがないか厳しく検査する。",
        "資料の原文に照らし、全ての主張と質問の制約を逐一再点検する。",
    ]
    prompt = (
        prompts[reviewer]
        + " 質問全体を満たす場合だけcomplete=true。claim番号ごとに、指定された抜粋が主張全体を支持するか判定。比較や複合主張は複数資料を組み合わせ、必要な全ての抜粋番号をidsに返す。主張の一部しか確認できなければ不足。知識や推測で補わない。"
    )
    fields = {
        "label": {"type": "string", "enum": ["支持", "反証", "不足"]},
        "ids": {"type": "array", "items": {"type": "integer"}},
    }
    schema: Json = {"complete": {"type": "boolean"}}
    payload: Json = {"question": ballot["question"], "claims": {}}
    anchors: dict[str, list[Json]] = {}
    for i, c in enumerate(ballot["claims"]):
        name = f"claim{i + 1}"
        entries: list[Json] = []
        anchors[name] = []
        for s in c["sources"]:
            for p in s["passages"]:
                entries.append(dict(id=len(entries) + 1, host=s["host"], text=p["text"]))
                anchors[name].append(
                    dict(url=s["url"], sha256=s["sha256"], start=p["start"], end=p["start"] + len(p["text"]))
                )
        if not entries:
            return {"accepted": False, "missing": True}
        if scoped:
            choices = [f"{name}_p{k}" for k in range(1, len(entries) + 1)]
            for entry, token in zip(entries, choices, strict=True):
                entry["id"] = token
            fields["ids"] = {"type": "array", "items": {"type": "string", "enum": choices}}
        payload["claims"][name] = dict(text=c["text"], passages=entries)
        schema[name] = {
            "type": "object",
            "properties": fields.copy(),
            "required": list(fields),
            "additionalProperties": False,
        }
    if not anchors:
        return {"accepted": False, "missing": True}
    if scoped:
        prompt += " 各主張に紐づく抜粋IDのみを使う。支持しない場合はidsを空にする。"
    result = call(j, "audit", payload, prompt=prompt, schema=schema)
    matches = []
    for name, rows in anchors.items():
        ids = result[name]["ids"]
        if scoped:
            lookup = {f"{name}_p{k}": k for k in range(1, len(rows) + 1)}
            ids = [lookup.get(token, 0) if type(token) is str else 0 for token in ids]
        valid = result[name]["label"] == "支持" and all(type(n) is int and 1 <= n <= len(rows) for n in ids)
        matches.append([rows[n - 1] for n in ids] if valid else [])
    accepted = result["complete"] is True and all(matches)
    return dict(**result, anchors=matches, accepted=accepted)


def screen(j: Journal, ballot: Json, *, scoped: bool = False) -> Json:
    """Two separate prompt passes. Use a third on disagreement, retain all ballots."""
    from .research.verified import required_host

    host = required_host(ballot["question"])
    if host and any(s["host"] != host for c in ballot["claims"] for s in c["sources"]):
        return {"accepted": False, "host_mismatch": True}
    checks = [assess(j, ballot, i, scoped=scoped) for i in range(2)]
    if checks[0]["accepted"] != checks[1]["accepted"]:
        checks.append(assess(j, ballot, 2, scoped=scoped))
    return {"accepted": sum(c["accepted"] for c in checks) >= 2, "reviews": checks}


def main() -> None:
    """Produce two blinded sets of ballots even when no automatic grades are available."""
    import argparse

    from .research import questions
    from .research.journal import pinned

    p = argparse.ArgumentParser(description=main.__doc__)
    for name in ("questions", "references", "directory", "pages", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    items = questions(args.questions)
    refs = [json.loads(s) for s in args.references.read_text().splitlines()]
    index = {r["id"]: r for r in refs}
    root = args.directory
    protocol = json.loads((root / "protocol.json").read_text())
    if (
        protocol["version"] not in (2, 3)
        or protocol["questions"] != key(items)
        or protocol["refs"] not in (key([]), key(refs))
        or len(index) != len(refs)
        or set(index) != {r["id"] for r in items}
    ):
        raise ValueError("study inputs changed")
    mapping = {}
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    for item in items:
        uid = item["id"]
        for arm in protocol["policies"]:
            if arm not in ("rank", "retain", "redirect", "scaled", "repair", "guard", "reader"):
                raise ValueError("unknown policy")
            result = json.loads((root / arm / (uid + ".json")).read_text())
            if result["id"] != uid:
                raise ValueError("wrong question ID")
            content, sources = ballots(item, result, index[uid], args.pages)
            for kind, data in (("content", content), ("source", sources)):
                token = key(data)
                mapping[f"{uid}/{arm}/{kind}"] = token
                pinned(args.output / f"{kind}-{token}.json", data, replay=False)
    pinned(args.output / "mapping.json", mapping, replay=False)


if __name__ == "__main__":
    main()
