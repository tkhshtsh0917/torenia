"""Collect private, paired search observations without running a live provider."""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from .journal import Journal, Json, compact, key
from .loop import check_ids, extend, state
from .provider import call, unique_fields

Worker = Callable[[str, Json], Json]


def _save(path: Path, value: Json) -> None:
    """Publish once. Reject concurrent conflicting observations, including changed protocols."""
    save_text(path, compact(value))


def save_text(path: Path, data: str) -> None:
    """Atomically publish private UTF-8 text without overwriting an existing file."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data.encode())
            f.flush()
            os.fsync(f.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != data.encode():
                    raise ValueError(f"conflicting pair history in {path.parent}") from None
        finally:
            tmp.unlink(missing_ok=True)


def _validate(item: Json, first: Json) -> list[Json]:
    if not all(isinstance(item.get(k), str) and item[k].strip() for k in ("id", "question")):
        raise ValueError("expected nonempty question ID and question")
    if type(first.get("stop")) is not bool:
        raise ValueError("expected a boolean stop decision")
    p = first.get("p")
    if p is not None and (type(p) not in (int, float) or not 0 <= p <= 1):
        raise ValueError("expected a probability from 0 to 1")
    docs = first.get("documents")
    keep = first.get("keep")
    if not isinstance(docs, list) or not all(isinstance(d, dict) for d in docs):
        raise ValueError("expected a list of documents")
    if not isinstance(keep, list) or not all(type(i) is int for i in keep):
        raise ValueError("expected a list of integer indices")
    pool: list[Json] = []
    documents = [_document(doc) for doc in docs]
    extend(pool, set(), documents)
    check_ids(keep, len(pool))
    return documents


def capture(folder: Path, percent: int, study: Json, item: Json, first: Json) -> None:
    """Call for every question, before acting on the first decision. No calls to any reader or search engine."""
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError("expected a sample percentage from 1 to 100")
    documents = _validate(item, first)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink() or folder.stat().st_mode & 0o077:
        raise ValueError("use a private pair directory")
    protocol = dict(version=1, percent=percent, study=study)
    _save(folder / "study.json", protocol)
    token = key(["sample-v1", item["id"]])
    if int(token, 16) * 100 >= percent * 2**256:
        return
    snapshot = dict(
        protocol=key(protocol),
        id=item["id"],
        question=item["question"],
        documents=documents,
        keep=first["keep"],
        stop=first["stop"],
        p=first.get("p"),
    )
    _save(folder / f"{token}.input.json", dict(**snapshot, checksum=key(snapshot)))


def _inputs(folder: Path) -> Iterator[Json]:
    protocol = json.loads((folder / "study.json").read_bytes(), object_pairs_hook=unique_fields)
    if protocol["version"] != 1:
        raise ValueError("unknown history format")
    for file in sorted(folder.glob("*.input.json")):
        row = json.loads(file.read_bytes(), object_pairs_hook=unique_fields)
        if row.pop("checksum", None) != key(row):
            raise ValueError("damaged pair input")
        if row["protocol"] != key(protocol) or file.name != key(["sample-v1", row["id"]]) + ".input.json":
            raise ValueError("inconsistent snapshot")
        _validate(row, row)
        yield row


def _document(doc: Json) -> Json:
    result: Json = {field: doc.get(field) for field in ("source", "title", "text", "url")}
    if not all(isinstance(v, str) for v in result.values()) or not result["text"].strip() or not result["url"]:
        raise ValueError("invalid search document")
    return result


def _step(folder: Path, worker: Worker, role: str, data: Json) -> Json:
    # The parent name is the digest of the pinned engine ID. Bind restores to it.
    path = folder / (key([role, data]) + ".step.json")
    if path.exists():
        saved = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
        if saved["checksum"] != key([folder.name, role, data, saved["value"]]):
            raise ValueError("damaged pair step or incompatible engine")
        return saved["value"]
    result = worker(role, json.loads(compact(data)))
    if role == "search":
        value = {"documents": [_document(d) for d in result["documents"]]}
    elif role == "plan":
        value = {"query": result["query"]}
        if not isinstance(value["query"], str) or not 0 < len(value["query"].strip()) <= 500:
            raise ValueError("invalid comparison query")
    else:
        value = {"answer": result["answer"], "citations": result["citations"]}
        if (
            not isinstance(value["citations"], list)
            or not isinstance(value["answer"], str)
            or not value["answer"].strip()
        ):
            raise ValueError("invalid comparison draft")
        check_ids(value["citations"], len(data["evidence"]))
    _save(path, dict(value=value, checksum=key([folder.name, role, data, value])))
    return value


def _pair(folder: Path, worker: Worker, row: Json) -> Json:
    q = row["question"]
    pool: list[Json] = []
    seen: set[tuple[str, str, str]] = set()
    extend(pool, seen, row["documents"])

    def draft() -> Json:
        response = _step(folder, worker, "answer", state(q, pool))
        ids = response["citations"]
        return dict(answer=response["answer"], citations=[pool[i - 1] for i in ids])

    before = draft()
    plan = _step(folder, worker, "plan", dict(**state(q, pool), past_queries=[q]))
    query = plan["query"].strip()
    extra = _step(folder, worker, "search", dict(query=query))
    count = len(pool)
    extend(pool, seen, extra["documents"])
    after = draft()
    return dict(before=before, after=after, query=query, added=pool[count:])


def collect(folder: Path, engine: str, worker: Worker) -> dict[str, int]:
    """Run separately. The caller supplies a fixed local worker. Missing observations remain retryable."""
    if not engine.strip():
        raise ValueError("pin the worker version")
    output = folder / key(["pairs-v1", engine])
    output.mkdir(mode=0o700, exist_ok=True)
    if output.is_symlink() or output.stat().st_mode & 0o077:
        raise ValueError("use a private worker directory")
    metadata = output / "engine.json"
    if not metadata.exists():
        if any(output.iterdir()):
            raise ValueError("missing review key, restore engine.json from backup")
        _save(metadata, dict(engine=engine, review_key=secrets.token_hex(32)))
    _review_key(folder, engine)
    counts: Counter[str] = Counter()
    for row in _inputs(folder):
        counts["sampled"] += 1
        if not row["documents"]:
            counts["empty"] += 1
            continue
        try:
            pair = _pair(output, worker, row)
        except MissingObservation as error:
            counts["missing_" + error.role] += 1
            continue
        _save(output / (key(row) + ".pair.json"), dict(pair=pair, checksum=key([row, engine, pair])))
        counts["complete"] += 1
        if not pair["added"]:
            counts["no_addition"] += 1
    return dict(counts)


class MissingObservation(LookupError):
    def __init__(self, role: str):
        super().__init__(role)
        self.role = role


def _pairs(folder: Path, engine: str) -> Iterator[tuple[Json, Json]]:
    for row in _inputs(folder):
        path = folder / key(["pairs-v1", engine]) / (key(row) + ".pair.json")
        if path.exists():
            saved = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
            pair = saved["pair"]
            if saved["checksum"] != key([row, engine, pair]):
                raise ValueError("damaged pair")
            yield row, pair


def _review_key(folder: Path, engine: str) -> bytes:
    path = folder / key(["pairs-v1", engine]) / "engine.json"
    if path.is_symlink():
        raise ValueError("invalid engine metadata")
    meta = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
    if meta["engine"] != engine:
        raise ValueError("wrong engine")
    secret = bytes.fromhex(meta["review_key"])
    if len(secret) != 32:
        raise ValueError("invalid review key")
    return secret


def _packet(secret: bytes, row: Json, draft: Json) -> Json:
    data = dict(question=row["question"], **draft)
    token = hmac.digest(secret, compact([row["id"], data]).encode(), "sha256").hex()
    return dict(token=token, **data)


def packets(folder: Path, engine: str) -> list[Json]:
    """Review each distinct answer with its citations, without model, question ID, turn or decision."""
    by_token = {}
    secret = None
    for row, pair in _pairs(folder, engine):
        secret = secret or _review_key(folder, engine)
        for side in ("before", "after"):
            packet = _packet(secret, row, pair[side])
            by_token[packet["token"]] = packet
    return [by_token[t] for t in sorted(by_token)]


def outcomes(folder: Path, engine: str, grades: Iterable[Json]) -> list[Json]:
    """Join blind judgments. Missing evidence or grades are never scored as an incorrect answer."""
    cited = {p["token"]: bool(p["citations"]) for p in packets(folder, engine)}
    votes = {}
    for g in grades:
        if not isinstance(g, dict) or not isinstance(g.get("token"), str):
            raise ValueError("expected a judgment with a token")
        t = g["token"]
        if t not in cited or t in votes or g.get("grade") not in ("complete", "citation", "wrong", "hold"):
            raise ValueError("invalid or duplicate judgment")
        if g["grade"] == "complete" and not cited[t]:
            raise ValueError("a complete answer requires at least one citation")
        votes[t] = g["grade"]
    results = []
    for row, pair in _pairs(folder, engine):
        secret = _review_key(folder, engine)
        a, b = (votes.get(_packet(secret, row, pair[s])["token"]) for s in ("before", "after"))
        delta = None if None in (a, b) else int(b == "complete") - int(a == "complete")
        results.append(
            dict(id=row["id"], p=row["p"], stop=row["stop"], before=a, after=b, delta=delta, added=len(pair["added"]))
        )
    complete = {r["id"] for r in results}
    for row in _inputs(folder):
        if row["id"] not in complete:
            results.append(
                dict(id=row["id"], p=row["p"], stop=row["stop"], before=None, after=None, delta=None, added=None)
            )
    return results


def cached(root: Path, folder: Path) -> dict[str, int]:
    """Use only exact matches in the read-only research journal."""
    journal = Journal(root / "calls.sqlite3", live=False)

    def worker(role: str, data: Json) -> Json:
        try:
            return call(journal, role, data)
        except ValueError as e:
            if str(e) != f"missing {role} call in offline replay":
                raise
            raise MissingObservation(role) from e

    try:
        return collect(folder, "journal-v1", worker)
    finally:
        journal.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="private pair directory under STUDY/pairs/RUN")
    args = parser.parse_args()
    print(compact(cached(args.folder.parent.parent, args.folder)))
