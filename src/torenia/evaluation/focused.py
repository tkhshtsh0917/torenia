"""Experimental static HTML extraction and per-page shortlisting for explicit requirements."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from itertools import zip_longest
from urllib.parse import urlsplit

from torenia.evaluation.predict import Record
from torenia.relevance import rank

from .passages import _VOID, Passage, _Reader
from .retrieval import Hit, Page, _terms

_CHROME = re.compile(
    r"(?:^|[-_\s])(?:breadcrumb[s]?|pagination|share-buttons|cookie-banner|navbox|toc|sitenav|langlinks|mw-editsection)(?:$|[-_\s])"
)
_ROLES = {"navigation", "contentinfo", "menu", "menubar", "search", "dialog"}
_DATE = re.compile(r"^(?:\d{4}-\d\d-\d\d)(?:T.*)?$")


class _ContentReader(_Reader):
    """Filter navigation landmarks before flattening. Preserve original line numbers."""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "").strip() for k, v in attrs}
        classes = f"{a.get('class', '')} {a.get('id', '')}".lower()
        # Root classes such as "vector-toc-available" describe page features.
        # A navigation landmark inside the document still needs filtering.
        chrome = tag not in {"html", "body"} and _CHROME.search(classes)
        if not self.skip and tag not in _VOID and (a.get("role", "").lower() in _ROLES or chrome):
            self.skip, self.depth = tag, 1
            return
        super().handle_starttag(tag, attrs)
        # Keep the machine-readable date adjacent to its own label. Never
        # project a page-wide publication date onto unrelated rows.
        if tag == "time" and _DATE.fullmatch(a.get("datetime", "")):
            self.handle_data(" [" + a["datetime"][:10] + "] ")


def extract_content(html: str) -> list[Passage]:
    """Extract static text, retaining the parser's table, heading and line semantics."""
    reader = _ContentReader()
    reader.feed(html)
    reader.close()
    if not reader.tables:
        reader.flush()
    return reader.blocks


_YEAR = re.compile(r"(?<!\d)(?:[12]\d{3}(?!\d)|(?:令和|平成|昭和|大正|明治)(?:元|\d+)年)")
_DAY = re.compile(r"(?:\d{1,2}月\d{1,2}日|\d{4}[-./]\d{1,2}[-./]\d{1,2})")
# Attribute cues, not expected answer strings. The caller's query stays unchanged.
_CUES = [
    ("筆頭著者|著者名", r"^authors?\s*[:：]|著者|著作|by\s"),
    ("識別番号", r"arxiv:\s*\d{4}\.\d+"),
    ("本部|本社|所在地", r"headquarters|所在地|本部|本社|本拠"),
    ("設立|創立|創業|発足", r"設立|創業|創立|発足|founded|established"),
    (
        "開始|開設|開業|開館|開通|創刊|公開|発売",
        r"開始|開設|開業|開館(?!時間)|開通|公開|発売|創刊|launched|opened|released",
    ),
    ("生年|出生", r"生まれ|生誕|born|生年月|年生"),
    ("受賞", r"受賞|授賞|award"),
    ("監督|作詞|作曲|作者|開発者|設計者", r"監督|作詞|作曲|作者|開発|設計|director|developer"),
    ("運営|団体名|会社名", r"運営|株式会社|財団|運用|operated"),
    ("施行|公布", r"施行|公布"),
    ("名前|名称|キャラクター名", r"名前|名称|呼ばれ|称し|named"),
    ("原子番号|元素記号", r"原子番号|原子序[數数]|元素記号|atomic number|symbol"),
]
_JUNK = re.compile(
    r"^(?:home|menu|search|skip to .+|read more|jump to .+|ログイン|サイトマップ|お問い合わせ|目次|トップページ|一覧へ|閉じる|戻る|パスワードのお問い合わせ)$",
    re.I,
)


def _normal(s: str) -> str:
    return unicodedata.normalize("NFKC", s).casefold().strip()


def shortlist(page: Page, query: str, limit: int = 3) -> list[int]:
    """Return up to three original block indices. Break ties by source order."""
    if not isinstance(query, str) or not query.strip() or type(limit) is not int or not 1 <= limit <= 3:
        raise ValueError("provide a query and a limit of 1 to 3")
    q = _normal(query).removesuffix("を教えてください。")
    terms = _terms(q)
    attribute = q.rsplit("の", 1)[-1]
    fields = _terms(attribute)
    cues = [re.compile(b) for a, b in _CUES if re.search(a, attribute)]
    date = bool(re.search(r"(?:年|年度|年月|日)$", attribute))
    year_only = attribute.endswith(("年", "年度"))
    units = re.search(r"\((km2|km|m|g|席|個)\)$", attribute)
    valued = bool(units or re.search("画素数|番号", attribute))
    results = []
    seen = set()
    for i, b in enumerate(page.blocks):
        text = _normal(b.text)
        identity = (b.heading, text)
        if identity in seen or not text or _JUNK.fullmatch(text):
            continue
        seen.add(identity)
        words = _terms(text)
        overlap = terms & words
        field_hit = len(fields & words)
        cue = any(p.search(text) for p in cues)
        has_year = bool(_YEAR.search(text))
        numeric = bool(re.search(r"\d", text))
        if not (overlap or cue or (date and has_year) or (valued and numeric) or q in _normal(b.heading)):
            continue
        # Heading overlap is context, not a reason to prefer a tiny menu
        # item over a labelled value in the same section.
        score = min(4, len(overlap - fields)) * 0.45 + min(5, field_hit)
        score += min(4, len(_terms(b.heading) & terms)) * 0.25
        score += 2.5 * cue
        if date:
            score += 3 if has_year else -3
            if not year_only and _DAY.search(text):
                score += 1.5
        if valued:
            score += 1.5 if numeric else -2
        if units and units[1] in text and numeric:
            score += 1.5
        if b.kind == "row":
            label = text.split(" | ", 1)[0].split("=", 1)[0].strip()
            if len(label) >= 2 and label in q:
                score += 3
        elif not numeric and not cue and len(text) < 16:
            score -= 2
        if text.rstrip("。?") in (q, attribute) or text.endswith("?"):
            score -= 3
        if text.startswith(("↑", "^ ", "http://", "https://")):
            score -= 3
        if score > 0:
            results.append((-score, i))
    return [i for _, i in sorted(results)[:limit]]


def retrieve(
    queries: Sequence[str],
    search: Callable[[str], Sequence[Page]],
    predict: Callable[[Record], float | list[float]] | None = None,
) -> list[Hit]:
    """Take one block per page and query, optionally re-ranking the top three locally."""
    if (
        not isinstance(queries, (list, tuple))
        or not 1 <= len(queries) <= 2
        or any(not isinstance(q, str) or not q.strip() for q in queries)
        or len({q.strip() for q in queries}) != len(queries)
    ):
        raise ValueError("provide one or two distinct queries")
    streams = []
    for q in queries:
        stream = []
        for pos, page in enumerate(search(q)[:3], 1):
            indices = shortlist(page, q)
            if not indices:
                continue
            idx = indices[0]
            if predict is not None and len(indices) > 1:
                host = urlsplit(page.url).hostname or ""
                docs = [
                    dict(id=str(j), source=host, title=page.blocks[j].heading, text=page.blocks[j].text)
                    for j in indices
                ]
                idx = int(rank(q, docs, predict)[0]["id"])
            stream.append(Hit(page.url, page.digest, page.blocks[idx], q, pos, idx))
        streams.append(stream)
    hits = []
    seen = set()
    for group in zip_longest(*streams):
        for hit in group:
            if hit is None:
                continue
            d = hit.evidence()
            identity = d["source"], d["title"], d["text"]
            if identity not in seen:
                hits.append(hit)
                seen.add(identity)
    return hits[:5]
