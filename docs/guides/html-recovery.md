# Recover passages from static HTML

**Preview introduced in v0.5.0.** Use this when a saved HTML page contains an answer
but the [standard extractor](research.md#try-a-field-aware-shortlist) returns
no passages. You can also fill unused places in a five-passage candidate
pool while preserving the original candidates.

Both helpers work locally with the Python standard library. They make no
network requests and require no model. Existing callers of
`focused.extract_content`, `focused.retrieve` and `selection.select` keep
their current behavior.

## Try two library pages

From the v0.6.0 checkout, run the [offline example](https://github.com/tkhshtsh0917/torenia/blob/main/examples/recover_passages.py).

```bash
uv run --locked python examples/recover_passages.py
```

For a fully offline run with Python 3.11 or later, use the standard
library directly from the repository root. The `uv` command above
may download dependencies on first use.

```bash
PYTHONPATH=src python3 -BS examples/recover_passages.py
```

The first page gives the opening year of 青谷図書館. The second page wraps
the history of 白浜図書館 in a form. The standard pass skips the form.
The example prints `"before": 1` and `"after": 2`. The first passage stays
in place. The added passage comes from line 2 of the second page.

| Source | Method | Passage |
| --- | --- | --- |
| blue.example | `standard` | 青谷図書館は1987年に開館した。 |
| white.example | `form_main` | 白浜図書館は1997年に開館した。 |

## Inspect a page

Pass the decoded HTML to `extract`. Keep the original bytes or a digest
alongside the page URL, extraction method, block index and line number.
Use both the URL and digest to distinguish snapshots of the same page.

```python
from torenia.evaluation import html_recovery

html = "<form><main>\n<p>白浜図書館は1997年に開館した。</p>\n</main></form>"
result = html_recovery.extract(html)
assert result.method == "form_main"
assert result.blocks[0].line == 2
print(result.blocks[0].text)
```

The result contains a tuple of passages and the method that produced it.

| Method | Interpretation |
| --- | --- |
| `standard` | The usual extraction returned at least one passage. All passages, headings and line numbers are preserved. |
| `form_main` | The usual result was empty. A form enclosed a single `main` region with static content. |
| `layout_prose` | The earlier passes yielded nothing. Paragraphs of at least 40 characters were recovered from nested table cells. |
| `empty` | No supported structure yielded a passage. Inspect `result.observations` and the original page. |

On empty results, `form`, `script` and `nested_table` describe tags the
parser encountered. `editable` and `rejected_structure` indicate reasons
a recovery attempt was abandoned. The observations may be empty. The
parser does not execute JavaScript, render CSS or parse PDF files.

During recovery, the parser skips closed dialogs and rejects editable
content, including editing inherited from a wrapper. It drops a passage
when skipping a control could change its meaning, such as losing the unit
between two numbers. It discards tables with skipped elements that could
shift column labels, and avoids assigning column headings across nested
tables. If the parser exceeds its 128-column limit, `html_recovery.extract`
returns `empty` with `rejected_structure` for that page. The standalone
standard extractor still raises `ValueError` for this limit.

These filters apply to recovery. A nonempty standard result passes through
unchanged. Check the original page for hidden content, dates, units and
which subject a value describes.

A download failure precedes extraction. Record that failure separately.
If extraction succeeds but `focused.shortlist(page, query)` returns an
empty list, the query filter found no suitable passage.

## Keep the existing candidates

Build two mappings from each query to its ordered list of
`torenia.evaluation.retrieval.Page` objects. Use the same saved pages,
query order and prediction settings on both passes. The example above
shows how to create each mapping. If you saved the original hits, reuse
them directly for `original`.

```python
from torenia.evaluation import focused, html_recovery


def fill_pool(needs, standard_pages, recovered_pages):
    original = focused.retrieve(needs, standard_pages.__getitem__)
    expanded = focused.retrieve(needs, recovered_pages.__getitem__)
    return html_recovery.supplement(original, expanded)
```

`supplement` returns a new list. It retains the existing hits in order
and appends hits from the expanded pool until there are five. Repeated
host, heading and text combinations keep their first occurrence.
Supplying more than five original hits raises `ValueError`.

To rank the combined pool, first [convert each hit to a passage with a
unique ID](research.md#try-a-field-aware-shortlist). Keep the lookup so
you can recover the original URL, digest and line number after selection.

```python
from torenia.selection import select


def select_pool(needs, pool, predict):
    lookup = {str(i): hit for i, hit in enumerate(pool)}
    passages = [dict(id=uid, **hit.evidence()) for uid, hit in lookup.items()]
    result = select(needs, passages, predict)
    return [lookup[uid] for uid in result["selected"]]
```

Use the [selection guide](selection.md) to configure `predict` with
the v0.3.0 relevance weights. The two displayed passages can change
even when the original five-slot pool loses no candidates. Review the
new selections before reusing judgments. To revert, use the original
hits and the standard extractor.

## Evaluation

We replayed 44 Japanese development questions across 22 domains. Each
asked for two attributes of one subject or the same attribute of two
subjects. The outcome was how often **the displayed passages supported
both requirements**. We kept the v0.3.0 Q8_0 model, its prompt and the
two-passage display limit fixed.

**The effect depends on which HTML files are available.** With one
search per requirement, recovery raised coverage from 20 to 21 questions
on the original files. After a separate retrieval check made additional
HTML available, recovery raised coverage from 23 to 25. The two gains
on that larger collection came from a newspaper history and a company
history. The newspaper question also accounts for the single gain on
the original collection. Across both comparisons, two distinct questions
improved.

| Search requests | Saved HTML collection | Standard | With recovery | Supported requirements out of 88 |
| --- | --- | ---: | ---: | ---: |
| 55 | Original | 14/44 | 14/44 | 40 → 41 |
| 55 | Expanded | 16/44 | 16/44 | 46 → 48 |
| 88 | Original | 20/44 | 21/44 | 56 → 57 |
| 88 | Expanded | 23/44 | 25/44 | 59 → 62 |

The 55-request run used one search per question and one extra search
for 11 questions. Those choices stayed fixed across comparisons. The
88-request run searched both requirements separately for every question.
Each comparison used the same search records on both sides. The expanded
collection included 25 HTML files retrieved later from previously failed
URLs using a different certificate bundle with certificate verification
enabled. That retrieval step is external to torenia. Content may have
changed between attempts. Of these 25 files, the 55-request run used 13
and the 88-request run used 20.

**How we kept the comparison paired.** In both expanded comparisons, we
started with the standard hits from the original collection. We called
`supplement` twice on that same starting list. The second argument was
the shortlist from the expanded collection, using standard extraction
for one call and recovery for the other. Using only the expanded files
in the earlier `fill_pool` example can change which passages are displayed.

GPT-5.4 mini and Claude Sonnet 5.6 independently judged 235 passages.
We shuffled the passages separately for each reviewer and hid the method
and selection. The orders coincided for three questions. The reviewers agreed on
417 of 470 passage–requirement pairs. We required verbatim support and
counted unmatched quotes as unsupported. Claude Opus 5.6 provided a third
judgment on 31 questions with disagreements or quote mismatches. We used
a majority per passage and requirement. No previously supported requirement
was lost in the adjudicated comparisons. The 88-request comparison on
expanded HTML gained two questions under Sonnet alone and one under
GPT alone. The initial reviewers disagreed on the newspaper evidence.
Both supported the company history.

**Sensitivity to the grading rule.** One question asked for a release
year in Japan. The selected passage gave a year without naming the
region. The table follows the planned majority vote. Counting this
question as unsupported on both sides of the expanded comparison gives
15 → 15 with 55 requests and 22 → 24 with 88. The gains stay the same.

These questions informed development. The sample is small and the labels
are AI judgments. The results describe evidence coverage on saved pages.
They do not establish final answer accuracy or when to stop searching.
The [earlier 88-question study](selection.md#evaluation) used a separate
sample and the v0.4.0 extractor. The raw pages and individual votes are
not distributed.
