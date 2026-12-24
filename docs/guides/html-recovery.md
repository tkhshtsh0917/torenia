# Recover passages from static HTML

**Preview in v0.5.0.** Use this when a saved HTML page contains an answer
but the [standard extractor](research.md#try-a-field-aware-shortlist) returns
no passages. You can also fill unused places in a five-passage candidate
pool while preserving the original candidates.

Both helpers work locally with the Python standard library. They make no
network requests and require no model. Existing callers of
`focused.extract_content`, `focused.retrieve` and `selection.select` keep
their current behavior.

## Try two library pages

From the v0.5.0 checkout, run the [offline example](https://github.com/tkhshtsh0917/torenia/blob/main/examples/recover_passages.py).

```bash
uv run --locked python examples/recover_passages.py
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
It skips detected editable forms and avoids inferring column headings
across nested tables. Check the original page for hidden content, dates,
units and which subject a value describes.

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

To rank the combined pool, follow the [selection guide](selection.md)
with the v0.3.0 relevance weights. The two displayed passages can change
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
history.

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
changed between attempts.

GPT-5.4 mini and Claude Sonnet 5.6 independently judged 235 passages in
different orders, with the method and selection hidden. They agreed on
417 of 470 passage–requirement pairs. We required verbatim support and
counted unmatched quotes as unsupported. Claude Opus 5.6 provided a third
judgment on 31 questions with disagreements or quote mismatches. We used
a majority per passage and requirement. No previously supported requirement
was lost in the adjudicated comparisons. The 88-request comparison on
expanded HTML gained two questions under Sonnet alone and one under
GPT alone.

These questions informed development. The sample is small and the labels
are AI judgments. The results describe evidence coverage on saved pages.
They do not establish final answer accuracy or when to stop searching.
The [earlier 88-question study](selection.md#evaluation) used a separate
sample and the v0.4.0 extractor. The raw pages and individual votes are
not distributed.
