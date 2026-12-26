# Compare two rankings

Would switching rankers leave a question without any relevant passage in the first five?
Use `torenia.evaluation.ranking_diff` to compare **one question at a time**. You can
start with no labels and stop once the changes are known. The helper works offline
with Python 3.11 or later.

## Try a library question

Run the fictional example from the v0.8.0 checkout in a POSIX shell.

```bash
PYTHONPATH=src python3 -BS examples/compare_rankings.py
```

The old top two are a page about closing days and a page about opening hours.
The new top two keep the hours page and add a map. First judge the two pages
that changed. If the closing days page answers the question and the map does
not, the new ranking has one fewer relevant result. Did it lose the last one?
That depends on whether the hours page also specifies a closing day.

```text
Judge first ['days', 'map']
Net change [-1, -1] Lost the last hit [0, 1]
Check next ['hours']
Lost the last hit [1, 1] Lost IDs ['days']
```

## Use your own rankings

Save the exact inputs and **all** hits from each run of
[relevance.rank](relevance.md). Create a snapshot from each run's own copy.
The two rankings can use different score scales. Each hit has a string `id`,
a finite `score` (a Python `float` or `int`, higher is better) and its
1-based `original_rank` in the input. For NumPy scores, convert to Python floats
when ranking, for example with `lambda row: float(predict(row))`.
A tie goes to the smaller original rank. The order of the hits list does not matter.

```python
from torenia.evaluation.ranking_diff import compare, snapshot

# Each run supplies question_id, question, version, instruction, model_id, passages and hits.
before = snapshot(**old_run)
after = snapshot(**new_run)
sheet = {"scope": before.scope, "labels": {}}


def review(sheet):
    while True:
        report = compare(before, after, k=5, judgments=sheet)
        if report["complete"]:
            return report
        uid = report["needed_ids"][0]
        label = get_review(uid)  # 0 or 1, or None if the answer is pending
        if label is None:
            return report
        sheet["labels"][uid] = label


report = review(sheet)
```

Supply your own `get_review` function. Show reviewers the question, rule and
requested passage. If `report["complete"]` is false, save the sheet and wait for
the pending judgment. Once it arrives, store it under that ID in `sheet["labels"]`
and call `review(sheet)` again. Keep the same two snapshots throughout.
For a batch, you can request all current `needed_ids` together.

- Give each passage a distinct string ID and include its `source`, `title` and
  `text`. Set `version` to your corpus revision, `instruction` to the relevance
  definition, and `model_id` to the scoring configuration, including revision and precision.
  The question ID, question text, version, definition, passage fields and original
  passage order must match exactly. The model ID and scores can differ.
- Keep the returned `scope` with the labels. It fingerprints the shared inputs.
  Reuse labels only under that scope. Do not copy a new scope onto an old sheet.
  The caller must verify that the hits really came from the supplied inputs.
  An omission from both runs cannot be detected.
- Use integer 1 for relevant, 0 for irrelevant, and `None` or a missing key for unknown.
  Replace a label to correct it, or set it to `None` to withdraw it. Recompute
  with the current sheet after each change. The helper keeps no state. Track outstanding
  requests and revisions yourself to avoid sending a request twice.
- Choose the same integer `k` for both runs, from 1 through the number of passages.
  Judge the same passage only once per question and definition. Hide ranks and model
  scores from reviewers. Never use either ranker's scores as the labels.

## Read the result

The report includes the question ID, scope and cutoff. Bounds are inclusive.
Each bound describes a separate outcome.

| Field | Meaning |
| --- | --- |
| `delta` | Minimum and maximum change in relevant hits, new minus old |
| `new_zero` | Old top k had evidence and new top k has none |
| `rescued` | Old top k had none and new top k has evidence |
| `lost_ids`, `added_ids` | Confirmed relevant passages leaving or entering the top k |
| `needed_ids` | Unjudged changes first, then at most one shared passage at a time in old rank order |
| `complete` | All three bounds have collapsed and both ID lists are final |

For each transition, `[0, 0]` rules it out, `[1, 1]` confirms it and `[0, 1]`
leaves it open. With the same top-k members, the comparison is complete even if
neither ranking has a single label. Shared hits cancel in the difference. One shared
positive rules out both zero-hit transitions.

The report cannot establish absolute recall, the quality of ordering within
the top k, or whether the passages suffice to answer the question.
To compare review allocations on a fully judged batch, use the separate
[review budget audit](ranking-audit.md).

## Evaluation

We replayed saved scores on two [previously used pools](ranking-audit.md#pools-and-limits).
For each question we hid the labels, revealed only requested ones and checked
the result against all labels. The union counts distinct question–passage pairs
in either top five. The last column assumes the entire old top five was already judged.

| Pool and change | Union | Requested from scratch | Net hits | Lost last hit | Rescued | Extra if old judged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Japanese NoMIRACL, 412 questions, Q8_0 to Q4_K_M | 2,190 | 288 | +8 | 2 | 0 | 130 |
| Japanese ESCI, 836 queries, [Ruri v3 reranker 310M](https://huggingface.co/cl-nagoya/ruri-v3-reranker-310m/tree/bb46934ee9ed09f850b9fcff17501b3ef7ddb2b3) to Q8_0 | 5,967 | 3,819 | −5 | 18 | 19 | 1,787 |

The archived scores and judgments are not bundled with the example.
Both torenia quantizations use v0.3.0 weights. ESCI counts exact matches only.
All changes matched the fully judged results. From scratch, the procedure used
86.8% and 36.0% fewer judgments than reviewing the union. A manual set difference
with the same stopping rule needs the same labels. The savings depend on overlap.
For the first result alone on ESCI the reduction was 19.2%. We measured label counts,
not reviewer time. These replays do not establish which ranker works best on new data.
