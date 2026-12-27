# Select evidence for two requirements

Use this helper when a reviewer can inspect two passages and needs to check two facts.
For example, the question may ask when two libraries opened. Even two relevant passages
can both describe the same library. Give each library its own question so the reviewer
can see which passage ranked first for each.

**Code v0.8.1 · model revision v0.3.0.** Keep existing v0.2.0 relevance or v0.3.0
weights. For a new installation, follow [the server setup](relevance.md#try-two-passages)
and pin the general model with `--revision v0.3.0` for selection.
To reproduce search-stop decisions, download `--revision v0.1.0` into a separate
directory and use the [stop service](serve.md) with its own prompt and context length.

If a saved page produces no passages, try [HTML recovery](html-recovery.md) before
selection. It can fill unused candidate slots without replacing existing hits.

## Try the example

Run this from the repository with the Q8_0 service on port 8100.

```bash
uv run --locked python examples/select_passages.py --server http://127.0.0.1:8100 --check-server
```

The script uses the following fictional input. Save it as `pair.json` to edit the questions or candidates.

```json
{
  "requirements": ["青谷図書館の開館年", "白浜図書館の開館年"],
  "passages": [
    {"id": "hours", "source": "example.org", "title": "利用案内", "text": "青谷図書館の開館時間は午前10時です。"},
    {"id": "white", "source": "example.org", "title": "沿革", "text": "白浜図書館は1997年に開館した。"},
    {"id": "blue", "source": "example.org", "title": "沿革", "text": "青谷図書館は1987年に開館した。"}
  ]
}
```

```bash
uv run --locked python examples/select_passages.py --input pair.json --server http://127.0.0.1:8100 --check-server
```

For a [local Transformers export](relevance.md#try-two-passages), use the same input.

```bash
uv run --locked --group model python examples/select_passages.py --input pair.json --export ./torenia-hf-030 --device cpu --bf16
```

Both `leaders` and `selected` should be `["blue", "white"]`. The passage
`hours` gives a time of day. The reviewer needs an opening year for each library.

## Use the Python API

```python
import json
from pathlib import Path

from torenia.evaluation.predict import ask
from torenia.selection import select

data = json.loads(Path("pair.json").read_text(encoding="utf-8"))
by_id = {p["id"]: p for p in data["passages"]}


def predict(record):
    return ask("http://127.0.0.1:8100", record, max_tokens=2048)


result = select(data["requirements"], data["passages"], predict)
for requirement, leader in zip(result["requirements"], result["leaders"]):
    print(requirement, by_id[leader]["text"] if leader is not None else "No candidates")
print(result["selected"])
```

The caller supplies two distinct, nonempty questions and a list of passages.
Include the subject, relevant date, unit or region in each question. The helper
does no web search, question splitting or answer generation. To construct a pool
from saved HTML, try the [experimental extractor](research.md#try-a-field-aware-shortlist).

| Field | How to read it |
| --- | --- |
| `requirements` | The two questions in the supplied order. |
| `leaders` | One ID per question in the same order. An empty pool gives two nulls in JSON. |
| `selected` | Up to two distinct IDs for the reviewer. Use this list to display passages. |
| `candidates` | Distinct passages in input order. Each entry gives the retained ID, 1-based `original_rank`, `duplicate_ids` and a pair of `scores` in question order. |

Provide a unique nonempty string ID and nonempty text for each passage.
The source and title must be strings and may be empty. Exact repeats of
source, title and text share the first ID. Keep URLs and original text keyed
by ID, including aliases. Ties follow input order.

If both questions have the same leader, the helper keeps it once and fills
the second slot with the remaining passage with the largest sum of scores.
That second passage need not lead either column. One distinct passage gives
two identical leaders and one selected ID. An empty list costs no predictions.

Budget two predictions per distinct passage. Each question and passage must fit
within 2,048 tokens **including the prompt and schema**. Keep context shifting
disabled. Reject or resegment overlong passages while preserving their provenance.
If you only need a single ordering, [rank by the whole question](relevance.md)
for one prediction per passage.

A high score can reflect a partial match. A nonempty pool always has a leader,
even when it contains no answer. Check both facts in the original sources and
keep searching when evidence is missing. Never use these scores as a stopping threshold.

## Evaluation

These results use the v0.4.0 extractor. Version 0.4.1 [fixes an HTML extraction issue](research.md#try-a-field-aware-shortlist)
that could leave a page empty. Rebuilding the candidate pools from the same HTML can now
produce different passages. Selection from a fixed pool is unchanged.

In a December 2026 check on 88 new Japanese questions, each method displayed
at most two passages to review. A question counted as covered when the displayed passages
explicitly supported both requirements under the AI judgments. One passage could
support both. The five empty pools in the main comparison counted as failures.

| Extraction and selection | Two attributes of one subject /44 | Two subjects /44 | Both requirements /88 |
| --- | ---: | ---: | ---: |
| Earlier extraction, first two | 9 | 4 | 13 |
| Earlier extraction, Q8_0 per requirement | 16 | 8 | 24 |
| Field-aware extraction, first two | 14 | 11 | 25 |
| Same pool, Q8_0 on the whole question | 19 | 17 | 36 |
| Same pool, base 4B Q8_0 per requirement | 18 | 18 | 36 |
| **Same pool, torenia Q8_0 per requirement** | **19** | **18** | **37** |
| Support available anywhere in that pool | 21 | 18 | 39 |

The prespecified comparison used the same 283 candidates and displayed
158 passages per method. Q8_0 selection and the first two candidates both
covered the same 23 questions. Only Q8_0 selection covered another 14, only
the first two covered another 2, and neither covered 49. The gain
was **13.6 percentage points** (two-sided exact paired test, p = 0.0042).
Resampling the 22 topics as clusters gave a 95% interval of +4.5 to +23.9
points over 10,000 draws. The one-question margins over whole-question
ranking and the base model do not establish superiority over either.

### What the check measured

- The developers wrote four questions per topic and supplied both requirements
  before search. Each requirement had one web request. The two extractions used
  the same retrieved HTML. Of 517 page references, 385 were retrieved. Missing
  pages contributed no candidates. Both the [earlier extractor](research.md#compare-two-explicit-requirements-on-saved-pages)
  and the [field-aware extractor](research.md#try-a-field-aware-shortlist)
  kept up to one passage per page and query, alternated the two streams,
  removed exact repeats and retained at most five candidates per question.
  Field-aware extraction used the first shortlisted block without extra model calls.
- Claude Sonnet 5.6 and GPT-5.4 mini independently reviewed the shuffled union
  of 475 question–passage pairs, with methods and scores hidden.
  Support required a matching excerpt in the supplied title or body. Claude
  Opus 5.6 reviewed disagreements, unmatched excerpts and a fixed audit sample.
  Of 647 excerpts, 619 matched the supplied text. Unmatched excerpts did not
  count. Two votes had to support the same passage and requirement.
- Sonnet alone gave 35 versus 25, and GPT alone gave 33 versus 27. Opus
  agreed with Sonnet in 89 of 98 disagreements. Requiring the first two judges
  to agree on every positive label gave 26 versus 20 (p = 0.146).
  Treat the counts as sensitive to the judging rule. These are AI judgments.
- In 49 of the 51 misses, the candidate pool lacked support for at least one
  requirement. Even a perfect selector could not have recovered those facts
  from the available passages. The study did not measure factual truth, final
  answer accuracy, human time saved or automatic stopping.

The whole-question comparison changed the ranking query only. All methods used
the same requirement-specific searches. The questions were written for this study
and may differ from real user requests. Only Q8_0 was evaluated on all 88 questions
for the released weights.

The live web changes, and the retrieved pages and individual judgments are
not distributed. These results are separate from [MIRACL passage ranking](relevance.md#evidence-for-this-use).
