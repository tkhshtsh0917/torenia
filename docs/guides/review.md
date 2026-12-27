# Prioritize claims for source review

**Preview using the v0.3.0 model.** Which claims should a reviewer check first? Give torenia one Japanese claim,
its original question and one or two excerpts from the same cited page. Read the lowest support scores first.
Keep all claims available for review, including the highest scores. The model sees only the supplied text.

## Use one instance for both tasks

Start the [v0.3.0 Q8_0 server](relevance.md#try-two-passages). Existing v0.2.0 relevance installations
can reuse their weights with this checkout. The stop service on port 8099 uses different weights.

```bash
uv run --locked python examples/review_evidence.py --server http://127.0.0.1:8100 --check-server
```

The fictional example ranks two passages, then checks two claims using the same model.
In `passages`, `year` comes first because it answers part of the question. In `review_first`,
`check-year` comes first because the claim gives 1992 while its source gives 1995.
The example supplies the claims and excerpts directly. It does not generate claims or fetch URLs.

With the [Transformers export](relevance.md), load the model once in the same way.

```bash
uv run --locked --group model python examples/review_evidence.py --export ./torenia-hf-030 --device cpu --bf16
```

## Supply claims

Save the following as `claims.json`. The question may contain conditions that also apply to the claim,
such as a required source, date or unit.

```json
{
  "claims": [
    {
      "id": "opening",
      "question": "青谷図書館の開館年は？",
      "claim": "青谷図書館は1987年に開館した。",
      "source": "example.org",
      "excerpts": ["青谷図書館は1987年に開館した。"]
    },
    {
      "id": "seats",
      "question": "開館時の青谷図書館の座席数は？",
      "claim": "開館時の座席数は200席だった。",
      "source": "example.org",
      "excerpts": ["青谷図書館は1987年に開館した。", "2021年の改修で200席に増えた。"]
    }
  ]
}
```

```bash
uv run --locked python examples/review_evidence.py --server http://127.0.0.1:8100 --check-server --input claims.json
```

Add the top-level `question` and `passages` from the [ranking example](relevance.md) to run both tasks.
Every claim needs its own question. Keep the URL, excerpt offsets and source version in your application,
keyed by the unique claim ID. Use a source name or host in `source`. Two excerpts must come from the
same document. The caller is responsible for checking this and for splitting multi-source claims.

Missing sources, empty excerpts and duplicate IDs fail validation. The limit is 2,048 tokens per decision
including the prompt. Use a server with context shifting disabled. On failure, keep the item for manual
review or retry with better evidence. The example emits no partial queue.

## Split an answer without losing conditions

A single answer can contain a supported statement, an unsupported detail and a missing answer.
Start with the original question and answer. Here is a fictional booking example.

> **Question**　青谷工房の夜間枠の予約方法、締切、変更手数料は？
>
> **Answer**　2026年度、青谷工房の会員向け夜間枠（休館日を除く）はウェブで予約できます。締切は前日17時です。

First list the three things the question asks for. Then identify the claims the answer actually makes.
Here, both sentences refer to the same year, workshop, membership, time slot and exception.
The second sentence inherits those conditions from the first.

| Requested detail | Claim to check | What the reviewer can tell from the excerpts |
| --- | --- | --- |
| Booking method | 2026年度、青谷工房の会員向け夜間枠（休館日を除く）はウェブで予約できます。 | The page heading sets the scope. The next excerpt confirms web booking. |
| Deadline | 2026年度、青谷工房の会員向け夜間枠（休館日を除く）の予約締切は前日17時です。 | The excerpt ends at `予約締切は前日`. Check the original page for the hour. |
| Change fee | No claim | Mark this as unanswered in your application. Inventing a claim such as `変更は無料です。` would change the answer. |

The file `examples/review_claims.json` contains the two hand-written claims. Both keep the original
question and pair the page heading with the relevant passage from that page. From the checkout, run
the example against the [general server](relevance.md#try-two-passages).

```bash
uv run --locked python examples/review_evidence.py --server http://127.0.0.1:8100 --check-server --input examples/review_claims.json
```

Look up `workshop-method` and `workshop-deadline` in `review_first` by ID, regardless of order.
Keep the original answer, the unanswered fee question and the clipped excerpt visible to the reviewer.
The script only scores the claims you supply. It cannot find omissions or split answers for you.

### Check the scope before scoring

- Read each claim on its own. Preserve the subject, dates, units, negation and exceptions that apply
  to it. Keep the answer's own values even if the source disagrees.
- Carry a condition over only when its scope is clear. In `会員は予約できます。学生会員に限り変更は無料です。`,
  the student restriction applies only to the fee. Dropping `に限り` or applying it to booking changes the meaning.
- Compare the claims back to the answer. Check that every conclusion is represented and that no assumption
  has become a fact. If a reference such as `その場合` is ambiguous, flag the original for manual review.

### Distinguish a missing detail from a contradiction

For the deadline claim, try changing only the second excerpt in a copy of the file.
Keep the same heading. The table gives a reviewer's interpretation. Model scores may vary.

| Second excerpt | Interpretation |
| --- | --- |
| 予約締切は前日17時です。 | Support. The hour agrees. |
| 予約締切は前日16時です。 | Refutation. The same booking has a different deadline. |
| 予約締切は前日 | Unknown. The visible text ends before the hour. |
| 昼間枠の予約締切は前日16時です。 | Unknown. The text gives the hour for a different slot. |

A low support score alone cannot distinguish the last three cases. If you recover the missing text,
retain the original excerpts and record the new evidence separately. Even if both claims are supported,
the change fee still needs an answer.

## Use the Python API

To inspect the prepared inputs **without a server**, run this from the repository root.
`records` checks the input structure. The caller still checks whether each claim preserves its conditions.

```python
import json
from pathlib import Path

from torenia.review import records

items = json.loads(Path("examples/review_claims.json").read_text(encoding="utf-8"))
for row in records(items["claims"]):
    print(row["id"], row["input"]["state"]["claim"])
```

To score the same `items` with the general server, continue in the same Python session.

```python
from torenia.evaluation.predict import ask
from torenia.relevance import MAX_INPUT_TOKENS
from torenia.review import prioritize
from torenia.serve import check_server

server = "http://127.0.0.1:8100"
check_server(server, "general")


def predict(row):
    return ask(server, row, max_tokens=MAX_INPUT_TOKENS)


for row in prioritize(items["claims"], predict):
    print(row["id"], row["original_rank"], row["support_score"])
```

The same callable works with `torenia.relevance.rank(question, passages, predict)`.
`torenia.review.records` constructs a three-option decision (support, refute, unknown).
The queue uses the support component only. A low value can reflect missing information or a contradiction.
The scores are uncalibrated. Avoid comparing them to passage scores or to the old stop threshold.
Ties retain the original order. Positions start at one.

## Evidence and limits

We checked 204 claims from 135 questions against excerpts from individual cited pages.
Two AI judges (Claude Sonnet 5.6 and GPT-5.4 mini) reviewed the inputs independently of the model scores.
Claude Opus 5.6 adjudicated disagreements. Two judges share a model family. The first two disagreed about
support on 44 items. The final labels included 153 supported, 48 with insufficient evidence and 3 contradicted.

The table counts how many of the 51 cases requiring attention appeared among the first items reviewed.
These are exploratory checks on the same set. Q8_0 is the reference. The comparison model is Qwen3.5-4B
before torenia training, using the same decision interface.

| GGUF | First 20 | First 51 | First 102 | Contradictions outside first 102 |
| --- | ---: | ---: | ---: | ---: |
| Base Q8_0 | 13 | 27 | 45 | 1 |
| torenia Q8_0 | 18 | 34 | 47 | 1 |
| torenia BF16 | 18 | 35 | 47 | 1 |
| torenia Q4_K_M | 19 | 37 | 48 | 1 |

For the first 102 reviews, the Q8_0 recall difference from the base was +3.92 percentage points
(95% paired interval by question, −2.33 to +18.52). Q4_K_M and Q8_0 shared 95 of those 102 items.
Ordering can change with quantization. These data leave the effect on human review time unresolved.
The test covers support within excerpts. It cannot establish the truth of a claim, the quality of
a whole site or the safety of automatically approving unchecked claims.
