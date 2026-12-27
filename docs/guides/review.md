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

## Use the Python API

```python
import json
from pathlib import Path

from torenia.evaluation.predict import ask
from torenia.relevance import MAX_INPUT_TOKENS
from torenia.review import prioritize


def predict(row):
    return ask("http://127.0.0.1:8100", row, max_tokens=MAX_INPUT_TOKENS)


items = json.loads(Path("claims.json").read_text(encoding="utf-8"))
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
