# Rank Japanese passages for review

Use [torenia-4B-GGUF](https://huggingface.co/tkhshtsh0917/torenia-4B-GGUF/tree/v0.3.0)
or the [Transformers export](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/v0.3.0) for v0.3.0.
The published v0.1.0 stop model and its download commands stay available in the [serving guide](serve.md).

Use this model after a search. Given one question and one passage, the relevance prompt asks whether the passage
explicitly answers any part of the question. Score every candidate independently and sort within the question.
Keep each ID so a reviewer can inspect the original evidence. With judgments for the entire candidate pool,
[audit a review budget](ranking-audit.md) to see which questions lose relevant passages.

## Try two passages

Run these commands from the checkout with `llama-server` on your PATH.
Use the same service for ranking and [claim review](review.md).
[The launcher](serve.md#start-it) checks the GGUF digest. The example checks the server alias before sending passages. The reference run used llama.cpp build 13368,
one slot and a 2,048-token context. The example uses port 8100 to leave the stop service on port 8099.

```bash
hf download tkhshtsh0917/torenia-4B-GGUF torenia-4b-Q8_0.gguf --revision v0.3.0 --local-dir ./torenia-030 &&
uv run --locked torenia serve general ./torenia-030/torenia-4b-Q8_0.gguf
```

In the repository, run the built-in example from another terminal.

```bash
uv run --locked python examples/rank_passages.py --server http://127.0.0.1:8100 --check-server
```

The question asks when two libraries opened. One passage gives a closing day, the other gives one opening year.
Here is the same input as a file you can adapt for `--input passages.json`.

```json
{
  "question": "青谷図書館と白浜図書館の開館年はそれぞれ何年ですか。",
  "passages": [
    {"id": "hours", "source": "example.org", "title": "図書館の沿革", "text": "白浜図書館の休館日は毎週月曜日である。"},
    {"id": "year", "source": "example.org", "title": "図書館の沿革", "text": "青谷図書館は1987年に開館した。"}
  ]
}
```

The result contains `id`, `original_rank` (starting at 1), and `score`. The reference Q8_0 gives
`year` the higher score. A reviewer still needs evidence for the second library.
The example keeps all rows, breaks ties in input order and fails the request if a passage cannot be scored.
Provide unique nonempty string IDs and text. The title and source are strings and may be empty.

With a local Transformers export, pass the directory containing `decision_inference.json` and the weights.

```bash
hf download tkhshtsh0917/torenia-4B --revision v0.3.0 --local-dir ./torenia-hf-030
uv run --locked --group model python examples/rank_passages.py --export ./torenia-hf-030 --device cpu --bf16
```

## Move from v0.2.0

The two older repositories will become private after **26 January 2027 at 09:00 UTC**
(18:00 JST). Update scripts, model IDs and pinned URLs before then. An old commit ID
belongs to its original repository. Replace it with the revision shown below.

| Old repository under `tkhshtsh0917` | New repository | Revision |
| --- | --- | --- |
| `torenia-4B-relevance` | [tkhshtsh0917/torenia-4B](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/v0.3.0) | `v0.3.0` |
| `torenia-4B-relevance-GGUF` | [tkhshtsh0917/torenia-4B-GGUF](https://huggingface.co/tkhshtsh0917/torenia-4B-GGUF/tree/v0.3.0) | `v0.3.0` |

Keep existing v0.2.0 weights. The BF16 export, all 15 GGUF weights and the ranking prompt
are unchanged. Use the commands above for a fresh download. If a download stalls, try
`HF_HUB_DISABLE_XET=1`. The Transformers example uses the decision interface in this checkout.

Since 27 December 2026, `main` in both destinations serves the general model.
For [search stopping](serve.md), use `--revision v0.1.0` or the original commit and a separate directory.

## Check the download

To check the Q8_0 file against the downloaded checksum list, run the following from the checkout.

```bash
(cd torenia-030 && grep '  torenia-4b-Q8_0.gguf$' SHA256SUMS | shasum -a 256 -c -)
```

On a CPU with BF16 support, `--bf16` keeps the weights at about 9 GiB. Omit this flag for the
float32 CPU path (about 18 GiB of weights). Both need extra memory during inference.

## Request contract

Send one request per passage to `POST /v1/systemone`. Keep the question, title, source and passage text.
Number each independent passage 1. Keep internal IDs, search ranks and labels outside the prompt.

```json
{
  "state": {
    "question": "青谷図書館と白浜図書館の開館年はそれぞれ何年ですか。",
    "evidence": [
      {"number": 1, "source": "example.org", "title": "図書館の沿革", "text": "青谷図書館は1987年に開館した。"}
    ]
  },
  "questions": {
    "q": {
      "type": "noul",
      "instructions": "この一件に質問への答えの少なくとも一部が明記されているか。",
      "criteria": {"false": "いいえ", "true": "はい"}
    }
  }
}
```

Sort by `answers.q.noul` in descending order. The Transformers client reads the second option.
The limit of 2,048 tokens includes the rendered question, evidence, instructions and options. Disable context
shifting, reject overlength requests and check the reported input length. If a document needs splitting,
evaluate the resulting passage boundaries and aggregation on your own retrieval task.

## Evidence for this use

The unchanged v0.2.0 Q8_0 weights ranked 7,663 judged passages for 738 questions in the Japanese development split
of [MIRACL](https://huggingface.co/datasets/miracl/miracl). The candidate pool for each question contained
both positive and negative judgments. The evaluation excluded prior overlaps, potential repeats and an overlength
case. It used the [published corpus](https://huggingface.co/datasets/miracl/miracl-corpus).
All models saw the same candidate sets. Each question has equal weight in mean average precision (MAP).
Equal scores enter precision together. At a review boundary we report the expectation under random tie breaking.

| Model | MAP | Positive passages recovered in the top half |
| --- | ---: | ---: |
| torenia 4B relevance Q8_0 | 0.8324 | 89.02% |
| Qwen3.5-4B without torenia fine-tuning, same decision interface | 0.7674 | 84.76% |
| Ruri v3 310M embedding similarity | 0.7819 | 83.06% |

The predeclared MAP improvement over the base was 0.0650 (95% paired interval 0.0476 to 0.0823).
We resampled 647 groups of related questions 4,000 times. The Ruri comparison was exploratory.
In a separate web evaluation with AI judgments, the MAP difference over the base on 101 mixed questions was
0.0116 (95% interval −0.0149 to 0.0404). Performance on a full index, new domains and questions without
any relevant candidates remains uncertain.

## Choose a local file

The same 738 questions were replayed to check the effects of quantization. All three rows refer to GGUF.
For the reference results above, use Q8_0.

| Format | GiB | MAP | Positive recall in top half | Same first passage as Q8_0 |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | 4.80 | 0.8324 | 89.02% | 738/738 |
| BF16 | 9.03 | 0.8323 | 89.02% | 722/738 |
| Q4_K_M | 2.89 | 0.8338 | 89.21% | 637/738 |

Q4_K_M is smaller and its aggregate results were close, but the first passage changed on 101 questions.
In 28 cases a positive passage gave way to a negative one, and in 26 the reverse happened.
The first-place overlap of 86.3% fell short of our 90% target for recommending a smaller substitute.
We also checked for losses of at most 0.01 in MAP and two percentage points in recall.
These are engineering checks on a previously evaluated sample. They do not show that Q4_K_M is superior.
Record the exact model file and runtime if you need repeatable review queues.

## Decide what to review

Reviewing the top half per question, rounded up, would show 3,942 passages and miss 175 of the 1,594 positives.
In a follow-up count, 621 questions had all positives in the top half, 105 had some, and 12 had none.
Scoring still requires every candidate. The experiment did not measure time saved by human reviewers.

Of 2,134 scores at or above 0.9, 878 belonged to passages judged negative. A score at or below 0.1
also occurred for 201 positives. Use the order to prioritize inspection, audit low ranks and have reviewers
assign final labels. Keep a separate sufficiency check for the complete question. The four-level usefulness
score used in some research experiments has a different prompt and readout.

## Select evidence for two requirements

With the v0.8.1 code, use [the selection helper](selection.md) to reserve a place for each
requirement's highest-ranked passage. Supply the two questions and the candidate passages.
The helper reuses the same server and weights. See the [evaluation](selection.md#evaluation)
for the effect of selecting two passages from a fixed pool.

## Keep an existing stop service working

Leave the v0.1.0 file, 8,192-token serving configuration, prompt, temperature and threshold together.
Select the relevance weights by an explicit path. Avoid sharing a server alias, cache key or threshold
between the two tasks. Preserve the retrieval order for rollback. If scoring fails, report the failure
or present the original list clearly marked as unranked.
