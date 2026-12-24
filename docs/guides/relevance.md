# Rank Japanese passages for review

Use [torenia-4B-GGUF](https://huggingface.co/tkhshtsh0917/torenia-4B-GGUF/tree/v0.3.0)
or the [Transformers export](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/v0.3.0) for v0.3.0.
The published v0.1.0 stop model and its download commands stay available in the [serving guide](serve.md).

Use this model after a search. Given one question and one passage, the relevance prompt asks whether the passage
explicitly answers any part of the question. Score every candidate independently and sort within the question.
Keep each ID so a reviewer can inspect the original evidence. With judgments for the entire candidate pool,
[audit a review budget](ranking-audit.md) to see which questions lose relevant passages.

## Try two passages

Use the same service for ranking and [claim review](review.md). Stop if the checksum fails. The reference run used llama.cpp build 13368,
one slot and a 2,048-token context. The example uses port 8100 to leave the stop service on port 8099.

```bash
hf download tkhshtsh0917/torenia-4B-GGUF torenia-4b-Q8_0.gguf SHA256SUMS --revision v0.3.0 --local-dir ./torenia-030 &&
echo '9589aec994789995d52fc260c75d904c5152ee909cc574b60abc91a5693e70b5  ./torenia-030/torenia-4b-Q8_0.gguf' | shasum -a 256 -c - &&
llama-server -m ./torenia-030/torenia-4b-Q8_0.gguf -c 2048 --parallel 1 \
  --flash-attn on --no-context-shift --host 127.0.0.1 --port 8100
```

In the repository, run the built-in example from another terminal.

```bash
uv run --locked python examples/rank_passages.py --server http://127.0.0.1:8100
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

The weights and ranking prompt match v0.2.0. Existing users can keep the original files from
[GGUF b2c3157](https://huggingface.co/tkhshtsh0917/torenia-4B-relevance-GGUF/tree/b2c31575978e752d4fa512b0e90acaddc4253418)
and [Transformers 9e2552f](https://huggingface.co/tkhshtsh0917/torenia-4B-relevance/tree/9e2552fa60c4b8898dc910cc9a41f29adb64c183).
Use the full commit of the matching repository. If a download stalls, try setting `HF_HUB_DISABLE_XET=1`.
The Transformers example uses the decision interface in this checkout.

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

With the v0.6.0 code, use [the selection helper](selection.md) to reserve a place for each
requirement's highest-ranked passage. Supply the two questions and the candidate passages.
The helper reuses the same server and weights. See the [evaluation](selection.md#evaluation)
for the effect of selecting two passages from a fixed pool.

## Keep an existing stop service working

Leave the v0.1.0 file, 8,192-token serving configuration, prompt, temperature and threshold together.
Select the relevance weights by an explicit path. Avoid sharing a server alias, cache key or threshold
between the two tasks. Preserve the retrieval order for rollback. If scoring fails, report the failure
or present the original list clearly marked as unranked.
