# Audit a review budget

Would reviewing more passages for some questions leave others without evidence?
Compare three policies on **one fixed batch** with judgments for every candidate.
The audit runs locally with the Python standard library. It reads saved scores and labels.
It makes no calls to a model and issues no live review assignments.

To check a ranker change with incomplete labels, [compare two rankings](ranking-diff.md).

## Try a batch

From the v0.8.0 checkout, run the fictional example. With Python 3.11 or later and
no installed dependencies, you can also run
`PYTHONPATH=src python3 -BS -m torenia audit rankings --input examples/judged_rankings.json --details`
in a POSIX shell.

```bash
uv run --locked torenia audit rankings --input examples/judged_rankings.json --details
```

Three questions have eight passages each. Each policy spends 12 reviews. The example has
seven relevant passages in all.

| Policy | Found | Added | Lost | Questions losing their last hit |
| --- | ---: | ---: | ---: | ---: |
| `equal` | 4 | 0 | 0 | 0 |
| `score` | 5 | 3 | 2 | 1 |
| `confirmed` | 5 | 2 | 1 | 0 |

Both alternatives find five passages. Check `details` for the difference.
The score policy stops after two passages for `hours`, missing its only hit at rank three.
The confirmed policy keeps four there. It still loses one of two hits for `history`.
A gain in total recall can hide a large loss for an individual question.

## Bring your own rankings

Provide one UTF-8 JSON object. Use only the fields shown below, plus the optional
`corrections` list. Each question takes the full output of
[`torenia.relevance.rank`](relevance.md) as `hits`. The example below has only one
question, so all policies review the same two passages.

```json
{
  "batch_id": "library-sample-1",
  "model_id": "fictional-scorer-v1",
  "instruction": "Does this passage answer any part of the question?",
  "questions": [
    {
      "question_id": "opening",
      "hits": [
        {"id": "b", "original_rank": 2, "score": 0.9},
        {"id": "a", "original_rank": 1, "score": 0.6},
        {"id": "c", "original_rank": 3, "score": 0.3}
      ],
      "judgments": {"a": 0, "b": 1, "c": 0}
    }
  ]
}
```

- Use the same model revision, precision, instruction and definition of relevance throughout a batch.
  Put the model revision and precision in `model_id`, and the prompt and label definition in
  `instruction`. The caller must verify the provenance of the scores.
  Other scorers can supply finite scores in the same format. Larger values rank higher.
  Cross-question comparisons depend on a common score scale.
- Use distinct string IDs for questions and for passages within a question. Original ranks must
  be a permutation of 1 through the candidate count. Break score ties by original rank within
  a question and by question ID (lexicographic order) across questions.
- Use integer `1` for relevant and `0` for irrelevant. For graded judgments, define the mapping
  before comparing policies. Keep every candidate, including unjudged ones.
  A missing judgment or `null` makes the **whole batch** incomplete. The command cannot detect
  candidates omitted from both the rankings and the judgments.
- To revise a judgment, add a `corrections` list to the question. For example,
  `[{"id":"a","revision":1,"previous":0,"judgment":1}]` changes the label for `a`.
  Start each passage at revision 1 and increment by one. Each edit must match the
  previous value and change it. Use `null` to withdraw a judgment. The audit applies corrections in order
  and replays the batch from scratch using the final labels. It does not estimate the cost
  of revisiting previously reviewed passages.

```bash
uv run --locked torenia audit rankings --input batch.json --output audit.json
```

The default report identifies the batch and model. Add `--details` for per-question counts,
changes from equal review and the IDs of relevant passages gained or lost. Keep these IDs
private if they refer to sensitive content. Output goes to stdout unless you provide a new file.
An incomplete batch still produces a report. Choose a fresh output path for the corrected run.

| Exit | Meaning |
| --- | --- |
| 0 | Complete comparison |
| 1 | Incomplete report, `policies` is `null`. Use `--details` to find missing IDs |
| 2 | Invalid input, duplicate key, conflicting correction or file error |

## What the policies replay

1. **Equal.** Review the higher-scoring half of each question's candidates, rounding up.
   The sum of these counts is the batch budget.
2. **Score.** Reserve the top quarter per question, rounding up. Allocate the remaining
   reviews by score across all remaining candidates.
3. **Confirmed.** Start with questions that would receive fewer reviews under the score
   policy. Inspect only the proposed shorter prefix. Allow the reduction if that prefix
   contains a judged hit. Otherwise keep the original half. Spend only the released slots
   on the highest-scoring additions from the score policy.

The last policy protects the first hit under correct judgments. It can still lose other
hits. A false positive in a real review can invalidate that protection. Changing which
questions share a batch can change both alternatives.

## Read the report

- `found`, `missed` and `recall` refer to relevant passages **in the supplied pool**.
  `macro_recall` averages recall over questions with a positive judgment.
  Rates are fractions. With no positives, recall, macro recall and `worse_rate` are `null`.
- `added`, `lost` and `net` count passages relative to equal review.
  `improved`, `unchanged` and `worse` count questions. `worse_rate` divides by
  `positive_questions`. `lost_half_or_more` counts questions that lose at least half
  of the relevant passages found by equal review, including those that lose all of them.
- `zero` and `full` count questions with positives where the policy finds none or all.
  `new_zero` counts questions losing their last hit and `rescued` counts those gaining
  their first. `reviews_without_positives` counts reviews allocated to questions whose
  entire pool has zero positives.
- Prefer a comparison on held-out questions. Check losses and inspect individual cases
  before drawing conclusions. The budget counts question–passage pairs. It cannot measure
  reading time, prove that a question is fully answered or guarantee gains on new data.

## Evaluation

These are offline replays of saved Japanese rankings from torenia 4B Q8_0
([model revision v0.3.0](https://huggingface.co/tkhshtsh0917/torenia-4B-GGUF/tree/v0.3.0)).
Each row is one batch. All three policies use the same candidates, order within each
question and total review count. The three middle columns count relevant pairs found.
The last two compare **confirmed** with **equal** and count questions.

| Pool | Reviews | Equal | Score | Confirmed | Fewer hits | Lost at least half of prior hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MIRACL · 738 questions | 3,942 | 1,419 | 1,545 | 1,547 | 12 | 10 |
| NoMIRACL · 412 questions | 2,060 | 787 | 841 | 842 | 7 | 2 |
| ESCI · 836 queries | 8,625 | 5,424 | 5,838 | 5,831 | 266 | 108 |

On ESCI, confirmed review gained 1,205 matches and lost 798. Recall rose from
62.02% to 66.68%, yet **31.82% of queries lost hits**. This exceeded our 5% limit
for recommending redistribution. The gain was 4.65 percentage points before rounding
the individual rates (95% interval 3.57 to 5.83). We resampled 809 groups of related
queries and products 4,000 times, recomputing the budget and allocations for each draw.
This interval describes the selected pool.

Score-only review lost the last hit for 5, 1 and 9 questions respectively.
Confirmed review lost the last hit for none of them because the replay used correct
judgments. These results support checking for losses before changing a review process.

### Pools and limits

- [MIRACL](https://huggingface.co/datasets/miracl/miracl) Japanese development questions
  with both positive and negative judgments supplied 7,663 pairs, including 1,594 positives.
  This audit uses fixed tie breaks. The [ranking evaluation](relevance.md#evidence-for-this-use)
  also reports a separate metric with random tie breaking at the review boundary.
- [NoMIRACL](https://huggingface.co/datasets/miracl/nomiracl) supplied a subset of the
  Japanese relevant test split after screening for overlap with previous work.
  It contains 4,120 pairs and 873 positives. We used passage judgments. Both Wikipedia
  pools informed development of the policies.
- [Amazon ESCI](https://github.com/amazon-science/esci-data/tree/7916cdf6ab75a462e77f20ab40428a10923998d5)
  supplied 17,179 pairs from the Japanese Task 1 training split. We reserved queries
  for evaluation after filtering overlap with prior work and separating a timing sample.
  The model saw the query and product title. We counted only the 8,745 exact matches
  as relevant. Including substitutes changes the comparison to 7,158 versus 7,190 hits
  for equal and confirmed review. The [dataset paper](https://arxiv.org/abs/2206.06588)
  describes the original product judgments.

Every question in these three pools has at least one relevant candidate. In a separate
check adding 84 questions without a relevant candidate to the MIRACL batch, reviews spent
on those 84 rose from 420 to 441. The reported counts are specific to the selected pools.
The example ships with fictional judgments only. No benchmark text or individual labels
are included.
