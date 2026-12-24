# Audit a review budget

Would reviewing more passages for some questions leave others without evidence?
Compare three policies on **one fixed batch** with judgments for every candidate.
The audit runs locally with the Python standard library. It reads saved scores and labels.
It makes no calls to a model and issues no live review assignments.

## Try a batch

From the repository checkout, run the fictional example.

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

Provide one UTF-8 JSON object. Each question takes the full output of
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
  Record them in the batch metadata. The caller must verify the provenance of the scores.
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
  Each passage starts at revision 1. The next revision must increment by one and match the
  previous value. Use `null` to withdraw a judgment. The audit applies corrections in order
  and replays the batch from scratch using the final labels. It does not estimate the cost
  of revisiting previously reviewed passages.

```bash
uv run --locked torenia audit rankings --input batch.json --output audit.json
```

The default report identifies the batch and model. Add `--details` for per-question counts,
changes from equal review and the IDs of relevant passages gained or lost. Keep these IDs
private if they refer to sensitive content. Output goes to stdout unless you provide a new file.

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
