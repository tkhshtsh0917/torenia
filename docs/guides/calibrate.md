# Calibrate on your own search

For the published stop model, start [the checked service](serve.md#start-it) before collecting predictions.
For a custom server, verify its weights separately and omit `--expect-role stop`.

The model was trained on synthetic evidence. On real search results its probabilities need a stop threshold,
and perhaps a temperature, set on states from the search you will use it with: the evidence one search engine
returns (its length, its form) can call for a different threshold than another's. The
[model card](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/19092b78bdeb9eefab055e9299c4afcca84ee799) gives the threshold that was set for the web search it was evaluated on; this guide
sets one on yours.

## What you need

- **Labelled states:** a question with the evidence one search returned, and a person's judgment of whether
  that evidence already answers the question (sufficient, not sufficient, or ambiguous). A few hundred states
  from a few hundred questions is a workable start. Write them as records in the format of `torenia records`
  (see `torenia.records`); labelling happens outside this repository.
- **Predictions:** the probability the served GGUF returns for each state, at temperature 1:

```bash
uv run torenia predict --records calibration.records.jsonl --server http://127.0.0.1:8099 --expect-role stop --output calibration.pred.jsonl
```

## Run it

```bash
uv run torenia calibrate --records calibration.records.jsonl --predictions calibration.pred.jsonl --output calibration.json
```

The report gives:

- `temperature`: the single temperature that fits your labels best, searched between 0.05 and 20;
  `temperature_at_bound` is true when it stopped at an end. `torenia export gguf` writes temperature 1, so
  divide the logit by it on your side, or write it into the GGUF's `qwen35.decision.temperature.noul`
  yourself.
- `chosen_by_share`: the threshold at which `--stop-share` of the sufficient states stop (0.6 unless given),
  at the fitted temperature and, as `threshold_at_temperature_1`, for a file that keeps temperature 1. Both
  stop the same states.
- `chosen`: the lowest threshold with at most `--max-false-stops` stops on states that are not sufficient
  (an ambiguous state counts as not sufficient). With few such states, this rule rests on very few examples.
- `thresholds`: every candidate threshold with its stops, false stops and missed stops, to pick your own point.
- `acceptance_size`: how many stops, and so how many questions, a test needs to show a false-stop rate under
  `--false-stop-limit` (0.05 unless given).
- `by_search`: with `metadata.search` in the records, the same per search source, and a check with each source
  left out of the fit, which is the situation of a search the model was never calibrated on.

## Check overconfidence below 0.5

If the model is too sure that evidence is missing, add `--soften-negative` to the calibration command.
The optional `asymmetric` report keeps the ordinary temperature for nonnegative logits. It fits a second
temperature on negative logits, constrained to be at least as large. If that subset lacks either label,
both sides use the ordinary fit. Check the subset size, class counts and whether the fit hit a bound.
The extra NLL is measured on the fitting states. Evaluate on separate questions before using the correction.

Use both temperatures on the caller side with the same raw logits that were used for fitting.

```python
from torenia.evaluation.calibrate import AsymmetricTemperature, probability

fit = report["asymmetric"]
scale = AsymmetricTemperature(fit["below_half"], fit["at_or_above_half"])
p = probability(scale.transform(raw_logit), 1.0)
stop = scale.transform(raw_logit) >= scale.transform(raw_stop_logit)
```

The transformation is increasing and preserves a raw decision when applied to both sides. Reusing an
old probability threshold below 0.5 can change stops. The ordinary report tables still refer to one
temperature. The two values apply only to this sufficiency task. A single GGUF temperature cannot
represent this mapping. Check high-confidence errors in both directions, answer accuracy and search
cost separately.

## Read it with care

The states of one question are not independent, and the bound on the false-stop rate treats the stops as
given: read it as optimistic when a question contributes several states. Check the threshold on questions you
did not use for calibration before relying on it.
