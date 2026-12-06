# Calibrate on your own search

The model was trained on synthetic evidence. On real search results its probabilities need a stop threshold,
and perhaps a temperature, set on states from the search you will use it with: the evidence one search engine
returns (its length, its form) can call for a different threshold than another's. The
[model card](https://huggingface.co/tkhshtsh0917/torenia-4b) gives the threshold that was set for the web search it was evaluated on; this guide
sets one on yours.

## What you need

- **Labelled states:** a question with the evidence one search returned, and a person's judgment of whether
  that evidence already answers the question (sufficient, not sufficient, or ambiguous). A few hundred states
  from a few hundred questions is a workable start. Write them as records in the format of `torenia records`
  (see `torenia.records`); labelling happens outside this repository.
- **Predictions:** the probability the served GGUF returns for each state, at temperature 1:

```bash
uv run torenia predict --records calibration.records.jsonl --server http://127.0.0.1:8099 --output calibration.pred.jsonl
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

## Read it with care

The states of one question are not independent, and the bound on the false-stop rate treats the stops as
given: read it as optimistic when a question contributes several states. Check the threshold on questions you
did not use for calibration before relying on it.
