# Average the seeds and export to GGUF

A training run with `--export` writes a text-only export: the base model with the trained change merged in,
the head in the output rows of the code tokens, the tokenizer, and the contract (`decision_inference.json`)
that records the prompt format and the codes. These steps turn the exports of several seeds into the files
llama.cpp serves.

## Average the seeds

Runs of the same recipe that differ only in the seed stop and miss on different states. Averaging their
weights gives one model of the same shape, served like a single run:

```bash
uv run torenia average --exports runs/main-s42/export runs/main-s7/export runs/main-s1/export runs/main-s2/export --output runs/main-soup
```

The exports are merged models, so this averages the weight changes themselves (averaging the LoRA factors
separately would not: the change is their product). `merge.json` records the sources and the hashes.

## Convert to GGUF

```bash
uv run torenia export gguf --export runs/main-soup --llama-cpp /path/to/llama.cpp \
    --output-dir runs/main-soup-gguf --name torenia-4b --quantizations Q8_0
```

This converts with llama.cpp's own `convert_hf_to_gguf.py`, adds what the decision endpoint reads (the model
type, the longest input, the number of codes, a temperature of 1, and the template that renders the prompt as
it was in training), then quantizes with `llama-quantize`. The tensors are copied unchanged and their hashes
checked; after quantization the added metadata and the tokenizer are checked again. `gguf-export.json`
records every hash. `--llama-cpp` is a checkout of the commit named in
[NOTICE.md](https://github.com/tkhshtsh0917/torenia/blob/main/NOTICE.md), built with `llama-quantize`:

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 1014775c8a10e52d2cc3189a13d3b9437fa0213c
cmake -B build && cmake --build build --target llama-quantize llama-server -j
```

## Prepare several sizes for a release

Omitting `--quantizations` produces BF16, Q8_0 and Q6_K. A bare `--quantizations` keeps only BF16. To prepare a wider comparison in a fresh output directory, list the formats explicitly.

```bash
uv run torenia export gguf --export runs/main-soup --llama-cpp /path/to/llama.cpp \
    --output-dir runs/gguf-candidates --name torenia-4b \
    --quantizations Q8_0 Q6_K Q5_K_M Q5_K_S Q4_K_M Q4_K_S Q3_K_L Q3_K_M Q3_K_S Q2_K
```

The exporter also accepts Q5_0, Q4_0, IQ4_XS and IQ4_NL. Each conversion starts from the same BF16 file with the decision metadata. This recipe uses [llama.cpp's static quantization](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) with no importance matrix. The file type describes a mixture of tensor precisions. The exporter checks the file type, tensor names and shapes, decision fields and tokenizer before recording the size and SHA-256 of each candidate.

For each candidate, serve the exact file and test every decision type the model supports. Repeat [calibration](calibrate.md) on the same calibration questions for every file, then compare on disjoint questions. Record the measured search count, correct answers, early errors, probability calibration and disagreement with BF16. A compact file that loads successfully may still change the stopping policy. Include the tested server revision, file names, sizes, hashes, decision thresholds and any regressions in the model card. The export command runs locally and does not publish files.

## Check the served file

With `llama-server` serving the GGUF, compare it with the export it came from on a few hundred rows:

```bash
uv run torenia check gguf --export runs/main-soup --server http://127.0.0.1:8099 --rows dev.rows.jsonl \
    --renderer /path/to/render_systemone --template systemone.jinja --limit 200 --output parity.json
```

For every row it checks that the prompt is byte-identical in training, in the request and in llama.cpp's own
template engine, that the server tokenizes it into the training token IDs, and how far the server's
probability is from the Transformers export's. `--renderer` is a small program built from
`src/torenia/export/native/render_systemone.cpp` against the same llama.cpp checkout and its libraries;
`--template` is the GGUF's `tokenizer.chat_template.systemone`, written to a file. With the checkout in
`LLAMA` and built as above, and the `model` group installed (some llama.cpp builds also need
`-lllama-common-base`):

```bash
c++ -std=c++17 -O2 -I "$LLAMA/common" -I "$LLAMA/vendor" -I "$LLAMA/include" -I "$LLAMA/ggml/include" \
    src/torenia/export/native/render_systemone.cpp -L "$LLAMA/build/bin" -L "$LLAMA/build/common" \
    -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,"$LLAMA/build/bin" -o render_systemone
PYTHONPATH="$LLAMA/gguf-py" uv run python -c '
import sys, gguf
field = gguf.GGUFReader(sys.argv[1]).get_field("tokenizer.chat_template.systemone")
open("systemone.jinja", "w", encoding="utf-8").write(field.contents())' runs/main-soup-gguf/torenia-4b-Q8_0.gguf
```

The temperature in the file is 1, and `torenia export gguf` has no option to change it. To apply a calibrated
temperature, divide the logit by it on your side, or use the threshold that `torenia calibrate` gives at
temperature 1 (`threshold_at_temperature_1`); see [calibrate](calibrate.md).
