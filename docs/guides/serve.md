# Serve the model with llama.cpp

This page covers the published v0.1.0 stop model. For the v0.3.0 relevance model, see [Rank Japanese passages](relevance.md).

The GGUF files carry the prompt template and a temperature in their metadata, and llama.cpp's server answers
the decision on its native `/v1/systemone` endpoint. The optional Python launcher checks the file and then hands control to llama-server.

## Get the server

Homebrew's llama.cpp has the endpoint (checked on an Apple Silicon Mac, see below):

```bash
brew install llama.cpp
```

To build the server yourself, use the llama.cpp commit the endpoint and the metadata keys were checked against
(also named in [NOTICE.md](https://github.com/tkhshtsh0917/torenia/blob/main/NOTICE.md)). Add llama.cpp's own CMake
options for your GPU, such as `-DGGML_CUDA=ON`; without them it builds for the CPU (and Metal on a Mac).

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp && git checkout 1014775c8a10e52d2cc3189a13d3b9437fa0213c
cmake -B build && cmake --build build --target llama-server -j
```

The released model was also checked on two later builds: the commit `3f4c934b9534bc311f8cc3ed8259e6c58455ac91`
(2026-12-16), and Homebrew's llama.cpp on an Apple Silicon Mac (2026-12-17; its `llama-server --version` says
1.2.0, build 13368, commit `7b923e60a`). On 436 development states, each gives the same decisions at the threshold
as the commit above, and scores that differ from that commit's by at most 0.005. A newer build is expected to work
as well; if it does not, build the commit above.

## Get the model

The GGUF files are in [tkhshtsh0917/torenia-4B-GGUF](https://huggingface.co/tkhshtsh0917/torenia-4B-GGUF/tree/d4cd8e66e0bec4270e2517388f24dc14d1a7a435), and the
[model card](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/19092b78bdeb9eefab055e9299c4afcca84ee799) is beside the weights for Transformers:

```bash
hf download tkhshtsh0917/torenia-4B-GGUF torenia-4b-Q8_0.gguf --revision d4cd8e66e0bec4270e2517388f24dc14d1a7a435 --local-dir ./stop-010
```

## Start it

From the checkout, put `llama-server` on PATH (for a local build, add its `build/bin` directory).
Choose the task explicitly. The launcher hashes the local file and refuses unknown or mismatched weights.
It binds to 127.0.0.1 with one slot, flash attention on and context shifting disabled.

```bash
uv run --locked torenia serve stop ./stop-010/torenia-4b-Q8_0.gguf
```

| Task | Accepted release files | Port | Context |
| --- | --- | ---: | ---: |
| `stop` for sufficiency | v0.1.0 Q8_0 and BF16 | 8099 | 8,192 |
| `general` for ranking, selection and claim review | [v0.3.0](relevance.md#try-two-passages), all 15 GGUF variants | 8100 | 2,048 |

Add `--check-only` to verify a file without starting the server. The SHA-256 values come from the
two pinned releases and are bundled with torenia. Renaming a file or replacing a local checksum
list cannot change its task. Identical weights from older downloads work too. Keep the file stable
during startup. Launch in a shell without `LLAMA_ARG_*` overrides.

In another terminal, check the service before sending a question.

```bash
uv run --locked python examples/ask_llama_server.py --check-server --threshold 0.0407
```

The examples with `--check-server` and `torenia predict --server URL --expect-role stop` (or `general`)
read `/v1/models` once before inference. They require a single alias matching the task and release.
This catches swapped endpoints on a trusted server. A remote server can claim any alias.
The check accepts all variants for the task. Use the threshold for the specific quantization you verified.

For custom weights or a standalone llama-server, the existing clients still work without these
options. Verify your own files and connection separately. To run the stop Q8_0 without Python,
chain the digest check and the launch so a failed check stops the command.

```bash
echo '63bd86adbc006d3c9a44f24742acafb38743c8a554c026a3e7bad4e2f921c9d5  ./stop-010/torenia-4b-Q8_0.gguf' | shasum -a 256 -c - &&
llama-server -m ./stop-010/torenia-4b-Q8_0.gguf -c 8192 --parallel 1 --flash-attn on --no-context-shift --port 8099
```

Since 27 December 2026, the Hub default is the general v0.3.0 model.
Replace the unpinned `llama-server -hf` shortcut in historical model cards with the download
and launch steps above. The [v0.1.0 tag](https://huggingface.co/tkhshtsh0917/torenia-4B-GGUF/tree/v0.1.0)
and the pinned commit above resolve to the same stop files. Always use the stop prompt with these files. Its published Q8_0 threshold
is 0.0407. Keep the [v0.3.0 review service](review.md) in its own directory on another port.

`-c 8192` is the longest input the model was trained on. With `--no-context-shift`, a longer input is refused
instead of cut.

## Ask whether to stop

The state is the question and the evidence collected so far, in the order it was shown; `number` is the
position, from 1. The instruction and the two criteria below are torenia's reference wording
(`torenia.records`), the one `torenia check gguf` uses to check a served file against the Transformers export.
The model was trained on many wordings of the same question, none of them this one, and the model card's
evaluation asked its states with nine other wordings, written by a model that wrote no training text; this
wording itself was not part of that evaluation. Any wording of the same meaning can be used. Write it in
Japanese; the model was trained on Japanese. Check the threshold with the wording you use, on your own search.

```bash
curl -s http://127.0.0.1:8099/v1/systemone -H 'Content-Type: application/json' -d @- <<'JSON'
{
  "state": {
    "question": "青谷市立図書館の開館年は？",
    "evidence": [
      {"number": 1, "source": "aoya-city.example", "title": "市立図書館の沿革", "text": "青谷市立図書館は1987年に開館した。"}
    ]
  },
  "questions": {
    "sufficient": {
      "type": "noul",
      "instructions": "検索で集めた根拠（evidence）だけを使って、質問（question）のすべての要件に答えられるかを判定してください。根拠に書かれていない知識で補ってはいけません。",
      "criteria": {
        "false": "答えられない。必要な情報が欠けている、対象・条件・時点が質問と食い違う、または根拠どうしが矛盾しているので、検索を続ける。",
        "true": "答えられる。質問のすべての要件が根拠の記述で直接裏付けられているので、検索を止めて回答してよい。"
      }
    }
  }
}
JSON
```

The answer holds the probability that the evidence already answers the question (the value here is only an
example):

```json
{"answers": {"sufficient": {"type": "noul", "noul": 0.98}}}
```

Stop when `noul` reaches the threshold given in the [model card](https://huggingface.co/tkhshtsh0917/torenia-4B/tree/19092b78bdeb9eefab055e9299c4afcca84ee799), and keep searching otherwise.
The model card also says how the threshold was set; check it on your own search before relying on it
([calibrate](calibrate.md)).

## Only the stop decision is supported

The endpoint also accepts `choice` and `score` questions, and the model answers them, but it was trained on
the yes/no (`noul`) decision only. The model card reports how it did on the other types in its evaluation;
they are not guaranteed.

To check that a served file decides like the Transformers export it came from, see `torenia check gguf`.
