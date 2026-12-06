#!/usr/bin/env bash
# One split of synthetic data, from the settings to shaped rows. Run on the GPU machine, from the repository root.
#
#   SPLIT=train SEED=train COUNT=600 GEN=google/gemma-4-26B-A4B-it \
#     VER_A=Qwen/Qwen3.8-27B VER_B=thinkingmachines/Inkling-2-Mini bash scripts/synthesize_split.sh
#   SPLIT=dev SEED=dev COUNT=200 EXTRA_DOMAINS=制度 GEN=Qwen/Qwen3.8-27B \
#     VER_A=thinkingmachines/Inkling-2-Mini VER_B=google/gemma-4-26B-A4B-it bash scripts/synthesize_split.sh
#
# Every step refuses to overwrite its output, and the generation and verification steps resume. To redo a
# step, move its output away. A generator never verifies its own text (`torenia synth accept` checks it).
#
# Pin the models with GEN_REV, VER_A_REV and VER_B_REV (commits on the Hub); without them each step takes
# the newest commit. A verifier that reasons before it answers needs room for it: the default of 256 new
# tokens cuts such a verifier off before its answer.
set -euo pipefail

: "${SPLIT:?train, dev, calib or test}" "${SEED:?}" "${COUNT:?}" "${GEN:?}" "${VER_A:?}" "${VER_B:?}"
out="${OUT:-runs/data/$SPLIT}"
domains="施設 交通 製品 組織 イベント 出版 建造物 商品 教育機関 製品系列 ${EXTRA_DOMAINS:-}"
backend="${ATTENTION_BACKEND:-TRITON_ATTN}"
torenia="${TORENIA:-python3 -m torenia}"
revision_option() { [ -n "$1" ] && echo "--revision $1" || true; }
mkdir -p "$out"

$torenia synth vocabulary --check

# 1. Settings, then a twin for every setting that can have one.
[ -f "$out/settings.jsonl" ] || $torenia synth settings --seed "$SEED" --count "$COUNT" --domains $domains \
  --bridge 0.22 --document 0.12 --comparison 0.5 --variants "${VARIANTS:-0}" --near-misses --direct --people \
  --question-styles --mirror --output "$out/settings.jsonl"
[ -f "$out/settings.twinned.jsonl" ] || $torenia synth twins \
  --input "$out/settings.jsonl" --output "$out/settings.twinned.jsonl"

# 2. The generator writes the questions and the snippets; a twin gets a question only.
$torenia synth evidence --input "$out/settings.twinned.jsonl" --model "$GEN" $(revision_option "${GEN_REV:-}") --quantization none \
  --max-num-seqs 64 --max-model-len 8192 --max-new-tokens 4096 --attention-backend "$backend" --output "$out/gen"

# 3. States in pairs and squares, judged by two verifiers that only point at defects.
[ -f "$out/states.jsonl" ] || $torenia synth states --policy pairs \
  --settings "$out/settings.twinned.jsonl" --generations "$out/gen" --output "$out/states.jsonl"
for pair in "$VER_A ${VER_A_REV:-}" "$VER_B ${VER_B_REV:-}"; do
  read -r ver pinned <<< "$pair"
  $torenia synth verify --input "$out/states.verifier.jsonl" --model "$ver" $(revision_option "$pinned") \
    --max-new-tokens 2048 --max-num-seqs 64 --chunk 128 --attention-backend "$backend" --output "$out/ver-$(basename "$ver")"
done
[ -f "$out/rows.jsonl" ] || $torenia synth accept --rule constructed --split "$SPLIT" \
  --states "$out/states.jsonl" --settings "$out/settings.twinned.jsonl" \
  --verifier "$out/ver-$(basename "$VER_A")" --verifier "$out/ver-$(basename "$VER_B")" \
  --output "$out/rows.jsonl" | tee "$out/accept.json"

# 4. The same rows in the shape of real search results.
[ -f "$out/rows.shaped.jsonl" ] || $torenia synth shape --input "$out/rows.jsonl" --seed "shape-$SEED" \
  --output "$out/rows.shaped.jsonl"

echo "rows: $(wc -l < "$out/rows.jsonl")  ->  $out/rows.shaped.jsonl"
echo "Before training: torenia check shortcuts --train <train rows> --test <dev rows> --gate 0.55"
