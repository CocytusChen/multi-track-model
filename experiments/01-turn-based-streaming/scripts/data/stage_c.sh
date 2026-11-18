#!/usr/bin/env bash
# Stage C data (docs/method.md):
#   Q1  turnstream.data.stage_c.qfirst gen (2 shards, GPU) + build + rl_pool
#       -> data/stage_c/qfirst_eval.jsonl (eval set), data/sa/qfirst_traces.jsonl, data/stage_c/qfirst_rl.jsonl
#   Q2  turnstream.data.stage_c.c2 gen (GPU) + build -> data/sa/c2_traces.jsonl, data/stage_c/c2_keys.json
#   M1  turnstream.data.stage_c.mixes            -> coldstart_c1_mix, coldstart_c12_mix (b2p + question-first [+ C2])
#   M2  ... mixes b                              -> coldstart_c1b_mix, coldstart_c12b_mix (tick index, late answers)
#   M3  ... mixes t, bi, c12bi                   -> coldstart_c1t_mix, coldstart_c1bi_mix, coldstart_c12bi_mix
#   M4  ... mixes c12di TOK uncapped c12diu; mixes c1di   -> coldstart_c12diu_mix, coldstart_c1diu_mix (aligned pmf)
#   M5  TURNSTREAM_PAUSE_PMF=vad2 ... mixes c1dv TOK      -> coldstart_c12dvu_mix, coldstart_c1dvu_mix (the main line)
# Usage: scripts/data/stage_c.sh GPU [FROM]   (FROM: Q1, Q2 or M1 ... M5; default Q1). M1-M5 run on CPU; TOK is the
#   base model's tokenizer ($TURNSTREAM_BASE_MODEL).
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
GPU=$1; FROM=${2:-Q1}
order="Q1 Q2 M1 M2 M3 M4 M5"; at() { [[ " ${order#*$FROM} " == *" $1 "* || "$1" == "$FROM" ]]; }
if at Q1; then
  for sh in 0 1; do
    CUDA_VISIBLE_DEVICES=$GPU "$VLLM_PYTHON" -m turnstream.data.stage_c.qfirst gen --shard "$sh/2" > "$DATA/qfirst_gen_$sh.log" 2>&1
  done
  "$TRAIN_PYTHON" -m turnstream.data.stage_c.qfirst build
  "$TRAIN_PYTHON" -m turnstream.data.stage_c.qfirst rl_pool
fi
if at Q2; then
  CUDA_VISIBLE_DEVICES=$GPU "$VLLM_PYTHON" -m turnstream.data.stage_c.c2 gen > "$DATA/c2_gen.log" 2>&1
  "$TRAIN_PYTHON" -m turnstream.data.stage_c.c2 build
fi
at M1 && "$TRAIN_PYTHON" -m turnstream.data.stage_c.mixes
at M2 && "$TRAIN_PYTHON" -m turnstream.data.stage_c.mixes b
if at M3; then for c in t bi c12bi; do "$TRAIN_PYTHON" -m turnstream.data.stage_c.mixes $c; done; fi
if at M4; then
  "$TRAIN_PYTHON" -m turnstream.data.stage_c.mixes c12di "$BASE_MODEL" uncapped c12diu
  "$TRAIN_PYTHON" -m turnstream.data.stage_c.mixes c1di
fi
at M5 && TURNSTREAM_PAUSE_PMF=vad2 "$TRAIN_PYTHON" -m turnstream.data.stage_c.mixes c1dv "$BASE_MODEL"
echo "main-line SFT mix: $DATA/sa/coldstart_c1dvu_mix.jsonl"
