#!/usr/bin/env bash
# Stage A training data (docs/method.md): per-round causal generation (L2s-t) on the GSM8K train and event CF
# groups, then the prompt and general-data steps up to the Stage A SFT mix tx4wx.
#   S1  turnstream.data.stage_a.causal_gen --level l2s_t, 2 shards, k 4 (GPU)      -> data/sa/l2s_t_s{0,1}.*
#   S2  turnstream.data.stage_a.l2_mix --level l2s_t --rule none (stop if < 500 plain math traces)
#                                                                                   -> data/sa/coldstart_l2s_t_mix.jsonl
#   S3  turnstream.data.stage_a.prompt_mix --cell tx                               -> coldstart_l2s_tx_mix.jsonl
#   S4  turnstream.data.stage_a.general_one_round gen (GPU) + build (Dolly)        -> tx2_gen.jsonl, coldstart_l2s_tx2_mix.jsonl
#   S5  turnstream.data.stage_a.tx_mixes gen (GPU) + build                         -> tx3_math1.jsonl, tx3_genm.jsonl, coldstart_l2s_tx3_mix.jsonl
#   S6  turnstream.data.stage_a.tx_mixes build4, build4w, build4wx                 -> coldstart_l2s_tx4wx_mix.jsonl
# Usage: scripts/data/gen_stage_a.sh GPU [FROM]   (FROM: the first step to run, S1 ... S6; default S1)
#   The GPU steps sample with vLLM, so regenerated traces differ from the released ones; starting at S3 with the
#   released coldstart_l2s_t_mix.jsonl (and at S6 with the released tx2 / tx3 generations) rebuilds the rest on CPU.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
GPU=$1; FROM=${2:-S1}
SA=$DATA/sa; mkdir -p "$SA"
G=$DATA/cf/gsm8k_train/groups.jsonl,$DATA/cf/events_train/groups.jsonl
at() { [[ "$1" > "$FROM" || "$1" == "$FROM" ]]; }  # run step $1 if it is at or after FROM
if at S1; then
  for sh in 0 1; do
    CUDA_VISIBLE_DEVICES=$GPU "$VLLM_PYTHON" -m turnstream.data.stage_a.causal_gen --groups "$G" --out "$SA/l2s_t_s$sh" \
      --shard "$sh/2" --k 4 --level l2s_t > "$SA/l2s_t_s$sh.log" 2>&1
  done
fi
if at S2; then
  "$TRAIN_PYTHON" -m turnstream.data.stage_a.l2_mix --level l2s_t --rule none
  n=$("$TRAIN_PYTHON" -c "import json; print(json.load(open('$SA/coldstart_l2s_t_mix.stats.json')).get('plain_kept', 0))")
  [ "$n" -ge 500 ] || { echo "plain math traces $n < 500: stop" >&2; exit 1; }
fi
at S3 && "$TRAIN_PYTHON" -m turnstream.data.stage_a.prompt_mix --cell tx
if at S4; then
  CUDA_VISIBLE_DEVICES=$GPU "$VLLM_PYTHON" -m turnstream.data.stage_a.general_one_round gen > "$SA/tx2_gen.log" 2>&1
  "$TRAIN_PYTHON" -m turnstream.data.stage_a.general_one_round build
fi
if at S5; then
  CUDA_VISIBLE_DEVICES=$GPU "$VLLM_PYTHON" -m turnstream.data.stage_a.tx_mixes gen > "$SA/tx3_gen.log" 2>&1
  "$TRAIN_PYTHON" -m turnstream.data.stage_a.tx_mixes build
fi
if at S6; then
  for c in build4 build4w build4wx; do "$TRAIN_PYTHON" -m turnstream.data.stage_a.tx_mixes $c; done
fi
echo "Stage A mix: $SA/coldstart_l2s_tx4wx_mix.jsonl"
