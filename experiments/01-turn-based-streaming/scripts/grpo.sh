#!/usr/bin/env bash
# One GRPO run on layout E: the rollout worker (vLLM environment) on ROLL_GPU, the trainer (training environment)
# on TRAIN_GPU; they talk through files in a control directory.
# Usage: scripts/grpo.sh ROLL_GPU TRAIN_GPU RUN INIT GROUPS [turnstream.train.grpo args ...]
#   INIT: the start model (an SFT final); GROUPS: CF group file(s), comma-separated (required by the trainer's
#   parser; the pause mode --b3 builds its own pools)
#   TURNSTREAM_CTL_DIR (default ${TMPDIR:-/tmp}/turnstream_rl): parent of the control directory (bf16 weight dumps of
#     about 3.4 GB per step; a tmpfs is recommended)
#   WORKER_MAXLEN (default 8192): the worker's context (Stage C question-first episodes: 12288)
#   RL_SEED (default 0): the worker's vLLM seed (pass the same --seed to the trainer; grpo_pause.sh / grpo_cf.sh do)
# The worker stops when the trainer writes CTL/STOP (also written here if the trainer fails).
set -euo pipefail
source "$(dirname "$0")/lib.sh"
RG=$1; TG=$2; RUN=$3; INIT=$4; GRP=$5; shift 5
OUT=$RUNS/$RUN
CTL=${TURNSTREAM_CTL_DIR:-${TMPDIR:-/tmp}/turnstream_rl}/$RUN
mkdir -p "$OUT"; rm -rf "$CTL"; mkdir -p "$CTL"
CUDA_VISIBLE_DEVICES=$RG "$VLLM_PYTHON" -m turnstream.train.worker --model "$INIT" --ctl "$CTL" --seed "${RL_SEED:-0}" \
  --max_model_len "${WORKER_MAXLEN:-8192}" > "$OUT/worker.log" 2>&1 &
WPID=$!
rc=0
CUDA_VISIBLE_DEVICES=$TG "$TRAIN_PYTHON" -m turnstream.train.grpo --init "$INIT" --groups "$GRP" --out "$OUT" --ctl "$CTL" \
  "$@" > "$OUT/train.log" 2>&1 || rc=$?
echo stop > "$CTL/STOP"
wait "$WPID" || true
rm -rf "$CTL"
exit $rc
