#!/usr/bin/env bash
# One SFT run (turnstream.train.sft, training environment); global batch 64 via gradient accumulation.
# Usage: scripts/train_sft.sh GPUS RUN TRACES [turnstream.train.sft args ...]
#   GPUS: one id (single process) or a comma-separated list (torchrun, one process per GPU)
#   TRACES: the SFT mix (a trace jsonl, e.g. $TURNSTREAM_ROOT/data/sa/coldstart_c1dvu_mix.jsonl)
#   -> $TURNSTREAM_ROOT/runs/RUN/{final, train.log, run_info.json, train_log.jsonl}
# The pause pmf of the renderer follows TURNSTREAM_PAUSE_PMF (vad2 for the main line; unset = aligned).
# The main line:
#   TURNSTREAM_PAUSE_PMF=vad2 scripts/train_sft.sh 0 sa_e_c1dv $TURNSTREAM_ROOT/data/sa/coldstart_c1dvu_mix.jsonl \
#     --layout event --placement asap --epochs 3 --max_steps 345 --lr_scheduler cosine
set -euo pipefail
source "$(dirname "$0")/lib.sh"
GPUS=$1; RUN=$2; TRACES=$3; shift 3
OUT=$RUNS/$RUN
mkdir -p "$OUT"
N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
if [ "$N" -gt 1 ]; then
  LAUNCH=("$TRAIN_PYTHON" -m torch.distributed.run --standalone --nproc_per_node "$N")
else
  LAUNCH=("$TRAIN_PYTHON")
fi
CUDA_VISIBLE_DEVICES=$GPUS "${LAUNCH[@]}" -m turnstream.train.sft --traces "$TRACES" --model "$BASE_MODEL" \
  --out "$OUT" --micro_batch 8 --global_batch 64 --workers 2 "$@" > "$OUT/train.log" 2>&1
