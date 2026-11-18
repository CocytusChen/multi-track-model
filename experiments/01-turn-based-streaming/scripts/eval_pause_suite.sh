#!/usr/bin/env bash
# The pause suite (Stages B and C; turnstream.eval.pause_probe, vLLM environment): 9 sets x 2 system prompts, greedy,
# AMI pauses; then the per-directory scores.
#   sets     gsm8k, t7, squad, ifeval, ifeval1, math500 (--max_round 4096), general, qfirst (--max_model_len 16384),
#            qfirst_textw (= --set qfirst --within text --max_model_len 16384: text-like pauses inside the material)
#   prompts  livemind_tp, default_p
# Usage: scripts/eval_pause_suite.sh GPU MODEL OUT_DIR
#   -> OUT_DIR/<sys>_<set>/{records.jsonl, run_info.json, summary.json}
# Environment (defaults are the main line's vad2 suite):
#   TURNSTREAM_PAUSE_PMF   pause pmf: vad2 (default here) | aligned | a path
#   TURNSTREAM_PAUSE_INDEX 1 (default here) for models trained with the tick index "[pause k]" (Stage C cells and
#                          the B4t2 cells); 0 for models with the plain "[pause]" (b2p, B3b)
#   TURNSTREAM_STRIP_WAIT  [wait] (default here): [wait] replies count as silence
#   SYSTEMS, SETS          subsets of the prompts / sets above (space-separated)
#   GPU_MEM                vLLM gpu_memory_utilization (default 0.85)
# The main line: scripts/eval_pause_suite.sh 0 $TURNSTREAM_ROOT/runs/sa_c1dvrl_v3/final $TURNSTREAM_ROOT/runs/sa_c1dvrl_v3/c_pause_vad2
set -euo pipefail
source "$(dirname "$0")/lib.sh"
GPU=$1; M=$2; OUT=$3
export TURNSTREAM_PAUSE_PMF=${TURNSTREAM_PAUSE_PMF:-vad2}
export TURNSTREAM_PAUSE_INDEX=${TURNSTREAM_PAUSE_INDEX:-1}
export TURNSTREAM_STRIP_WAIT=${TURNSTREAM_STRIP_WAIT:-[wait]}
SYSTEMS=${SYSTEMS:-livemind_tp default_p}
SETS=${SETS:-gsm8k t7 squad ifeval ifeval1 math500 general qfirst qfirst_textw}
mkdir -p "$OUT"
dirs=()
for sy in $SYSTEMS; do
  for st in $SETS; do
    case $st in
      math500)      args=(--set math500 --max_round 4096) ;;
      qfirst)       args=(--set qfirst --max_model_len 16384) ;;
      qfirst_textw) args=(--set qfirst --within text --max_model_len 16384) ;;
      *)            args=(--set "$st") ;;
    esac
    d=$OUT/${sy}_$st
    if [ -s "$d/records.jsonl" ]; then echo "skip $d (records exist)"; dirs+=("$d"); continue; fi
    mkdir -p "$d"
    CUDA_VISIBLE_DEVICES=$GPU "$VLLM_PYTHON" -m turnstream.eval.pause_probe run --model "$M" "${args[@]}" --sys "$sy" \
      --pauses ami --gpu_mem "${GPU_MEM:-0.85}" --out "$d" > "$d.log" 2>&1
    dirs+=("$d")
  done
done
# math500 is scored with math_verify (training environment); the other sets in the vLLM environment
for d in "${dirs[@]}"; do
  py=$VLLM_PYTHON; [[ $d == *_math500 ]] && py=$TRAIN_PYTHON
  "$py" -m turnstream.eval.pause_probe score --out "$d" >> "$d.log" 2>&1
done
echo "done: ${#dirs[@]} runs in $OUT"
