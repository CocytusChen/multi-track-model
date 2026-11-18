#!/usr/bin/env bash
# Stage A GRPO on layout E (outcome reward on CF groups; docs/method.md): 150 steps, lambda 0.1, beta 0.02, G 8,
# 64 groups per step on the math + event train CF groups; greedy CF evals (GSM8K test, T7, SQuAD) through the worker
# after steps 50 / 100 / 150; round cap 1024. The final goes to $TURNSTREAM_ROOT/runs/RUN/final; then the Stage A
# suite (MATH500, retention, CF T7 with records) runs on it into RUN/final_eval.
# Usage: [SYS=livemind_t] scripts/grpo_cf.sh ROLL_GPU TRAIN_GPU RUN INIT MODE [turnstream.train.grpo args ...]
#   MODE: cf | replay | cfpert (cf with perturb branches in the math branch set: the CF-perturb sensitivity cell)
#   SYS: the system prompt of the start model's training data (default "default"); RL_SEED (default 0)
# Stage A cell (sa_g_l2stx4wx_cf):
#   TURNSTREAM_STRIP_WAIT=[wait] SYS=livemind_tw scripts/grpo_cf.sh 0 1 sa_g_l2stx4wx_cf \
#     $TURNSTREAM_ROOT/runs/sa_e_l2stx4wx/final cf
set -euo pipefail
source "$(dirname "$0")/lib.sh"
RG=$1; TG=$2; RUN=$3; INIT=$4; MODE=$5; shift 5
D=$DATA/cf
GRP=$D/gsm8k_train/groups.jsonl,$D/events_train/groups.jsonl
M=$MODE; SRCS="real q"; [ "$MODE" = cfpert ] && { M=cf; SRCS="real q perturb"; }
FINAL=$RUNS/$RUN/final
# shellcheck disable=SC2086
scripts/grpo.sh "$RG" "$TG" "$RUN" "$INIT" "$GRP" --mode $M --srcs $SRCS --G 8 --groups_per_step 64 --steps 150 \
  --lr 1e-6 --beta 0.02 --lam 0.1 --sys "${SYS:-default}" --max_round 1024 --eval_at 50 100 150 \
  --eval_sets gsm8k=$D/gsm8k_test/groups.jsonl:400:2 t7=$D/t7/groups.jsonl:300:2 squad=$D/squad/groups.jsonl:300:1 \
  --save_final --final_dir "$FINAL" --seed "${RL_SEED:-0}" "$@"
# T7 again on the final weights, with records (pre-split claim classes: turnstream/eval/claims.py)
SYS=${SYS:-default} CF_SETS=t7 scripts/eval_stage_a.sh "$TG" "$FINAL" "$RUNS/$RUN/final_eval" math500,retention,cf
