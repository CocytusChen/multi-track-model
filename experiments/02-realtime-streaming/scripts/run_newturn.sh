#!/usr/bin/env bash
# New-turn protocol for finished items : items of an R4c eval run whose model emitted <|im_end|> before
# the event arrived are re-decoded with interaction_eval --new_turn MODE (message | continue); records go to
# <cond>_nt<MODE>/ next to the original. Analysis merges them by id (event_report). Conditions as run_r4c_eval.sh
# (O3-commit excluded: its correction arrives inside the model's final line).
# Usage: scripts/run_newturn.sh GPU NAME RUN [MODE]   (MODE default message)
set -e
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$E_DIR"
GPU=$1; NAME=$2; RUN=$3; MODE=${4:-message}; O3MSG=${O3MSG:-second}
export PYTHONPATH=$PWD
M=$RTSTREAM_ROOT/runs/$RUN/final; O=$RTSTREAM_ROOT/data/t7/eval/$NAME
I7=$RTSTREAM_ROOT/data/t7/o1_items.jsonl; IN=$RTSTREAM_ROOT/data/t7/null_items.jsonl
run() {  # tag items op delta rho [extra]
  local src=$O/$1/records.jsonl d=$O/$1_nt$MODE
  [ -f $src ] || return 0
  [ -f $d/summary.json ] && return 0
  local n=$(python -c "import json,sys; print(sum(1 for l in open(sys.argv[1]) if (lambda r: r.get('t_corr') is not None and r['latency'].get('T_done') is not None and r['latency']['T_done'] < r['t_corr'])(json.loads(l))))" $src)
  [ "$n" -gt 0 ] || return 0
  mkdir -p $d
  CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 "$TRAIN_PYTHON" -m smodel.eval.interaction_eval --model $M --kind ms \
    --layout ms_dense --op $3 --delta $4 --rho $5 --items $2 --out $d --batch_size 32 --new_turn $MODE \
    --only_finished $src "${@:6}" > $d/log 2>&1
}
for rho in 1.0 0.1; do
  for op in o1_mid o1_endq; do run ${op}_d0_rho$rho $I7 $op 0 $rho; done
  run o3_d80_rho$rho $I7 o3 80 $rho --o3_msg $O3MSG
  for op in o1_mid o1_endq; do run null_${op}_d0_rho$rho $IN $op 0 $rho; done
  run null_o3_d80_rho$rho $IN o3 80 $rho --o3_msg $O3MSG
done
