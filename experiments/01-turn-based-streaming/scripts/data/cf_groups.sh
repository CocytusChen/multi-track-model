#!/usr/bin/env bash
# Counterfactual (CF) groups and operator items (docs/method.md): the eval sets gsm8k (GSM8K test), t7 and squad, and
# the RL / generation sources gsm8k_train and events_train. Steps per set:
#   gsm8k_train, gsm8k_test   turnstream.data.cf.gsm8k_groups -> fill q (base-model continuations) -> fill tgt
#   events_train              turnstream.data.operator_items (GSM8K train corrections; the held-out null items need
#                             the shipped T7 items) -> turnstream.data.cf.event_groups -> fill tgt --no_think
#   t7                        turnstream.data.cf.t7_groups (shipped T7 items + null items) -> fill tgt
#   squad                     turnstream.data.cf.squad_items -> turnstream.data.cf.squad_groups -> fill q -> fill tgt
# fill tgt reuses the precomputed a_tgt values of the released CF groups when SHIPPED_CF (a directory with
# <set>/groups.jsonl of the released data) is set; otherwise every a_tgt is regenerated with turnstream.prompts.gsm8k_user
# (regenerated values can differ from the released ones). The training sets get no thinking-mode answer (--no_think).
# Usage: [SHIPPED_CF=DIR] scripts/data/cf_groups.sh GPU [SET ...]   (default: all five sets; vLLM environment, GPU)
#   -> $TURNSTREAM_ROOT/data/cf/<set>/groups.jsonl (+ r4/items.jsonl, t7/null_items.jsonl, eval/squad_items.jsonl)
# The T7 O1 items ($TURNSTREAM_ROOT/data/t7/o1_items.jsonl) are released data (docs/data.md, T7); they are not rebuilt.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
GPU=$1; shift
SETS=${*:-gsm8k_train gsm8k_test events_train t7 squad}
VPY=(env CUDA_VISIBLE_DEVICES="$GPU" "$VLLM_PYTHON")
tgt() {  # set in out [--no_think]
  local s=$1 in=$2 out=$3; shift 3
  local from=(); [ -n "${SHIPPED_CF:-}" ] && from=(--a_tgt_from "$SHIPPED_CF/$s/groups.jsonl")
  "${VPY[@]}" -m turnstream.data.cf.fill tgt --groups "$in" --out "$out" "${from[@]}" "$@" > "${out%.jsonl}_tgt.log" 2>&1
}
for s in $SETS; do
  D=$DATA/cf/$s; mkdir -p "$D"
  case $s in
    gsm8k_train|gsm8k_test)
      "$VLLM_PYTHON" -m turnstream.data.cf.gsm8k_groups --split "${s#gsm8k_}" --out "$D/groups_perturb.jsonl" > "$D/groups_perturb.log" 2>&1
      "${VPY[@]}" -m turnstream.data.cf.fill q --groups "$D/groups_perturb.jsonl" --out "$D/groups_q.jsonl" > "$D/fill_q.log" 2>&1
      NT=(); [ "$s" = gsm8k_train ] && NT=(--no_think)
      tgt "$s" "$D/groups_q.jsonl" "$D/groups.jsonl" "${NT[@]}" ;;
    events_train)
      mkdir -p "$DATA/r4" "$DATA/t7"
      "$VLLM_PYTHON" -m turnstream.data.operator_items --out "$DATA/r4/items.jsonl" --null_test_out "$DATA/t7/null_items.jsonl" \
        --t7_items "$DATA/t7/o1_items.jsonl" > "$DATA/r4/items.log" 2>&1
      "$VLLM_PYTHON" -m turnstream.data.cf.event_groups --out "$D/groups_events.jsonl" > "$D/groups_events.log" 2>&1
      tgt "$s" "$D/groups_events.jsonl" "$D/groups.jsonl" --no_think ;;
    t7)
      "$VLLM_PYTHON" -m turnstream.data.cf.t7_groups --out "$D/groups_events.jsonl" > "$D/groups_events.log" 2>&1
      tgt "$s" "$D/groups_events.jsonl" "$D/groups.jsonl" ;;
    squad)
      mkdir -p "$DATA/eval"
      "$VLLM_PYTHON" -m turnstream.data.cf.squad_items --out "$DATA/eval/squad_items.jsonl" > "$DATA/eval/squad_items.log" 2>&1
      "$VLLM_PYTHON" -m turnstream.data.cf.squad_groups --out "$D/groups_perturb.jsonl" > "$D/groups_perturb.log" 2>&1
      "${VPY[@]}" -m turnstream.data.cf.fill q --groups "$D/groups_perturb.jsonl" --out "$D/groups_q.jsonl" > "$D/fill_q.log" 2>&1
      tgt "$s" "$D/groups_q.jsonl" "$D/groups.jsonl" ;;
    *) echo "unknown set $s" >&2; exit 2 ;;
  esac
  echo "cf $s: $D/groups.jsonl"
done
