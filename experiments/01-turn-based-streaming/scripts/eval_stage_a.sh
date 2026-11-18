#!/usr/bin/env bash
# Stage A eval suite for one layout E checkpoint (docs/method.md):
#   CF GSM8K test (400 items x <= 2 splits), CF T7 events (300 O1 items x endq / mid), CF SQuAD (253 groups),
#   plain MATH500 in layout E (generated in the vLLM environment, scored with math_verify in the training
#   environment), retention MMLU + one-round IFEval (lm-eval; scripts/eval_retention.sh).
# Usage: [SYS=livemind_t] scripts/eval_stage_a.sh GPU MODEL_DIR OUT_DIR [PARTS]   (PARTS default: cf,math500,retention)
#   SYS: the system prompt of the model's training data (default "default"; L2s-t cold starts: livemind_t,
#     tx4w / tx4wx models: livemind_tw)
#   MAXR: round cap of non-final rounds (default 1024); MAXF: cap of the final round (default: cf_eval 1536,
#     plain_eval 2048)
#   CF_SETS: the CF sets to run (default "gsm8k t7 squad")
#   PARTS may include "stream": streaming IFEval (turnstream.eval.stream_ifeval) under SYS and under the default
#   prompt -> OUT/stream_ifeval_<sys>/
# [wait] models are evaluated with TURNSTREAM_STRIP_WAIT=[wait] (the [wait] reply text counts as silence).
set -euo pipefail
source "$(dirname "$0")/lib.sh"
GPU=$1; M=$2; OUT=$3; PARTS=${4:-cf,math500,retention}
D=$DATA/cf; mkdir -p "$OUT"; MAXR=${MAXR:-1024}
VPY=(env CUDA_VISIBLE_DEVICES="$GPU" "$VLLM_PYTHON")
CF_SETS=${CF_SETS:-gsm8k t7 squad}
MF=(); [ -n "${MAXF:-}" ] && MF=(--max_final "$MAXF")
cf() {  # set groups n_items max_splits
  [[ " $CF_SETS " == *" $1 "* ]] || return 0
  "${VPY[@]}" -m turnstream.eval.cf_eval --model "$M" --groups "$D/$2/groups.jsonl" --out "$OUT/cf_$1" --n_items "$3" \
    --max_splits "$4" --sys "${SYS:-default}" --max_round "$MAXR" "${MF[@]}" > "$OUT/cf_$1.log" 2>&1
}
if [[ $PARTS == *cf* ]]; then
  cf gsm8k gsm8k_test 400 2
  cf t7 t7 300 2
  cf squad squad 300 1
fi
if [[ $PARTS == *math500* ]]; then
  "${VPY[@]}" -m turnstream.eval.plain_eval run --model "$M" --task math500 --out "$OUT/math500" --sys "${SYS:-default}" \
    --max_round "$MAXR" "${MF[@]}" > "$OUT/math500.log" 2>&1
  "$TRAIN_PYTHON" -m turnstream.eval.plain_eval score --out "$OUT/math500" >> "$OUT/math500.log" 2>&1
fi
if [[ $PARTS == *stream* ]]; then
  for sy in $(echo "${SYS:-default}" default | tr ' ' '\n' | sort -u); do
    "${VPY[@]}" -m turnstream.eval.stream_ifeval run --model "$M" --out "$OUT/stream_ifeval_$sy" --sys "$sy" \
      > "$OUT/stream_ifeval_$sy.log" 2>&1
    "${VPY[@]}" -m turnstream.eval.stream_ifeval score --out "$OUT/stream_ifeval_$sy" >> "$OUT/stream_ifeval_$sy.log" 2>&1
    test -s "$OUT/stream_ifeval_$sy/summary.json"
  done
fi
if [[ $PARTS == *retention* ]]; then
  scripts/eval_retention.sh "$GPU" "$M" "$OUT/retention"
fi
echo done > "$OUT/EVAL_DONE"
