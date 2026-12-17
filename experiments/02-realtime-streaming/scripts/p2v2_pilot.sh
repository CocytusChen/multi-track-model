#!/usr/bin/env bash
# P2v2 pilot run : one pilot cell file through the P2 teacher pipeline (rtstream.p2_build --specs, then
# p2_clean, p2_audit, clean_eval), with the 8B teacher and the P2 full-scale settings of its task.
# Usage: [TEACHER=8b|32b|PATH] [GPU_MEM=0.85] [BRIDGE=1|SHADOW=1] scripts/p2v2_pilot.sh SPECS.jsonl NAME GPU [LIMIT]
#   GPU    one id, or a list "a,b" (tensor parallel over the listed GPUs, RT_TP; the 32B teacher pilot)
#   TEACHER 8b (default, Qwen3-8B), 32b (Qwen3-32B, on disk), q38 (Qwen3.8-27B-FP8: bridge + text only), or a path; BRIDGE=1 for a teacher with another
#          vocabulary (rtstream.bridge); SHADOW=1 counts the bridge conversion on the direct outputs (parity test)
#   SPECS  a pilot cell file (data/p2v2/pilot_v6/pilot_*.jsonl or a rewriter arm); one task per file
#   LIMIT  only the first LIMIT specs (smoke); output NAME_smokeLIMIT
# Writes $RTSTREAM_ROOT/runs/p2v2_pilot/NAME/ (raw), NAME_clean/ (+ audit.json, eval.json), NAME.log, and NAME/DONE last.
# Never overwrites: an existing output without DONE stops the run.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$E_DIR"
SP=$1; NAME=$2; G=$3; LIM=${4:-0}
F=$RTSTREAM_ROOT/runs/p2v2_pilot; mkdir -p "$F"
PY="$VLLM_PYTHON"
NTP=$(echo "$G" | tr ',' '\n' | wc -l)
# Keep searchable directories on PATH for the CUDA compiler probe. RT_ENFORCE_EAGER enables eager inference.
PATH=$(echo "$PATH" | tr ':' '\n' | while read -r d; do [ -n "$d" ] && [ -d "$d" ] && [ -x "$d" ] && printf '%s:' "$d"; done); export PATH=${PATH%:}
[ "$LIM" != 0 ] && NAME=${NAME}_smoke$LIM
OUT=$F/$NAME
[ -e "$OUT/DONE" ] && { echo "$NAME already done"; exit 0; }
[ -e "$OUT" ] && { echo "$OUT exists without DONE: look at it before rerunning"; exit 1; }
# the spec pre-flight check (required fields and values per task, the context margin); a failing cell
# does not start (rc 5, no output dir)
TASK0=$(python3 -c "import json,sys; print(json.loads(open(sys.argv[1]).readline())['task'])" "$SP")
python3 analysis/exp02/spec_preflight.py "$TASK0" "$SP" "$LIM" > "$F/$NAME.preflight.log" 2>&1 \
    || { echo "$NAME: spec preflight FAILED (see $F/$NAME.preflight.log)"; exit 5; }   # (p2_build truncates NAME.log)
case ${TEACHER:-8b} in
  8b) TP_PATH=$(rtstream_snapshot 8B) || exit $? ;;
  32b) TP_PATH=$(rtstream_snapshot 32B) || exit $? ;;
  32bfp8) TP_PATH=$(rtstream_snapshot 32B) || exit $?; export RT_QUANT=fp8 ;;
  q38) TP_PATH=$(rtstream_snapshot FP8) || exit $?; export RT_TEXT_ONLY=1 BRIDGE=1 ;;
  *) TP_PATH=$TEACHER ;;
esac
mkdir -p "$OUT"
# REF_CACHE: a verified reference-thinking cache (entries only for identical reference prompts) copied into the cell
[ -n "${REF_CACHE:-}" ] && cp "$REF_CACHE" "$OUT/ref_think.json"
TASK=$(python3 -c "import json,sys; print(json.loads(open(sys.argv[1]).readline())['task'])" "$SP")
python3 - "$SP" "$LIM" "$OUT/specs.json" <<'EOF'
import json, sys
xs = [json.loads(l) for l in open(sys.argv[1])]
assert len({x["task"] for x in xs}) == 1, "one task per pilot file"
n = int(sys.argv[2])
json.dump(xs[:n] if n else xs, open(sys.argv[3], "w"))
EOF
case $TASK in
  dolly) FMTENV="RT_CLEAN5=1 RT_RELAYOUT2=1 RT_EARLYCUE=1 RT_FINALREPLY=1" ;;
  lmath) FMTENV="RT_CLEAN5=1 RT_RELAYOUT2=1" ;;      # (P2): as the old gsm8k / null math rebuild
  corr)  FMTENV="RT_CORRVAL=1 RT_CLEAN5=1 RT_RELAYOUT2=1 RT_HALFSENT=1 RT_HALFSENT_JOINS=all RT_FILLSPAN=1" ;;
  gsm8k|null) FMTENV="RT_CLEAN5=1 RT_RELAYOUT2=1" ;;   # as the old gsm8k / null math (was none until now)
  *)     FMTENV="" ;;
esac
export CUDA_VISIBLE_DEVICES=$G RT_TP=$NTP RT_BRIDGE=${BRIDGE:-0} RT_BRIDGE_SHADOW=${SHADOW:-0} RT_ARM=A RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_THINK_AFTER=0 RT_SYS4=short RT_REPLY_CUE=1 RT_META4=0 \
       RT_BUDGET=1 RT_LIVE_LABEL=1 PYTHONPATH=.
[ -n "$FMTENV" ] && export $FMTENV
# the features each cell must use (rtstream.feature_stats); every flag enabled in the environment is
# checked too. analysis/exp02/pilot_features.py fails the cell (rc 4, no DONE) when an expected feature is off, or a
# feature is on with 0 applications over >= 20 episodes. EXPECT_EXTRA (queue line) adds features.
case $TASK in
  gsm8k|null) EXPECT="strip_box clean5 relayout2 answer_ref_offline2" ;;        # the offline-ref rule
  corr)       EXPECT="strip_box clean5 relayout2 halfsent answer_ref_offline2" ;;
  lmath)      EXPECT="strip_box clean5 relayout2" ;;
  dolly)      EXPECT="clean5 relayout2" ;;
  *)          EXPECT="" ;;
esac
case $TASK in gsm8k|null|corr|lmath) export RT_STRIP_BOX=1 ;; esac   # the box is verification only (p2v2_design.md)
[ "${RT_LMATH_V2:-0}" = 1 ] && EXPECT="$EXPECT lmath_v2 latex_gate_lmath_v2"
EXPECT="$EXPECT ${EXPECT_EXTRA:-}"
"$PY" analysis/exp02/pilot_features.py --pre --expect "$EXPECT" >> "$F/$NAME.log" 2>&1 || { echo "$NAME: expected feature off (see log)"; exit 4; }
"$PY" -m rtstream.p2_build --specs "$OUT/specs.json" --seed 13 --k 1 --resample_tasks corr,gsm8k,null,dolly,lmath \
    --resample_corr ${RESAMPLE_CORR:-3} --resample_stage4 ${RESAMPLE_STAGE4:-5} --gpu_mem ${GPU_MEM:-0.85} --teacher "$TP_PATH" --out "$OUT" > "$F/$NAME.log" 2>&1 || exit $?
"$PY" -m rtstream.p2_clean "$OUT" >> "$F/$NAME.log" 2>&1 || exit $?
"$PY" -m rtstream.p2_audit "${OUT}_clean" > "${OUT}_clean/audit.json" 2>> "$F/$NAME.log" || exit $?
N=$(python3 -c "import json; print(json.load(open('$OUT/run_info.json'))['specs'])")
"$PY" analysis/exp02/clean_eval.py "${OUT}_clean" --specs "$N" 2>> "$F/$NAME.log" | tail -1 > "${OUT}_clean/eval.json" || exit $?
"$PY" analysis/exp02/pilot_features.py "$OUT" --expect "$EXPECT" --out "${OUT}_clean/features.json" >> "$F/$NAME.log" 2>&1 \
    || { echo "$NAME: feature check FAILED (${OUT}_clean/features.json)"; exit 4; }
touch "$OUT/DONE"
echo "$NAME done"
