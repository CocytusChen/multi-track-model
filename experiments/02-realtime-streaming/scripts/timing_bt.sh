#!/usr/bin/env bash
# Boundary teacher with W2 export and SFT settings. Run from a snapshot, one phase per call.
# W2 rates: 2.81 GPU-h for 31,806 rows × 3 epochs and 1.02 GPU-h for the full read.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$E_DIR"
B17="$RTSTREAM_ROOT/runs/timing"
B18="$B17/b18"
R="$B17/b30"
VPY="$VLLM_PYTHON"
SPY="$TRAIN_PYTHON"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TMPDIR="$R/scratch"
export XDG_CACHE_HOME="$TMPDIR/xdg" VLLM_CACHE_ROOT="$TMPDIR/vllm" TRITON_CACHE_DIR="$TMPDIR/triton"
export XDG_CONFIG_HOME="$TMPDIR/config" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export RT_ARM=A RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_THINK_AFTER=0 RT_SYS4=short
export RT_REPLY_CUE=1 RT_META4=0 RT_BUDGET=1 RT_LIVE_LABEL=1 RT_FMT=0
export RT_CLEAN5=1 RT_RELAYOUT2=1 RT_EARLYCUE=1 RT_FINALREPLY=1 RT_JOIN_DIGIT=1 RT_JOIN_LETTER=1
export RT_STRIP_BOX=1 RT_STRIP_BOX_ALL=1 RT_STRIP_BOX_THINK=1
mkdir -p "$TMPDIR/home"

gpu() {
    CUDA_VISIBLE_DEVICES="${GPUS:?run via gpujob3}" env HOME="$TMPDIR/home" "$@"
}
cpu() {
    CUDA_VISIBLE_DEVICES="" env HOME="$TMPDIR/home" "$@"
}

case "${1:?export, sft or eval (includes scoring)}" in
    export)
        test ! -e "$R/export_bt4"
        test ! -e "$R/coherence_sample_b30.jsonl"
        cpu "$VPY" -m analysis.exp02.p3v3_mix_export --out "$R/export_bt4" \
            --timing-policy "$B18/replanned" --timing-resumed "$B18"/resume_{0,1,2,3}/accepted.jsonl \
            --timing-no-wait --timing-unrun-ok --timing-splice sleep5_mix:1.0 --timing-sl-branches \
            --timing-boundary-open 1.4 --timing-boundary-trim --timing-boundary-b30
        cp "$R/export_bt4/coherence_sample_b30.jsonl" "$R/coherence_sample_b30.jsonl"
        ;;
    sft)
        cpu "$VPY" - "$R/export_bt4/timing_export_report.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    report = json.load(stream)
if not report["gates"]["ok"] or report["preview"]:
    raise SystemExit("Timing export gates failed")
boundary = report["boundary_open"]
if not boundary["b30"] or not boundary["per_opening_gate"]["ok"]:
    raise SystemExit("B30 boundary per-opening gate failed")
PY
        test ! -e "$R/sft_bt_s0"
        [[ "${GPUS:?run via gpujob3}" != *,* ]] || exit 2
        nvidia-smi
        gpu "$SPY" -m smodel.train --p2_examples "$R/export_bt4/arm_S/train.jsonl" \
            --model "$RTSTREAM_ROOT/runs/rt_base_markers" --out "$R/sft_bt_s0" \
            --open_w 0 --ts_w 1 --layout event --max_len 12288 --epochs 3 --micro_batch 8 --global_batch 64 \
            --backbone_lr 1e-5 --head_lr 1e-5 --warmup_ratio 0.1 --lr_scheduler cosine --weight_decay 1e-4 \
            --max_grad_norm 0.5 --seed 0 --workers 2
        test -s "$R/sft_bt_s0/done.json"
        test -s "$R/sft_bt_s0/final/config.json"
        cp "$R/sft_bt_s0/done.json" "$R/sft_bt_s0/final/DONE"
        ;;
    eval)
        [[ "${GPUS:?run via gpujob3}" != *,* ]] || exit 2
        nvidia-smi
        unset SUITES TIMING_READ_DAGGER1
        export TIMING_READ_TMPDIR="$TMPDIR/read"
        exec bash scripts/timing_rl_readck.sh "$R" sft_bt_s0/final read
        ;;
    *)
        printf 'Unknown phase %s\n' "$1" >&2
        exit 2
        ;;
esac
