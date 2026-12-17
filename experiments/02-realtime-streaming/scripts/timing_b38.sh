#!/usr/bin/env bash
# B38 native survival. GPU phases run under gpujob3 with one assigned index.
# Unrestricted native order: smoke -> smoke-precision (also after failure) -> read.
# A failed v2 smoke requires diagnosis. No accept-smoke or read in that case.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." || exit $?
timing="$RTSTREAM_ROOT/runs/timing"
out="$timing/b38"
py="$VLLM_PYTHON"
phase="${1:?B38 phase required}"
arm="${2:-}"
if [[ -v B38_AMENDMENT || -v B38_AMENDMENT_SHA256 ]]; then
    if [[ -z "${B38_AMENDMENT:-}" || -z "${B38_AMENDMENT_SHA256:-}" ]]; then
        echo "B38_AMENDMENT and B38_AMENDMENT_SHA256 must be supplied together" >&2
        exit 2
    fi
    export B38_AMENDMENT B38_AMENDMENT_SHA256
fi
if [[ "$phase" == gates && "$arm" == --bias-grid ]]; then arm=""; fi
scratch="$out/b38/scratch"
if [[ "$phase" == smoke-rule-controls ]]; then
    if [[ $# == 3 && "$arm" == --out && -n "$3" ]]; then
        scratch="$3/scratch"
    elif [[ $# != 1 ]]; then
        echo "Expected smoke-rule-controls [--out DIR]" >&2
        exit 2
    fi
    arm=""
fi
case "$phase:$arm" in
    smoke-rule-controls:) ;;
    smoke-precision:*|smoke-precision-summary:*)
        [[ $# -ge 2 && ( "$phase" == smoke-precision-summary || $# == 2 ) ]] || exit 2
        for candidate in "${@:2}"; do
            case "$candidate" in
                N1|N1c|N1d|N1d160|N1m) ;;
                *) echo "Precision requires an unrestricted B38 native arm" >&2; exit 2 ;;
            esac
        done ;;
    gates:|n1d-select:|ce-split:|extract:BT|calibrate:N[12]|trajectory-gates:N[12][cm]|trajectory-gates:N1d|trajectory-gates:N1d160) ;;
    extract-heldout:BT|extract-heldout:N1c|extract-heldout:N1d|extract-heldout:N1d160|labels:N1d|conflict-causes:N1d) ;;
    gates:*|n1d-select:*|ce-split:*|trajectory-gates:*|calibrate:*|extract-heldout:*|labels:*|conflict-causes:*) echo "Invalid B38 arm for $phase" >&2; exit 2 ;;
    *:N1|*:N2|*:N1c|*:N1d|*:N1d160|*:N1m|*:N2c|*:N2m) ;;
    *) echo "Expected a B38 native arm, BT for extract, or gates/n1d-select/ce-split without an arm" >&2; exit 2 ;;
esac
root="$out/$arm"
checkpoint=final
suffix=""
if [[ -n "${B38_CKPT:-}" ]]; then
    [[ "$B38_CKPT" =~ ^step[1-9][0-9]*$ && "$arm" != BT ]] || { echo "Expected B38_CKPT=stepN for a trained arm" >&2; exit 2; }
    case "$phase" in
        extract|extract-heldout|gates|smoke|smoke-diagnose|smoke-precision|accept-smoke|read|checks) ;;
        *) echo "B38_CKPT is unsupported for $phase" >&2; exit 2 ;;
    esac
    suffix="_$B38_CKPT"
    checkpoint="ckpt$suffix"
fi
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="$scratch" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
export HOME="$TMPDIR/home" HF_HOME="$TMPDIR/hf" XDG_CACHE_HOME="$TMPDIR/xdg" XDG_CONFIG_HOME="$TMPDIR/config"
export VLLM_CACHE_ROOT="$TMPDIR/vllm" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 RT_SENT=punkt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset RT_R_BIAS RT_DECISION_HEAD RT_HEAD_TURN_ONLY RT_DECISION_QUERY RT_DECISION_POINTS_ONLY RT_NATIVE_RESTRICTED
case "$phase:$arm" in
    smoke:N2*|smoke-diagnose:N2*|accept-smoke:N2*|read:N2*|checks:N2*)
        if [[ ( "$phase" == read || "$arm" != N2 ) && "${B38_N2_DECODE:-}" != restricted_native ]]; then
            echo "$arm $phase requires B38_N2_DECODE=restricted_native" >&2
            exit 2
        fi
        export RT_NATIVE_RESTRICTED=1 ;;
esac
mkdir -p "$HOME" || exit $?
cpu() {
    CUDA_VISIBLE_DEVICES="" "$py" "$@" || exit $?
}
assigned_gpu() {
    [[ "${GPUS:?run via gpujob3}" =~ ^[0-9]+$ ]] || exit 2
    nvidia-smi -i "$GPUS" || exit $?
    CUDA_VISIBLE_DEVICES="$GPUS" "$@" || exit $?
}
gpu() {
    assigned_gpu "$py" -m "$@" || exit $?
}

reader=analysis.exp02.timing_b38_read
read_name=read
unset RT_EXACT_R
# Match the pinned tsample worker settings before registration, smoke and verification.
export RT_STEP_TOPK=20 RT_CONTENT_T=0
if [[ "${B38_CONFIRM_ACROSS_DECODE:-0}" != 0 ]]; then
    if [[ "$B38_CONFIRM_ACROSS_DECODE" != 1 || "$arm" != N1d160 || -n "$suffix" || "${B38_EXACT_R:-}" != 1 ]]; then
        echo "Cross-decode confirmation requires B38_EXACT_R=1 and final N1d160" >&2
        exit 2
    fi
    case "$phase" in
        smoke|smoke-precision|smoke-diagnose|b38report) ;;
        read) [[ "${READ_SEEDS:-}" == "2 3" ]] || { echo "Confirmation requires seeds 2 3" >&2; exit 2; } ;;
        *) echo "Unsupported cross-decode phase. Checks are primary-only." >&2; exit 2 ;;
    esac
fi
case "$phase" in
    smoke|smoke-precision|smoke-diagnose|accept-smoke|read|checks|b38report)
        if [[ "${B38_EXACT_R:-}" == 1 ]]; then
            export RT_EXACT_R=1
            read_name=read_exact
        fi ;;
esac
read_dir="$root/$read_name$suffix"
if [[ "$phase" == diag-extract || "$phase" == diag-gates ]]; then
    step=$(cpu -c 'import json,sys; print(json.load(open(sys.argv[1]))["step"])' "$root/STOPPED_CE.json")
    [[ "$step" =~ ^[1-9][0-9]*$ ]] || exit 2
    diagnostic="$out/diag_${arm}_step${step}/native_feats"
fi
case "$phase" in
    n1d-select)
        cpu -c 'import json,sys
with open(sys.argv[1]) as f:
    selected = json.load(f)["n1d_selection"]["selected"]
if selected not in ("N1d", "N1d160", None):
    sys.exit("Invalid N1d selection")
print("NONE" if selected is None else selected)' "$out/b38gates.json"
        ;;
    conflict-causes)
        cpu -m analysis.exp02.n1d_conflict_causes || exit $?
        ;;
    labels)
        cpu -m analysis.exp02.timing_b38_labels || exit $?
        ;;
    ce-split)
        gpu analysis.exp02.timing_b38_ce_split || exit $?
        ;;
    calibrate|train)
        extra=()
        if [[ "$phase" == calibrate ]]; then extra+=(--calibrate); fi
        if [[ "$arm" == N[12]c || "$arm" == N1d || "$arm" == N1d160 ]]; then extra+=(--s-cap-ratio 0.5); fi
        if [[ "$phase" == train && "$arm" == N[12][cm] && "${B38_TRAJECTORY:-}" == 1 ]]; then
            extra+=(--trajectory-every 10)
        elif [[ "$phase" == train && ( "$arm" == N1d || "$arm" == N1d160 ) && "${B38_TRAJECTORY:-}" == 1 ]]; then
            extra+=(--trajectory-every 20)
        fi
        if [[ "$phase" == train && -n "${B38_SAVE_AT_STEP:-}" ]]; then
            [[ "$B38_SAVE_AT_STEP" != *$'\n'* ]] || exit 2
            read -r -a steps <<< "$B38_SAVE_AT_STEP"
            for step in "${steps[@]}"; do [[ "$step" =~ ^[0-9]+$ ]] || exit 2; done
            extra+=(--save-at-step "${steps[@]}")
        fi
        gpu smodel.train_joint_head --native "$arm" "${extra[@]}" || exit $?
        ;;
    extract|diag-extract|extract-heldout)
        export JOINT_EXTRACT_LAUNCH_GIB="${JOINT_EXTRACT_LAUNCH_GIB:-30}"
        export JOINT_EXTRACT_SHARD_GIB="${JOINT_EXTRACT_SHARD_GIB:-25}"
        extra=()
        if [[ "$phase" == diag-extract ]]; then extra+=(--diagnostic-stopped --out "$diagnostic"); fi
        command=extract-native
        if [[ "$phase" == extract-heldout ]]; then command=extract-heldout; fi
        gpu analysis.exp02.decision_head_joint "$command" --threads 1 --arm-dir "$root" "${extra[@]}" || exit $?
        ;;
    gates|diag-gates|trajectory-gates)
        shift
        if [[ "$phase" != gates ]]; then shift; fi
        if (( $# )) && [[ $# != 4 || "$1" != --bias-grid ]]; then
            echo "Expected --bias-grid MIN MAX STEP" >&2
            exit 2
        fi
        if [[ "$phase" == diag-gates ]]; then set -- --diagnostic "$diagnostic" "$@"; fi
        if [[ "$phase" == trajectory-gates ]]; then set -- --trajectory "$arm" "$@"; fi
        cpu -m analysis.exp02.decision_head_joint gates-native --threads 1 "$@" || exit $?
        ;;
    smoke)
        export VLLM_ENABLE_V1_MULTIPROCESSING=0
        gpu "$reader" smoke "$arm" || exit $?
        ;;
    smoke-diagnose)
        cpu -m "$reader" smoke-diagnose "$arm" || exit $?
        ;;
    smoke-rule-controls)
        cpu -m analysis.exp02.timing_b38_smoke_controls "${@:2}" || exit $?
        ;;
    smoke-precision)
        gpu analysis.exp02.timing_b38_precision "$phase" "$arm" || exit $?
        ;;
    smoke-precision-summary)
        cpu -m analysis.exp02.timing_b38_precision "$@" || exit $?
        ;;
    accept-smoke)
        extra=()
        if [[ -v ACCEPT_WAIVE || -v ACCEPT_WAIVE_REASON ]]; then
            extra+=(--waive "${ACCEPT_WAIVE:?required with ACCEPT_WAIVE_REASON}"
                    --waive-reason "${ACCEPT_WAIVE_REASON:?required with ACCEPT_WAIVE}")
        fi
        if [[ -v ACCEPT_LIMIT_DISCLOSURE ]]; then
            extra+=(--limit-disclosure "$ACCEPT_LIMIT_DISCLOSURE")
        fi
        cpu -m "$reader" accept-smoke "$arm" --approved-by "${ACCEPT_BY:?required}" \
            --reason "${ACCEPT_REASON:?required}" --max-error-limit "${ACCEPT_LIMIT:?required}" \
            --diagnosis "${ACCEPT_DIAGNOSIS:?required}" "${extra[@]}" || exit $?
        ;;
    read|checks)
        extra=()
        if [[ "$phase" == read ]]; then
            export READ_SEEDS="${READ_SEEDS:-0 1}"
            case "$READ_SEEDS" in
                "0 1") ;;
                "2 3") read_dir="$root/${read_name}_s23$suffix"; extra+=(--confirmation) ;;
                *) echo 'B38 read requires READ_SEEDS="0 1" or "2 3"' >&2; exit 2 ;;
            esac
            cpu -m "$reader" verify "$arm" "${extra[@]}" || exit $?
        else
            cpu -m "$reader" checks "$arm" || exit $?
        fi
        digest=$(cpu -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_sha256"])' \
            "$read_dir/prediction.json") || exit $?
        [[ "$digest" =~ ^[0-9a-f]{64}$ ]] || exit 2
        if [[ "$phase" == read ]]; then
            header=$(cpu -c 'import json,sys; print(json.load(open(sys.argv[1])).get("qualification_header", ""))' \
                "$read_dir/prediction.json") || exit $?
            export TIMING_READ_TMPDIR="$TMPDIR/read" TIMING_READ_RESUME=1 TIMING_READ_DETECTOR=v2
            unset TIMING_READ_DAGGER1 TIMING_READ_PILOT SUITES
            [[ "${GPUS:?run via gpujob3}" =~ ^[0-9]+$ ]] || exit 2
            rm -f "$read_dir/full.DONE" || exit $?
            assigned_gpu bash scripts/timing_rl_readck.sh "$root" "$checkpoint" "${read_dir##*/}" || exit $?
            miss_header=$(cpu -m "$reader" misses "$arm" "${extra[@]}") || exit $?
            for detector in v2 v1; do
                result="$read_dir/keep_rule.txt"
                if [[ "$detector" == v1 ]]; then result="$read_dir/keep_rule_v1.txt"; fi
                rc=0
                {
                    if [[ -n "$header" ]]; then printf '%s\n' "$header"; fi
                    printf '%s\n' "$miss_header"
                    CUDA_VISIBLE_DEVICES="" "$py" scripts/timing_rl_gate.py "$read_dir" --full \
                        --detector "$detector" || rc=$?
                } > "$result"
                cat "$result" || exit $?
                if [[ "$rc" != 0 ]]; then
                    [[ "$rc" == 1 ]] && grep -qx 'GATE FAIL' "$result" || exit "$rc"
                fi
            done
            printf '%s\n' "$digest" > "$read_dir/full.DONE" || exit $?
        else
            [[ -s "$read_dir/full.DONE" && "$(<"$read_dir/full.DONE")" == "$digest" ]] || exit 2
            base="$root/$checkpoint"
            mech="$read_dir/mechanism"
            hazard="$read_dir/hazard"
            gpu analysis.exp02.timing_mechanism score --model "$base" \
                --eval-root "$read_dir/eval" --out "$mech/$arm.jsonl" || exit $?
            cpu -m analysis.exp02.timing_mechanism analyse \
                --rows "$arm=$mech/$arm.jsonl" BT="$timing/b30/mechanism/BT.jsonl" --out "$mech" || exit $?
            gpu analysis.exp02.timing_wake_silence --model "$base" \
                --eval-root "$read_dir/eval" --out "$read_dir/wake_silence/$arm.json" || exit $?
            gpu analysis.exp02.timing_hazard score --model "$base" \
                --eval-root "$read_dir/eval" --out "$hazard/own_$arm.jsonl" || exit $?
            cpu -m analysis.exp02.timing_hazard analyse --rows "$arm=$hazard/own_$arm.jsonl" --out "$hazard" || exit $?
            cpu -c 'import sys
from pathlib import Path
from analysis.exp02.decision_head import own_n_wake
own_n_wake(Path(sys.argv[1]), Path(sys.argv[2]))' "$hazard/own_$arm.jsonl" "$hazard/n_wake.json" || exit $?
        fi
        ;;
    b38report)
        cpu -m analysis.exp02.timing_b38_report "$arm" || exit $?
        ;;
    *) echo "Unknown B38 phase $phase" >&2; exit 2 ;;
esac
