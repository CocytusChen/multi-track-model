#!/usr/bin/env bash
# CPU: specs | mmlu-rescore S | chat-score MODEL | stream-score MODEL | table [B3_final] | reply-structure | anchoring | premature
# CPU: judge-sample [N1d160] | judge-agreement [N1d160] | judge-candidates MODEL | judge-corrected MODEL
# R1_OUTPUT_ROOT redirects premature, table, anchoring and judge validation outputs and temporary files.
# CPU: r1f-sample | r1f-agreement FILLED.jsonl
# CPU: latency-accuracy | horizon-report [N1d160]
# GPU (base only): chat16k base | judge-chat16k base
# GPU: bash scripts/gpujob3.sh NAME "GPU LIST" bash scripts/retention_r1.sh chat|stream|judge|judge-chat MODEL
# R1_DRY_RUN=1 prints the B3_final launch plan after a CPU checkpoint check.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
caller_dir="$PWD"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." || exit $?
out="$RTSTREAM_ROOT/runs/retention/r1"
worker="$VLLM_PYTHON"
trainer="$TRAIN_PYTHON"
phase="${1:?phase required}"
key="${2:-}"
dry="${R1_DRY_RUN:-0}"
if [[ "$dry" == 1 && "$key" != B3_final ]]; then
    echo "R1_DRY_RUN=1 requires B3_final" >&2
    exit 2
fi
filled=
if [[ "$phase" == horizon-report ]]; then
    [[ $# == 1 || ( $# == 2 && "$key" == N1d160 ) ]] || exit 2
    key=N1d160
    export R1_HORIZON_S="${R1_HORIZON_S-270}" RT_EXACT_R="${RT_EXACT_R-1}"
fi
if [[ -v R1_HORIZON_S ]]; then
    if [[ "$R1_HORIZON_S" != 270 || "${RT_EXACT_R:-}" != 1 || "$key" != N1d160 ||
          ! "$phase" =~ ^(stream|judge|horizon-report)$ ]]; then
        echo "R1_HORIZON_S requires 270, RT_EXACT_R=1 and stream, judge or horizon-report for N1d160" >&2
        exit 2
    fi
elif [[ ( "${RT_EXACT_R:-}" == 1 || "${RT_CONTENT_DRAW:-}" == full ) && "$phase" != stream && "$phase" != stream-score && "$phase" != judge ]]; then
    echo "R1 $phase is legacy-only. RT_EXACT_R=1 supports stream, stream-score and judge." >&2
    exit 2
fi
case "$phase" in
    horizon-report) ;;
    table) [[ $# == 1 || ( $# == 2 && "$key" == B3_final ) ]] || exit 2 ;;
    specs|latency-accuracy|reply-structure|anchoring|premature|r1f-sample) [[ $# == 1 ]] || exit 2 ;;
    judge-sample|judge-agreement) [[ $# == 1 || ( $# == 2 && "$key" == N1d160 ) ]] || exit 2 ;;
    judge-candidates|judge-corrected) [[ $# == 2 && ( "$key" == N1d160 || "$key" == BT ) ]] || exit 2 ;;
    chat16k|judge-chat16k) [[ $# == 2 && "$key" == base ]] || exit 2 ;;
    r1f-agreement)
        [[ $# == 2 && -n "$key" ]] || exit 2
        filled="$key"
        if [[ "$filled" != /* ]]; then filled="$caller_dir/$filled"; fi
        key=
        ;;
    mmlu-rescore) [[ $# == 2 && "$key" == S ]] || exit 2 ;;
    judge-chat) [[ $# == 2 && ( "$key" == S || "$key" == base || "$key" == N1c || "$key" == B3_final ) ]] || exit 2 ;;
    judge) [[ $# == 2 && -n "$key" && "$key" != base ]] || exit 2 ;;
    chat|chat-score|stream|stream-score) [[ $# == 2 && -n "$key" ]] || exit 2 ;;
    *) echo "Unknown R1 phase $phase" >&2; exit 2 ;;
esac
timing="$RTSTREAM_ROOT/runs/timing"
head_file=
case "$key" in
    base)
        model=
        if [[ "$phase" == chat || "$phase" == chat16k ]]; then
            model=$(rtstream_snapshot base)
        fi ;;
    S) model="$RTSTREAM_ROOT/runs/rt_p3/sft_P3v3S_s0/final" ;;
    W2) model="$timing/b21/sft_w2_s0/final" ;;
    BT) model="$timing/b30/sft_bt_s0/final" ;;
    N1c|N1d160)
        if [[ "$key" == N1d160 && "$phase" == chat* ]]; then
            echo "N1d160 is streaming only" >&2
            exit 2
        fi
        model="$timing/b38/$key/final" ;;
    B3_final) model="$timing/build3/train/B3/candidate/final" ;;
    A_rqb|A_rqb_turn|A_checkin)
        if [[ "$key" == A_rqb_turn && "$phase" != stream && "$phase" != stream-score && "$phase" != judge ]]; then
            echo "A_rqb_turn supports stream, stream-score and judge only" >&2
            exit 2
        fi
        group=b35
        if [[ "$key" == A_checkin ]]; then group=b36; fi
        model="$timing/$group/${key%_turn}/final"
        head_file="${model%/final}/head_folded_restricted.pt" ;;
    "") ;;
    *) echo "Unknown model $key" >&2; exit 2 ;;
esac
run="$out/$key"
chat="$run/chat"
if [[ "$phase" == stream && "$key" != A_rqb_turn && -v RT_HEAD_TURN_ONLY ]]; then
    echo "Unset RT_HEAD_TURN_ONLY. Only A_rqb_turn uses it." >&2
    exit 2
fi
# R1x uses plain native tsample. Check the caller's environment before clearing overrides.
if [[ "$phase" == stream && ( "$key" == N1c || "$key" == N1d160 || "$key" == B3_final ) ]]; then
    [[ -z "$head_file" ]] || { echo "$key cannot use a decision head" >&2; exit 2; }
    for override in RT_DECISION_HEAD RT_DECISION_QUERY RT_NATIVE_RESTRICTED RT_DECISION_POINTS_ONLY RT_R_BIAS; do
        if [[ -v "$override" ]]; then
            echo "stream $key requires plain native tsample. Unset $override." >&2
            exit 2
        fi
    done
fi
if [[ "$key" == B3_final && ( "${RT_EXACT_R:-}" == 1 || "${RT_CONTENT_DRAW-topk_redraw}" != topk_redraw ) ]]; then
    echo "B3_final requires legacy native tsample. Unset RT_EXACT_R and RT_CONTENT_DRAW." >&2
    exit 2
fi
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
if [[ ! -v R1_HORIZON_S && "$key" != base && ( "$phase" == stream* || "$phase" == judge ) ]]; then
    run=$(python3 -m rtstream.decode_mode "$phase" "$run") || exit 2
fi
# The completed full-run S inputs are frozen. Its separate exact stream is independent.
if [[ "$key" == S && -s "$chat/mmlu.json" && "${RT_EXACT_R:-}" != 1 && "${RT_CONTENT_DRAW:-}" != full ]]; then
    case "$phase" in chat|chat-score|stream|stream-score) exit 0 ;; esac
fi
if [[ "$dry" != 1 && ! -v R1_HORIZON_S && "$key" != base && ( "$phase" == stream* || "$phase" == judge ) ]]; then
    if [[ "$phase" == stream ]]; then mkdir -p "$run/stream"; fi
    exec {stream_lock}<"$run/stream" || exit 2
    flock -n "$stream_lock" || { echo "R1 stream already in use at $run" >&2; exit 2; }
fi
b3_tmp=
if [[ "$dry" == 1 ]]; then
    mkdir -p "$TMPDIR"
    b3_tmp=$(mktemp -d "$TMPDIR/r1-b3-dry.XXXXXX")
    trap 'rm -rf -- "$b3_tmp"' EXIT
fi
export TMPDIR="$out/scratch/${key:-$phase}"
if [[ "$dry" == 1 ]]; then export TMPDIR="$b3_tmp"; fi
if [[ -v R1_HORIZON_S ]]; then export TMPDIR="$out/h270_scratch/$phase"; fi
case "$phase" in
    table|anchoring|premature|judge-sample|judge-agreement|judge-candidates|judge-corrected)
        export R1_OUTPUT_ROOT="${R1_OUTPUT_ROOT:-$out}"
        export TMPDIR="$R1_OUTPUT_ROOT/scratch/$phase"
        ;;
esac
if [[ "$phase" == specs ]]; then export TMPDIR="$out/specs/scratch"; fi
if [[ "$phase" == premature || "$phase" == r1f-* ]]; then export TMPDIR="${R1_OUTPUT_ROOT:-$out}/premature/scratch"; fi
export HOME="$TMPDIR/home" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
export HF_HOME="$TMPDIR/hf" XDG_CACHE_HOME="$TMPDIR/xdg" XDG_CONFIG_HOME="$TMPDIR/config"
export HF_DATASETS_CACHE="$HF_HOME/datasets" HF_HUB_CACHE="$HF_HOME/hub"
export VLLM_CACHE_ROOT="$TMPDIR/vllm" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset RT_DECISION_HEAD RT_DECISION_QUERY RT_R_BIAS RT_DECISION_POINTS_ONLY RT_NATIVE_RESTRICTED RT_HEAD_TURN_ONLY
unset RT_MODEL RT_TS_INJECT RT_TS_SAMPLE RT_TS_GREEDY
unset VLLM_ENABLE_V1_MULTIPROCESSING VLLM_USE_V2_MODEL_RUNNER RT_TS_MAXTOK RT_RET_SETS
mkdir -p "$HOME" || exit $?
VLLM_RPC_BASE_PATH=$(realpath --relative-to="$PWD" "$TMPDIR") || exit $?
export VLLM_RPC_BASE_PATH
datasets="$RTSTREAM_DATASETS_CACHE"
if [[ "$phase" == specs || "$phase" == chat || "$phase" == chat16k ]]; then
    arrows=("$datasets"/HuggingFaceH4___math-500/default/*/*/math-500-test.arrow)
    [[ ${#arrows[@]} == 1 && -s "${arrows[0]}" ]] || exit 2
    export RT_MATH500_ARROW="${arrows[0]}"
fi

print_command() {
    printf 'command (%s)' "$1"
    shift
    printf ' %q' "$@"
    printf '\n'
}
cpu() {
    if [[ "$dry" == 1 ]]; then print_command CPU "$@"; else CUDA_VISIBLE_DEVICES="" "$@"; fi
}
gpu() {
    if [[ "$dry" == 1 ]]; then print_command GPU "$@"; return; fi
    [[ "${GPUS:?run via gpujob3}" =~ ^[0-9]+$ && "${CUDA_VISIBLE_DEVICES:-}" == "$GPUS" ]] || exit 2
    nvidia-smi -i "$GPUS" || exit $?
    CUDA_VISIBLE_DEVICES="$GPUS" "$@"
}
export RT_SENT=punkt
if [[ "$phase" == stream* || "$phase" == premature ]]; then
    [[ "$key" != base ]] || exit 0
    source scripts/retention_r1_stream_env.sh
    if [[ -v RT_EXACT_R ]]; then export RT_EXACT_R; fi
fi
if [[ -v R1_HORIZON_S ]]; then
    runner=gpu
    if [[ "$phase" == horizon-report ]]; then runner=cpu; fi
    "$runner" "$worker" -m analysis.exp02.retention_r1_horizon "$phase" "$model"
    exit $?
fi
if [[ "$key" == B3_final && "$phase" != table ]]; then
    if [[ ! -x "$worker" || ( "$phase" == *-score && ! -x "$trainer" ) ]]; then
        echo "Missing R1 Python environment for $phase (worker=$worker, trainer=$trainer)" >&2
        exit 2
    fi
    receipt=("$run/model_receipt.json")
    if [[ "$dry" == 1 ]]; then
        receipt=()
        printf 'phase=%s model=%s output=%s decode=legacy\n' "$phase" "$model" "$run"
    else
        b3_tmp=$(mktemp -d "$TMPDIR/r1-b3.XXXXXX")
        trap 'rm -rf -- "$b3_tmp"' EXIT
    fi
    CUDA_VISIBLE_DEVICES="" "$worker" -m analysis.exp02.retention_r1_b3 \
        "$phase" "$model" "$b3_tmp/checkpoint" "${receipt[@]}" || exit $?
    model="$b3_tmp/checkpoint"
fi
score=( -m analysis.exp02.retention_r1 )
case "$phase" in
    r1f-sample|r1f-agreement)
        cpu "$worker" -m analysis.exp02.r1f_spotcheck "$phase" ${filled:+"$filled"} || exit $?
        ;;
    premature)
        cpu "$worker" -m analysis.exp02.r1f_premature || exit $?
        ;;
    specs)
        cpu "$worker" -m rtstream.retention_r1_specs || exit $?
        ;;
    chat16k)
        dest="$out/chat16k"
        spec="$out/specs/specs_r1_math500.jsonl"
        stamp=$(sha256sum "$spec" "$RT_MATH500_ARROW" analysis/exp02/p3_retention.py) || exit $?
        if [[ -s "$dest/base.jsonl" && -s "$dest/run.DONE" && "$(<"$dest/run.DONE")" == "$stamp" ]]; then
            exit 0
        fi
        mkdir -p "$dest"
        rm -f "$dest/run.DONE" "$dest/judge_math500.DONE"
        export GPU_MEM=0.5
        gpu "$worker" -m analysis.exp02.p3_retention run "$model" base "$dest" think16k \
            --sets math500 --math500-specs "$spec" || exit $?
        [[ $(wc -l < "$dest/base.jsonl") == 200 ]] || exit 2
        printf '%s\n' "$stamp" > "$dest/run.DONE"
        ;;
    judge-chat16k)
        dest="$out/chat16k"
        prefix="$dest/judge_math500"
        original="$out/chat/base.jsonl"
        if [[ ! -f "$original" ]]; then original="$out/base/chat/base.jsonl"; fi
        [[ -s "$dest/run.DONE" && -s "$dest/base.jsonl" ]] || exit 2
        stamp=$(sha256sum "$dest/base.jsonl" "$original" "$out/specs/specs_r1_math500.jsonl" \
            analysis/exp02/{p3_retention,retention_r1_judge,retention_r1_latency}.py) || exit $?
        if [[ -s "$prefix.jsonl" && -s "$prefix.json" && -s "$prefix.DONE" && "$(<"$prefix.DONE")" == "$stamp" ]]; then
            exit 0
        fi
        rm -f "$prefix.DONE"
        gpu "$worker" "${score[@]}" "$phase" "$key" || exit $?
        [[ -s "$prefix.json" && $(wc -l < "$prefix.jsonl") == 600 ]] || exit 2
        printf '%s\n' "$stamp" > "$prefix.DONE"
        ;;
    chat)
        command=("$worker" -m analysis.exp02.p3_retention run "$model" "$key" "$chat" think --sets ifeval,math500)
        if [[ "$dry" == 1 ]]; then
            export GPU_MEM=0.5
            gpu "${command[@]}"
            exit 0
        fi
        mkdir -p "$chat" || exit $?
        if [[ "$key" != B3_final && ! -s "$chat/mmlu_subset.json" ]]; then
            # The available offline MMLU cache has all dev/test splits and omits the training split.
            export RETENTION_MMLU_INCLUDE="$TMPDIR/mmlu" BACKEND=vllm
            RETENTION_MMLU_SAMPLES=$(cpu "$worker" "${score[@]}" mmlu-samples) || exit $?
            export RETENTION_MMLU_SAMPLES
            defaults=("$("$worker" -c 'from importlib.util import find_spec; from pathlib import Path
print(Path(find_spec("lm_eval").origin).parent / "tasks/mmlu/default")')")
            mkdir -p "$RETENTION_MMLU_INCLUDE" "$HF_DATASETS_CACHE" || exit $?
            cp -R "$datasets/hails___mmlu_no_train" "$HF_DATASETS_CACHE/" || exit $?
            cp "${defaults[0]}"/mmlu_*.yaml "$RETENTION_MMLU_INCLUDE/" || exit $?
            sed 's|cais/mmlu|hails/mmlu_no_train|' "${defaults[0]}/_default_template_yaml" \
                > "$RETENTION_MMLU_INCLUDE/_default_template_yaml" || exit $?
            gpu bash scripts/run_retention.sh "${GPUS:?run via gpujob3}" "$model" "$chat" mmlu || exit $?
            cpu "$worker" "${score[@]}" mmlu "$key" || exit $?
        fi
        if [[ ! -s "$chat/$key.jsonl" || ! -f "$chat/run.DONE" ]]; then
            rm -f "$chat/run.DONE" "$chat/score.DONE" "$run/judge/chat_math500.DONE" || exit $?
            export GPU_MEM=0.5
            gpu "${command[@]}" || exit $?
            [[ $(wc -l < "$chat/$key.jsonl") == 1041 ]] || exit 2
            touch "$chat/run.DONE" || exit $?
        fi
        ;;
    chat-score)
        if [[ "$dry" == 1 ]]; then
            cpu "$worker" -m analysis.exp02.p3_retention score "$key" "$chat"
            cpu "$trainer" -m analysis.exp02.p3_retention math "$key" "$chat"
            exit 0
        fi
        [[ -s "$chat/$key.jsonl" && -f "$chat/run.DONE" ]] || exit 2
        if [[ ! -s "$chat/$key.score.json" || ! "$chat/score.DONE" -nt "$chat/$key.jsonl" ]]; then
            rm -f "$chat/score.DONE" || exit $?
            cpu "$worker" -m analysis.exp02.p3_retention score "$key" "$chat" || exit $?
            cpu "$trainer" -m analysis.exp02.p3_retention math "$key" "$chat" || exit $?
            touch "$chat/score.DONE" || exit $?
        fi
        ;;
    stream)
        if [[ -n "$head_file" ]]; then
            [[ -s "$head_file" ]] || { echo "Missing decision head $head_file" >&2; exit 2; }
            export RT_DECISION_HEAD="$head_file" RT_DECISION_QUERY=restricted
            if [[ "$key" == A_rqb_turn ]]; then export RT_HEAD_TURN_ONLY=1; fi
            export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0
        fi
        for suite in ifeval math500; do
            spec="$out/specs/specs_r1_$suite.jsonl"
            dest="$run/stream/$suite"
            dump="$dest/dump/tsample_c0_r1.0_seed0.jsonl.gz"
            command=("$worker" -m rtstream.eval.threshold_eval --model "$model" --specs "$spec"
                     --rule tsample --rule_seed 0 --seed 0 --taus 1.0 --gpu_mem 0.5
                     --out "$dest/summary.json" --dump "$dest/dump")
            if [[ "$dry" == 1 ]]; then
                [[ -s "$spec" ]] || { echo "Missing R1 specs $spec" >&2; exit 2; }
                gpu "${command[@]}"
                continue
            fi
            stamp=$(sha256sum "$spec" ${head_file:+"$head_file"}) || exit $?
            if [[ "${RT_EXACT_R:-}" == 1 ]]; then stamp+=" exact_r"; fi
            if [[ "${RT_CONTENT_DRAW:-}" == full ]]; then
                if [[ "${RT_EXACT_R:-}" == 1 ]]; then stamp+="_full"; else stamp+=" legacy_full"; fi
            fi
            if [[ -s "$dest/summary.json" && -s "$dump" && -s "$dest/DONE" && "$(<"$dest/DONE")" == "$stamp" ]]; then
                continue
            fi
            if [[ -e "$dest/DONE" || -e "$dest/summary.json" || -e "$dump" || -e "$dest/score.json" ]]; then
                echo "Refusing to overwrite an incomplete or changed R1 stream at $dest" >&2
                exit 2
            fi
            mkdir -p "$dest/dump" || exit $?
            gpu "${command[@]}" || exit $?
            [[ -s "$dest/summary.json" && -s "$dump" ]] || exit 2
            (set -C; printf '%s\n' "$stamp" > "$dest/DONE") || exit $?
        done
        ;;
    stream-score)
        for suite in ifeval math500; do
            dest="$run/stream/$suite"
            scorer="$worker"
            if [[ "$suite" == math500 ]]; then scorer="$trainer"; fi
            if [[ "$dry" == 1 ]]; then
                cpu "$scorer" "${score[@]}" stream-score "$key" "$suite"
                continue
            fi
            [[ -s "$dest/DONE" ]] || exit 2
            if [[ -e "$dest/score.json" ]]; then
                if [[ ! -s "$dest/score.json" || "$dest/DONE" -nt "$dest/score.json" ]]; then
                    echo "Refusing to overwrite stale score $dest/score.json" >&2
                    exit 2
                fi
            else
                cpu "$scorer" "${score[@]}" stream-score "$key" "$suite" || exit $?
            fi
        done
        ;;
    mmlu-rescore)
        cpu "$worker" "${score[@]}" "$phase" "$key" || exit $?
        ;;
    judge|judge-chat)
        mode=stream
        input="$run/stream/math500/dump/tsample_c0_r1.0_seed0.jsonl.gz"
        done_file="$run/stream/math500/DONE"
        if [[ "$phase" == judge-chat ]]; then
            mode=chat
            input="$chat/$key.jsonl"
            done_file="$chat/run.DONE"
        fi
        prefix="$run/judge/${mode}_math500"
        if [[ "$dry" == 1 ]]; then
            printf 'input=%s output_prefix=%s\n' "$input" "$prefix"
            gpu "$worker" "${score[@]}" "$phase" "$key"
            exit 0
        fi
        [[ -s "$input" && -f "$done_file" ]] || exit 2
        stamp=$(sha256sum "$input" analysis/exp02/retention_r1_judge.py) || exit $?
        if [[ "$phase" == judge && "${RT_EXACT_R:-}" == 1 ]]; then stamp+=" exact_r"; fi
        if [[ "${RT_CONTENT_DRAW:-}" == full ]]; then
            if [[ "${RT_EXACT_R:-}" == 1 ]]; then stamp+="_full"; else stamp+=" legacy_full"; fi
        fi
        if [[ -s "$prefix.jsonl" && -s "$prefix.json" && -s "$prefix.DONE" && "$(<"$prefix.DONE")" == "$stamp" ]]; then
            exit 0
        fi
        if [[ "$phase" == judge && ( -e "$prefix.DONE" || -e "$prefix.jsonl" || -e "$prefix.json" ) ]]; then
            echo "Refusing to overwrite existing R1 judge results at $prefix" >&2
            exit 2
        fi
        mkdir -p "$run/judge" || exit $?
        gpu "$worker" "${score[@]}" "$phase" "$key" || exit $?
        [[ -s "$prefix.jsonl" && -s "$prefix.json" ]] || exit 2
        printf '%s\n' "$stamp" > "$prefix.DONE" || exit $?
        ;;
    table|latency-accuracy|reply-structure|anchoring|judge-sample|judge-agreement|judge-candidates|judge-corrected)
        cpu "$worker" "${score[@]}" "$phase" ${key:+"$key"} || exit $?
        ;;
esac
