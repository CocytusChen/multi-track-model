#!/usr/bin/env bash
# CPU builders, parity gate and separate native training launches.
# Example phases inside gpujob3, each with a fresh output directory:
# scripts/rl_n1d160.sh main --init "$INIT" --ref "$INIT" --holdout_lock "$LOCK" --out "$RUN/dry" --math_mix 0 1 --mix 55 20 25 --b_feasibility
# scripts/rl_n1d160.sh main --init "$INIT" --ref "$INIT" --holdout_lock "$LOCK" --out "$RUN/main" --math_mix 0 1 --mix 55 20 25
# scripts/rl_n1d160.sh ablation_branch --init "$INIT" --ref "$INIT" --holdout_lock "$LOCK" --out "$RUN/keep" --main_out "$RUN/main" --math_mix 0 1 --mix 55 20 25
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
export DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
export RT_ARM=A RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_THINK_AFTER=0 RT_SYS4=short
export RT_REPLY_CUE=1 RT_META4=0 RT_BUDGET=1 RT_LIVE_LABEL=1 RT_FMT=0
export RT_CLEAN5=1 RT_RELAYOUT2=1 RT_EARLYCUE=1 RT_FINALREPLY=1 RT_JOIN_DIGIT=1 RT_JOIN_LETTER=1
export RT_STRIP_BOX=1 RT_STRIP_BOX_ALL=1 RT_STRIP_BOX_THINK=1 RT_NOW_THINK=1
export RT_EXACT_R=1 RT_CONTENT_DRAW=full RL_SPLIT_FROM=raw
unset RT_DECISION_HEAD RT_DECISION_QUERY RT_R_BIAS RT_NATIVE_RESTRICTED RT_DECISION_POINTS_ONLY RT_HEAD_TURN_ONLY
unset RT_MODEL RT_TS_INJECT RT_TS_SAMPLE RT_TS_GREEDY RT_TS_MAXTOK
worker="$VLLM_PYTHON"
phase="${1:?math-pool, native-pools, rl-gate, holdout-paired, holdout-null-seeds, main, main_v2, ablation_branch or ablation}"
shift
case "$phase" in
    math-pool) exec env CUDA_VISIBLE_DEVICES="" "$worker" -m rtstream.rl_math_pool "$@" ;;
    native-pools) exec env CUDA_VISIBLE_DEVICES="" "$worker" -m rtstream.rl_native_data "$@" ;;
    holdout-paired|holdout-null-seeds)
        [[ "${GPUS:?run via gpujob3}" =~ ^[0-9]+$ && "${CUDA_VISIBLE_DEVICES:-}" == "$GPUS" ]] || exit 2
        nvidia-smi -i "$GPUS"
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        if [[ "$phase" == holdout-null-seeds ]]; then
            exec "$TRAIN_PYTHON" -m rtstream.rl_native_null_seeds "$@"
        fi
        exec "$TRAIN_PYTHON" -m rtstream.rl_native_paired "$@" ;;
    main_v2)
        [[ "${GPUS:?run via gpujob3}" =~ ^[0-9]+$ && "${CUDA_VISIBLE_DEVICES:-}" == "$GPUS" ]] || exit 2
        nvidia-smi -i "$GPUS"
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FINAL_RESUME=0
        exec "$TRAIN_PYTHON" -m rtstream.rl_native_v2 "$@" ;;
    main|ablation|ablation_branch)
        opts=(--mix 55 20 25 --min_free_gib_save "${MIN_FREE_GIB_SAVE:-30}")
        if [[ "${FINAL_RESUME:-0}" == 1 ]]; then
            opts+=(--final_resume)
        fi
        if [[ "${DELETE_PARTIAL_SAVES:-0}" == 1 ]]; then
            opts+=(--delete_partial_saves)
        fi
        if [[ "$phase" == ablation ]]; then
            opts+=(--aux_s_keep)
        elif [[ "$phase" == ablation_branch ]]; then
            opts+=(--ablation_branch)
        fi
        [[ "${GPUS:?run via gpujob3}" =~ ^[0-9]+$ && "${CUDA_VISIBLE_DEVICES:-}" == "$GPUS" ]] || exit 2
        nvidia-smi -i "$GPUS"
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        exec "$TRAIN_PYTHON" -m rtstream.rl_native "${opts[@]}" "$@" ;;
    rl-gate)
        [[ "${GPUS:?run via gpujob3}" =~ ^[0-9]+$ && "${CUDA_VISIBLE_DEVICES:-}" == "$GPUS" ]] || exit 2
        [[ $# == 0 || ( $# == 2 && "$1" == --rerun ) ]] || exit 2
        nvidia-smi -i "$GPUS"
        exec "$worker" -m rtstream.rl_gate "$@" ;;
    *) echo "Expected math-pool, native-pools, rl-gate, holdout-paired, holdout-null-seeds, main, main_v2, ablation_branch or ablation" >&2; exit 2 ;;
esac
