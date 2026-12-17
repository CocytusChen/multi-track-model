#!/usr/bin/env bash
# Read any timing-RL checkpoint with the launcher read protocol (env copied from run_timing_rl.sh), then score vs W2 and S.
# Usage: scripts/timing_rl_readck.sh RUN_DIR CKPT_REL OUT_NAME   (via gpujob3; GPUS set)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
script="$(realpath "${BASH_SOURCE[0]}")" || exit $?
cd "$(dirname "$script")/.." || exit $?
timing="$RTSTREAM_ROOT/runs/timing"
root="$timing/b22"
pool="$root/timing_mix/pool.jsonl"
labels="$timing/b18/strict.json"
worker="$VLLM_PYTHON"
trainer="$TRAIN_PYTHON"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export RT_ARM=A RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_THINK_AFTER=0 RT_SYS4=short
export RT_REPLY_CUE=1 RT_META4=0 RT_BUDGET=1 RT_LIVE_LABEL=1 RT_FMT=0
export RT_CLEAN5=1 RT_RELAYOUT2=1 RT_EARLYCUE=1 RT_FINALREPLY=1 RT_JOIN_DIGIT=1 RT_JOIN_LETTER=1
export RT_STRIP_BOX=1 RT_STRIP_BOX_ALL=1 RT_STRIP_BOX_THINK=1 RT_NOW_THINK=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
unset RT_TS_INJECT RT_TS_SAMPLE RT_TS_GREEDY
run="${1:?run dir}"; ckpt="$run/${2:?ckpt rel}"; out="$run/${3:?out name}"
[[ -s "$ckpt/DONE" ]] || exit $?
python3 -m rtstream.decode_mode read "$out" || exit 2
exec {read_lock}<"$out"
flock -n "$read_lock" || { echo "Read already running at $out" >&2; exit 2; }
export TMPDIR="${TIMING_READ_TMPDIR:-$RTSTREAM_TRANSPORT/trl_read_$3}" VLLM_CACHE_ROOT="$out/vllm_cache" TRITON_CACHE_DIR="$out/triton"
export XDG_CACHE_HOME="$TMPDIR/xdg" XDG_CONFIG_HOME="$TMPDIR/config"
mkdir -p "$TMPDIR/home" || exit $?
if [[ -n "${TIMING_READ_TMPDIR:-}" ]]; then
    VLLM_RPC_BASE_PATH="$(realpath --relative-to="$PWD" "$TMPDIR")" || exit $?
    export VLLM_RPC_BASE_PATH
fi
IFS=, read -r roll_gpu _ <<< "${GPUS:?run via gpujob3}" || exit $?
cpu() { CUDA_VISIBLE_DEVICES="" env HOME="$TMPDIR/home" "$@"; }
gpu() { CUDA_VISIBLE_DEVICES="$roll_gpu" env HOME="$TMPDIR/home" "$@"; }
# TIMING_READ_STUB=1 (tests only: scripts/build3_candidate_read.sh --stub): CPU stand-ins for the decode and the scores.
decoder=(gpu "$worker" -m rtstream.eval.threshold_eval)
scorer=(analysis.exp02.timing_eval)
if [[ -n "${TIMING_READ_STUB:-}" ]]; then
    [[ "$TIMING_READ_STUB" == 1 ]] || exit 2
    decoder=(cpu "$worker" -m analysis.exp02.build3_candidate_read stub-decode)
    scorer=(analysis.exp02.build3_candidate_read stub-score)
fi
export RT_STEP_TOPK=20 RT_CONTENT_T=0
if [[ -v RT_EXACT_R ]]; then export RT_EXACT_R; fi
stamp="$ckpt"
if [[ "${RT_EXACT_R:-}" == 1 ]]; then stamp+=" exact_r"; fi
if [[ "${RT_CONTENT_DRAW:-}" == full ]]; then
    if [[ "${RT_EXACT_R:-}" == 1 ]]; then stamp+="_full"; else stamp+=" legacy_full"; fi
fi
rt="$RTSTREAM_ROOT/runs/rt_p3"
# SUITES (optional): a subset, e.g. "content"; the references are then linked down to the same subset.
suites="${SUITES:-v2 null_heldout p1 wait_a wait_b content}"
read -r -a seeds <<< "${READ_SEEDS:-0 1}"
[[ ${#seeds[@]} -gt 0 && "${READ_SEEDS:-}" != *$'\n'* ]] || exit 2
detector_args=()
if [[ -n "${TIMING_READ_DETECTOR:-}" ]]; then
    detector_args=(--detector "$TIMING_READ_DETECTOR")
fi
seed_args=()
for seed in "${seeds[@]}"; do
    [[ "$seed" =~ ^(0|[1-9][0-9]*)$ ]] || exit 2
    seed_args+=(--seed "$seed")
done
if [[ "${TIMING_READ_PILOT:-0}" == 1 ]]; then
    [[ -n "${SUITES:-}" && "$SUITES" != *" "* && "${TIMING_READ_RESUME:-0}" == 1 ]] || exit 2
    seeds=(0)
fi
for suite in $suites; do
    extra=()
    case "$suite" in
        v2) spec="$RTSTREAM_ROOT/runs/dolly_v2/specs/specs.jsonl" ;;
        null_heldout) spec="$rt/null_remarks_checked/specs_null_heldout.jsonl" ;;
        p1) spec="$rt/ood_probes/p1_release/specs_null_p1.jsonl" ;;
        wait_a) spec="$rt/final_tests/specs_wait.jsonl" ;;
        wait_b) spec="$rt/final_tests/specs_wait_b.jsonl" ;;
        content) spec="$rt/eval_specs/specs.jsonl"; extra=(--sweep --tasks gsm8k,corr) ;;
    esac
    dest="$out/eval/$suite/$(basename "$spec" .jsonl)"
    mkdir -p "$dest/dump" || exit $?
    for seed in "${seeds[@]}"; do
        summary="$dest/summary_tsample1.0_s$seed.json"
        dump="$dest/dump/tsample_c0_r1.0_seed$seed.jsonl.gz"
        if [[ "${TIMING_READ_RESUME:-0}" == 1 && -s "$summary" && -s "$dump" && -s "$summary.DONE" ]] \
                && [[ "$(<"$summary.DONE")" == "$stamp" ]]; then
            continue
        fi
        if [[ -e "$summary" || -e "$dump" || -e "$summary.DONE" ]]; then
            echo "Refusing to overwrite existing read for $suite seed $seed at $dest" >&2
            exit 2
        fi
        "${decoder[@]}" --model "$ckpt" --specs "$spec" "${extra[@]}" \
            --rule tsample --rule_seed "$seed" --seed "$seed" --taus 1.0 --gpu_mem 0.5 \
            --out "$summary" --dump "$dest/dump" || exit $?
        if [[ "${TIMING_READ_RESUME:-0}" == 1 ]]; then
            [[ -s "$summary" && -s "$dump" ]] || exit 2
            (set -C; printf '%s\n' "$stamp" > "$summary.DONE") || exit $?
        fi
    done
done
if [[ "${TIMING_READ_PILOT:-0}" == 1 ]]; then
    exit 0
fi
scores_complete() {
    local dir=$1
    if [[ -s "$dir/report.json" && -s "$dir/candidate.jsonl" && ( "$2" == candidate || -s "$dir/S.jsonl" ) ]]; then
        return 0
    fi
    if [[ -e "$dir/report.json" || -e "$dir/candidate.jsonl" || -e "$dir/S.jsonl" ]]; then
        echo "Refusing to overwrite incomplete scores in $dir" >&2
        exit 2
    fi
    return 1
}
# The frozen W2 and S references have only seeds 0 and 1.
if [[ "${seeds[*]}" != "0 1" ]]; then
    if scores_complete "$out/vs_timing_w2" candidate; then exit 0; fi
    suite_args=()
    for suite in $suites; do suite_args+=(--suite "$suite"); done
    cpu "$worker" -m "${scorer[@]}" "${detector_args[@]}" --context "$timing/b18/replanned/eval_context.jsonl" \
        --labels "$labels" --threshold 0.5 --candidate "$out/eval" "${suite_args[@]}" "${seed_args[@]}" \
        --candidate-only --out "$out/vs_timing_w2"
    exit 0
fi
refs=(timing_w2 S)
if [[ -n "${TIMING_READ_DAGGER1:-}" ]]; then
    refs+=(dagger1)
fi
for ref in "${refs[@]}"; do
    if scores_complete "$out/vs_$ref" paired; then continue; fi
    refdir="$timing/b19/eval/$ref"
    if [[ "$ref" == dagger1 ]]; then
        refdir="$TIMING_READ_DAGGER1"
    fi
    if [[ -n "${SUITES:-}" ]]; then
        mkdir -p "$out/ref_$ref" || exit $?
        for suite in $suites; do
            link="$out/ref_$ref/$suite"
            if [[ -L "$link" && "$(readlink "$link")" == "$refdir/$suite" ]]; then continue; fi
            ln -sT "$refdir/$suite" "$link" || exit $?
        done
        refdir="$out/ref_$ref"
    fi
    suite_args=()
    [[ -n "${SUITES:-}" ]] && for suite in $suites; do suite_args+=(--suite "$suite"); done
    cpu "$worker" -m "${scorer[@]}" "${detector_args[@]}" --context "$timing/b18/replanned/eval_context.jsonl" \
        --labels "$labels" --threshold 0.5 --candidate "$out/eval" "${suite_args[@]}" \
        --reference "$refdir" --out "$out/vs_$ref" || exit $?
done
