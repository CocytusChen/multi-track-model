#!/usr/bin/env bash
# Build 3 maths reference check: one GPU stage on one fixed idle card via gpujob3 + build3_regen.guard.
#   extract: analysis.exp02.build3_gold extract OUT (Qwen3-8B answer extraction, greedy, no thinking)
#   vote:    analysis/exp02/vote8.py run OUT/vote 0 1 with RT_VOTE_N=3 (Qwen3-8B, thinking, 3 samples)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
usage() {
    cat <<'HELP'
Usage: bash scripts/build3_gold.sh [--dry-run] STAGE OUT GPU
  STAGE  extract | vote
  OUT    absolute directory from `analysis.exp02.build3_gold items OUT` (CPU)
  GPU    one idle card index
Environment: B3_GOLD_LIMIT_S (hard timeout, default 3600), GPU_MEM (default 0.85 on an idle card).
Guards: idle card, >= 30 GiB free, gpujob3 lock, timeout -k, build3_regen.guard (foreign compute, disk, host load,
20-minute stall), output checks.
HELP
}
mode=run
args=()
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0;;
        --dry-run) [[ $mode == run ]] || exit 2; mode=dry;;
        --allocated) [[ $mode == run ]] || exit 2; mode=allocated;;
        -*) usage >&2; exit 2;;
        *) args+=("$1");;
    esac
    shift
done
(( ${#args[@]} == 3 )) || { usage >&2; exit 2; }
stage=${args[0]} out=${args[1]} gpu=${args[2]}
[[ $stage == extract || $stage == vote ]] || { echo "STAGE: extract | vote" >&2; exit 2; }
[[ "$out" == /* && "$out" != */ ]] || { echo "OUT must be an absolute path without a trailing slash" >&2; exit 2; }
[[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "GPU must be one card index" >&2; exit 2; }
v="$VLLM_PYTHON"
limit=${B3_GOLD_LIMIT_S:-3600}
[[ "$limit" =~ ^[1-9][0-9]*$ ]] || { echo "B3_GOLD_LIMIT_S must be a positive integer" >&2; exit 2; }
export GPU_MEM=${GPU_MEM:-0.85}
if [[ $stage == extract ]]; then gdir="$out/extract"; expected=(extract/answers.jsonl); else gdir="$out/vote"; expected=(vote/votes_0.jsonl); fi
show() { printf '+'; printf ' %q' "$@"; printf '\n'; }
step() {
    show "$@"
    [[ $mode == dry ]] && return 0
    "$@"
}
preflight() {
    [[ -s "$gdir/items.jsonl" ]] || { echo "Missing input $gdir/items.jsonl" >&2; return 1; }
    echo "preflight ok: $stage $out ($(wc -l < "$gdir/items.jsonl") items) GPU_MEM=$GPU_MEM"
}
check_disk() {
    show df -BG --output=avail "$out"
    [[ $mode == dry ]] && return 0
    local free bytes
    free=$(df -BG --output=avail "$out" | tail -1 | tr -dc 0-9)
    [[ "$free" =~ ^[0-9]+$ ]] || { echo "df failed" >&2; return 1; }
    (( free >= 30 )) || { echo "Below 30 GiB" >&2; return 1; }
    if (( free == 30 )); then
        bytes=$(df -B1 --output=avail "$out" | tail -1 | tr -dc 0-9)
        (( bytes >= 30 * 1024 ** 3 )) || { echo "Below 30 GiB ($bytes bytes)" >&2; return 1; }
    fi
}
check_idle() {
    show nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits
    show nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits
    [[ $mode == dry ]] && return 0
    local busy used
    nvidia-smi -i "$gpu" >/dev/null || return 1
    busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
    [[ -z "$busy" && "$used" =~ ^[0-9]+$ && "$used" -lt 2000 ]] || { echo "Card busy" >&2; return 1; }
}
check_outputs() {
    show check_outputs "$out" "$@"
    [[ $mode == dry ]] && return 0
    local name
    for name in "$@"; do
        [[ -s "$out/$name" ]] || { echo "Missing output $out/$name" >&2; return 1; }
    done
}
job_env() {
    # As build3_resume.sh / build3_regen.sh (collision_fix.sh's pilot/regen environment).
    local key
    for key in ${!VLLM_@}; do [[ "$key" == VLLM_PYTHON ]] || unset "$key"; done
    source scripts/build3_build_env.sh
    export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export TMPDIR="$out/scratch" HOME="$out/scratch" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
    export XDG_CACHE_HOME="$TMPDIR/cache" XDG_CONFIG_HOME="$TMPDIR/config" HF_HOME="$TMPDIR/hf"
    export VLLM_CACHE_ROOT="$TMPDIR/vllm" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
    export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false B3_GOLD_ALLOCATED=1 RT_VOTE_N=3 VOTE8_STEP=${VOTE8_STEP:-256}
    VLLM_RPC_BASE_PATH=$(realpath -m --relative-to="$PWD" "$TMPDIR")
    export VLLM_RPC_BASE_PATH
}
allocated() {
    if [[ $mode == dry ]]; then
        show job_env "(build3_build_env.sh job environment; TMPDIR=HOME=$out/scratch; B3_GOLD_ALLOCATED=1 RT_VOTE_N=3)"
    else
        job_env
    fi
    step mkdir -p "$out/scratch" || exit 1
    if [[ $stage == extract ]]; then
        step "$v" -m analysis.exp02.build3_regen guard "$gpu" "$gdir" \
            "$v" -m analysis.exp02.build3_gold extract "$out" || exit 1
    else
        step "$v" -m analysis.exp02.build3_regen guard "$gpu" "$gdir" \
            "$v" analysis/exp02/vote8.py run "$gdir" 0 1 || exit 1
    fi
    check_outputs "${expected[@]}" || exit 1
}
if [[ $mode == allocated ]]; then
    [[ "${GPUS:?run through gpujob3}" == "$gpu" && "${CUDA_VISIBLE_DEVICES:-}" == "$gpu" ]] || exit 2
    preflight || exit 1
    allocated
    exit 0
fi
preflight || exit 1
check_disk || exit 1
check_idle || exit 1
cmd=(bash scripts/gpujob3.sh b3gold "$gpu" timeout --kill-after=60s "$limit"
     bash scripts/build3_gold.sh "$stage" "$out" "$gpu" --allocated)
if [[ $mode == dry ]]; then
    show env GJ_STORAGE="$out/gpujob3" SHARE_OK=0 NGPU=1 DISK_MIN=30 "${cmd[@]}"
    echo "# then, under gpujob3 on GPU $gpu with GPUS=$gpu (inner timeout ${limit}s):"
    allocated
    echo "# $stage -> $out, required ${expected[*]}"
    exit 0
fi
export GJ_STORAGE="$out/gpujob3" SHARE_OK=0 NGPU=1 DISK_MIN=30
exec "${cmd[@]}"
