#!/usr/bin/env bash
# Build 3 content repair by continuation (b3rep): repair-generate on one fixed idle card via gpujob3, then the CPU
# stage repair-rows. Same guards as scripts/build3_resume.sh. CPU stages before: repair-plan, repair-prompts.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
usage() {
    cat <<'HELP'
Usage: bash scripts/build3_repair.sh [--dry-run | --stub] OUT GPU
  OUT  absolute directory holding plan.jsonl, sources.jsonl.gz, prompts.jsonl, prompts.json, repair_plan.json
       from `build3_regen repair-plan` and `build3_regen repair-prompts` (CPU)
  GPU  one idle card index
Environment:
  B3_REGEN_BUDGET_H  required: GPU-h stop for repair-generate (projection after the first chunk and each attempt)
  B3_REPAIR_IDS      optional: a file of row ids; generate for these only (a pilot: use a copy of OUT)
  B3_REPAIR_LIMIT_S  optional: hard timeout of the GPU job (default 3600 s)
Runs build3_regen repair-generate (Qwen3-8B; attempt 1 greedy, attempts 2-3 sampled for failed rows), touches
OUT/DONE, then the CPU stage repair-rows (OUT/repaired.jsonl, repair.json, still_failing*). Guards: idle card,
>= 30 GiB free, gpujob3 lock, timeout -k, build3_regen.guard on OUT/gen (foreign compute, disk, host-load log,
20-minute stall), output checks.
--dry-run  read-only preflight, prints every command, creates nothing.
--stub     local test of the allocated path: no GPU, no gpujob3, a stub generator (rows marked stub;
           a build refuses them). Use a scratch copy of OUT.
HELP
}
mode=run
args=()
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0;;
        --dry-run) [[ $mode == run ]] || exit 2; mode=dry;;
        --stub) [[ $mode == run ]] || exit 2; mode=stub;;
        --allocated) [[ $mode == run ]] || exit 2; mode=allocated;;
        -*) usage >&2; exit 2;;
        *) args+=("$1");;
    esac
    shift
done
(( ${#args[@]} == 2 )) || { usage >&2; exit 2; }
out=${args[0]} gpu=${args[1]}
[[ "$out" == /* && "$out" != */ ]] || { echo "OUT must be an absolute path without a trailing slash" >&2; exit 2; }
[[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "GPU must be one card index" >&2; exit 2; }
v="$VLLM_PYTHON"
limit=${B3_REPAIR_LIMIT_S:-3600}
[[ "$limit" =~ ^[1-9][0-9]*$ ]] || { echo "B3_REPAIR_LIMIT_S must be a positive integer" >&2; exit 2; }
: "${B3_REGEN_BUDGET_H:?set B3_REGEN_BUDGET_H (GPU-h stop for repair-generate)}"
export B3_REGEN_BUDGET_H
sel=()
if [[ -n "${B3_REPAIR_IDS:-}" ]]; then
    [[ "$B3_REPAIR_IDS" == /* && -s "$B3_REPAIR_IDS" ]] || { echo "B3_REPAIR_IDS: absolute path to a non-empty file" >&2; exit 2; }
    export B3_REPAIR_IDS
    sel=(--ids "$B3_REPAIR_IDS")
fi
expected=(gen/generation.json DONE repaired.jsonl repair.json)
show() { printf '+'; printf ' %q' "$@"; printf '\n'; }
step() {
    show "$@"
    [[ $mode == dry ]] && return 0
    "$@"
}
preflight() {
    # Read-only, also under --dry-run.
    local name
    for name in plan.jsonl sources.jsonl.gz prompts.jsonl prompts.json repair_plan.json; do
        [[ -s "$out/$name" ]] || { echo "Missing input $out/$name" >&2; return 1; }
    done
    [[ ! -e "$out/DONE" ]] || { echo "$out/DONE exists" >&2; return 1; }
    [[ ! -e "$out/gen/generation.json" ]] || { echo "$out/gen is complete" >&2; return 1; }
    echo "preflight ok: $out budget_h=$B3_REGEN_BUDGET_H ids=${B3_REPAIR_IDS:-all}"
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
    export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false B3_REPAIR_ALLOCATED=1
    VLLM_RPC_BASE_PATH=$(realpath -m --relative-to="$PWD" "$TMPDIR")
    export VLLM_RPC_BASE_PATH
}
allocated() {
    if [[ $mode == dry ]]; then
        show job_env "(scripts/build3_build_env.sh = build3_regen.sh job environment; TMPDIR=HOME=$out/scratch; B3_REPAIR_ALLOCATED=1)"
    else
        job_env
    fi
    step mkdir -p "$out/scratch" "$out/gen" || exit 1
    if [[ $mode == stub ]]; then
        step env CUDA_VISIBLE_DEVICES= "$v" -m analysis.exp02.build3_regen repair-generate "$out" --stub "${sel[@]}" || exit 1
    else
        # The guard's stall check watches $out/gen only (scratch holds caches).
        step "$v" -m analysis.exp02.build3_regen guard "$gpu" "$out/gen" \
            "$v" -m analysis.exp02.build3_regen repair-generate "$out" "${sel[@]}" || exit 1
    fi
    check_outputs gen/generation.json gen/attempt_1.jsonl || exit 1
    show touch-noclobber "$out/DONE"
    if [[ $mode != dry ]]; then
        ( set -C; date -u +%FT%TZ > "$out/DONE" ) || exit 1
    fi
    if [[ $mode == stub ]]; then
        step env CUDA_VISIBLE_DEVICES= "$v" -m analysis.exp02.build3_regen repair-rows "$out" --allow-stub || exit 1
    else
        step env CUDA_VISIBLE_DEVICES= "$v" -m analysis.exp02.build3_regen repair-rows "$out" || exit 1
    fi
    check_outputs repaired.jsonl repair.json || exit 1
}
if [[ $mode == allocated ]]; then
    [[ "${GPUS:?run through gpujob3}" == "$gpu" && "${CUDA_VISIBLE_DEVICES:-}" == "$gpu" ]] || exit 2
    preflight || exit 1
    allocated
    exit 0
fi
if [[ $mode == stub ]]; then
    preflight || exit 1
    allocated
    echo "# stub run done: $out (stub rows; never a training input)"
    exit 0
fi
preflight || exit 1
check_disk || exit 1
check_idle || exit 1
cmd=(bash scripts/gpujob3.sh b3repair "$gpu" timeout --kill-after=60s "$limit"
     bash scripts/build3_repair.sh "$out" "$gpu" --allocated)
if [[ $mode == dry ]]; then
    show env GJ_STORAGE="$out/gpujob3" SHARE_OK=0 NGPU=1 DISK_MIN=30 "${cmd[@]}"
    echo "# then, under gpujob3 on GPU $gpu with GPUS=$gpu (inner timeout ${limit}s):"
    allocated
    echo "# repair -> $out, required ${expected[*]}"
    exit 0
fi
export GJ_STORAGE="$out/gpujob3" SHARE_OK=0 NGPU=1 DISK_MIN=30
exec "${cmd[@]}"
