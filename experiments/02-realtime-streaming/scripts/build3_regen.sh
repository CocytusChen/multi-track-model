#!/usr/bin/env bash
# Build 3 step 4: content-partner teacher regen on one fixed idle card via gpujob3.
# Mirrors scripts/collision_fix.sh's guards. The pilot never queues the regen.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
usage() {
    cat <<'HELP'
Usage: bash scripts/build3_regen.sh [--dry-run] STAGE OUT GPU
  STAGE  pilot (about 10% of the partners, one attempt each, then pilot-check)
         regen (the rest; refuses unless OUT/pilot/projection.json projects the full regen
                at <= B3_REGEN_BUDGET_H GPU-h, default 3.0)
         fix (build-3 collision fix: OUT from `build3_regen fix-plan`; refuses unless OUT/projection_fix.json
                is within B3_REGEN_BUDGET_H; detector-accepted rows only, prompt-only uptake cue)
  OUT    absolute plan directory from `python -m analysis.exp02.build3_regen plan OUT`;
         stages write OUT/pilot and OUT/regen
  GPU    one idle card index
--dry-run runs only the read-only preflight, prints every command and creates nothing.
The regen is resumable: rerun the same command; finished shards are kept, an incomplete
shard is set aside (renamed, never deleted) and redone. The in-run budget kill re-projects
after every shard.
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
case "$stage" in pilot|regen|fix) ;; *) echo "STAGE must be pilot, regen or fix" >&2; exit 2;; esac
[[ "$out" == /* && "$out" != */ ]] || { echo "OUT must be an absolute path without a trailing slash" >&2; exit 2; }
[[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "GPU must be one card index" >&2; exit 2; }
budget=${B3_REGEN_BUDGET_H:-3.0}
[[ "$budget" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "B3_REGEN_BUDGET_H must be a number" >&2; exit 2; }
export B3_REGEN_BUDGET_H=$budget
dest="$out/$stage"
v="$VLLM_PYTHON"
case "$stage" in
    pilot)
        limit=5400
        expected=(shards.json attempts.jsonl accepted.jsonl generation.json projection.json shards/000/DONE.json shards/000/raw.jsonl.gz shards/000/cleaned.jsonl.gz);;
    regen|fix)
        # Hard cap per run: 1.25 x the budget. The in-run projection stops earlier.
        limit=$(awk -v b="$budget" 'BEGIN { printf "%d", b*3600*1.25 + 0.5 }')
        expected=(shards.json attempts.jsonl accepted.jsonl effective.jsonl generation.json budget.jsonl);;
esac
(( limit > 0 )) || { echo "Bad time limit" >&2; exit 2; }
show() { printf '+'; printf ' %q' "$@"; printf '\n'; }
step() {
    show "$@"
    [[ $mode == dry ]] && return 0
    "$@"
}
preflight() {
    show env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" "$v" -m analysis.exp02.build3_regen preflight "$stage" "$out"
    # Read-only, also under --dry-run, so a refused regen is visible before anything is queued.
    env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" "$v" -m analysis.exp02.build3_regen preflight "$stage" "$out"
}
check_disk() {
    show df -BG --output=avail "$out"
    [[ $mode == dry ]] && return 0
    local free bytes
    free=$(df -BG --output=avail "$out" | tail -1 | tr -dc 0-9)
    [[ "$free" =~ ^[0-9]+$ ]] || { echo "df failed" >&2; return 1; }
    (( free >= 30 )) || { echo "Below 30 GiB" >&2; return 1; }
    if (( free == 30 )); then
        # df -BG rounds up; check the bytes at the boundary.
        bytes=$(df -B1 --output=avail "$out" | tail -1 | tr -dc 0-9)
        (( bytes >= 30 * 1024 ** 3 )) || { echo "Below 30 GiB ($bytes bytes)" >&2; return 1; }
    fi
}
check_idle() {
    show nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits
    show nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits
    [[ $mode == dry ]] && return 0
    local busy used
    nvidia-smi -i "$gpu" || return 1
    busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
    [[ -z "$busy" && "$used" =~ ^[0-9]+$ && "$used" -lt 2000 ]] || { echo "Card busy" >&2; return 1; }
}
check_outputs() {
    show check_outputs "$dest" "${expected[@]}"
    [[ $mode == dry ]] && return 0
    local name
    for name in "${expected[@]}"; do
        [[ -s "$dest/$name" ]] || { echo "Missing output $dest/$name" >&2; return 1; }
    done
    [[ -f "$dest/exhausted.jsonl" ]] || { echo "Missing output $dest/exhausted.jsonl" >&2; return 1; }
    if [[ "$stage" == regen || "$stage" == fix ]] && compgen -G "$dest/STOPPED_BUDGET_*" >/dev/null; then
        echo "Budget stop in $dest" >&2
        return 1
    fi
}
job_env() {
    # As collision_fix.sh for its pilot and regen stages.
    local key
    for key in ${!RT_@} ${!VLLM_@}; do [[ "$key" == VLLM_PYTHON ]] || unset "$key"; done
    source scripts/retention_r1_stream_env.sh
    export RT_SENT=punkt RT_EXACT_R=1 RT_CONTENT_DRAW=full RL_SPLIT_FROM=raw KEEP_RULE_ROUNDED=0
    export RT_CORRVAL=1 RT_HALFSENT=1 RT_HALFSENT_JOINS=all RT_CORR_DIRECT=3 RT_COLLIDE=1
    export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export TMPDIR="$out/scratch/$stage" HOME="$out/scratch/$stage" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
    export XDG_CACHE_HOME="$TMPDIR/cache" XDG_CONFIG_HOME="$TMPDIR/config" HF_HOME="$TMPDIR/hf"
    export VLLM_CACHE_ROOT="$TMPDIR/vllm" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
    export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    VLLM_RPC_BASE_PATH=$(realpath -m --relative-to="$PWD" "$TMPDIR")
    export VLLM_RPC_BASE_PATH
}
allocated() {
    if [[ $mode == dry ]]; then
        show job_env "(collision_fix.sh pilot/regen environment; TMPDIR=HOME=$out/scratch/$stage)"
    else
        job_env
    fi
    step mkdir -p "$out/scratch/$stage" || exit 1
    if [[ "$stage" == pilot ]]; then
        step mkdir "$dest" || exit 1
    else
        step mkdir -p "$dest" || exit 1
    fi
    step "$v" -m analysis.exp02.build3_regen guard "$gpu" "$dest" \
        "$v" -m analysis.exp02.build3_regen run "$stage" "$out" || exit 1
    if [[ "$stage" == pilot ]]; then
        step env CUDA_VISIBLE_DEVICES= "$v" -m analysis.exp02.build3_regen pilot-check "$out" || exit 1
    fi
    check_outputs || exit 1
    show touch-noclobber "$dest/DONE"
    if [[ $mode != dry ]]; then
        ( set -C; date -u +%FT%TZ > "$dest/DONE" ) || exit 1
    fi
    if [[ "$stage" == pilot && $mode != dry ]]; then
        if grep -Eq '"alert_main":[[:space:]]*true' "$dest/projection.json"; then
            echo "Regeneration stopped: over budget or a zero-yield kind. See $dest/projection.json" >&2
        fi
        if grep -Eq '"markdown_alert":[[:space:]]*true' "$dest/projection.json"; then
            echo "Inspect markdown_latex by task." >&2
        fi
    fi
}
if [[ $mode == allocated ]]; then
    [[ "${GPUS:?run through gpujob3}" == "$gpu" && "${CUDA_VISIBLE_DEVICES:-}" == "$gpu" ]] || exit 2
    preflight || exit 1
    allocated
    exit 0
fi
# Check before queueing; gpujob3 rechecks the disk under the lock, the guard keeps checking.
preflight || exit 1
check_disk || exit 1
check_idle || exit 1
cmd=(bash scripts/gpujob3.sh "b3regen_$stage" "$gpu" timeout --kill-after=60s "$limit"
     bash scripts/build3_regen.sh "$stage" "$out" "$gpu" --allocated)
if [[ $mode == dry ]]; then
    show env GJ_STORAGE="$out/gpujob3" SHARE_OK=0 NGPU=1 DISK_MIN=30 "${cmd[@]}"
    echo "# then, under gpujob3 on GPU $gpu with GPUS=$gpu (inner timeout ${limit}s):"
    allocated
    echo "# $stage -> $dest, required ${expected[*]}, budget ${budget} GPU-h"
    exit 0
fi
export GJ_STORAGE="$out/gpujob3" SHARE_OK=0 NGPU=1 DISK_MIN=30
exec "${cmd[@]}"
