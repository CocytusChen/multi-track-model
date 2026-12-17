#!/usr/bin/env bash
# Build 3 collision fix, round 2: the two Qwen3-8B text jobs on one fixed idle card via gpujob3.
# Mirrors scripts/build3_resume.sh's guards. CPU stage before (requests / prompts), CPU post stage after (screen, sheet).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
usage() {
    cat <<'HELP'
Usage: bash scripts/build3_texts.sh [--dry-run | --stub] JOB GPU [OUT]
  JOB  confirm    confirm-only wording round (analysis.exp02.build3_confirm_words; OUT holds requests.jsonl/.json
                  from `python -m analysis.exp02.build3_confirm_words requests OUT`, CPU)
       additions  item-specific addition texts (analysis.exp02.build3_additions; OUT holds prompts.jsonl and
                  manifest.json from `python -m analysis.exp02.build3_additions prompts OUT FIXPLAN`, CPU)
       topup      round 3 : confirm eval top-up + additions resample in one job, one engine load
                  (analysis.exp02.build3_topup; OUT/confirm and OUT/additions prepared by
                  `python -m analysis.exp02.build3_topup requests OUT CONFIRM_R2 ADDITIONS_R1 FIXPLAN_TEXTS`, CPU)
  GPU  one idle card index
  OUT  absolute directory (default $RTSTREAM_ROOT/runs/timing/build3/fix_dev/run3/texts/JOB)
Runs Qwen3-8B (vLLM, build3_wordings ENGINE) on every request (OUT/gen/), touches OUT/DONE, then the CPU post stage
(confirm: screens -> candidates.json + blind sheet; additions: blind sheet of the chosen texts), sheets in
OUT/sheet_blind/, keys in OUT/key/. Guards: idle card, >= 30 GiB free, gpujob3 lock, timeout -k inside the job
(confirm 480 s, additions 600 s: together 0.30 GPU-h; topup 420 s), build3_regen.guard on OUT/gen (foreign compute, disk,
host memory and load log, 20-minute stall), an in-job budget projection, output checks.
--dry-run  read-only preflight, prints every command, creates nothing.
--stub     local test of the allocated path: no GPU, no gpujob3, a fixed stub text (marked stub; finalize, apply
           and the build refuse it). Use a scratch copy of OUT.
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
(( ${#args[@]} == 2 || ${#args[@]} == 3 )) || { usage >&2; exit 2; }
job=${args[0]} gpu=${args[1]}
out=${args[2]:-$RTSTREAM_ROOT/runs/timing/build3/fix_dev/run3/texts/$job}
[[ $job == confirm || $job == additions || $job == topup ]] || { echo "JOB must be confirm, additions or topup" >&2; exit 2; }
[[ "$out" == /* && "$out" != */ ]] || { echo "OUT must be an absolute path without a trailing slash" >&2; exit 2; }
[[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "GPU must be one card index" >&2; exit 2; }
v="$VLLM_PYTHON"
case $job in
    confirm) limit=${B3_TEXTS_LIMIT_S:-480}; gen_files=(gen/raw.jsonl gen/generation.json)
             post_files=(candidates.json screen_log.jsonl sheet_blind/sheet.md sheet_blind/sheet.jsonl key/key.json);;
    additions) limit=${B3_TEXTS_LIMIT_S:-600}; gen_files=(gen/attempts.jsonl gen/texts.jsonl gen/generation.json)
               post_files=(sheet_blind/sheet.md sheet_blind/sheet.jsonl key/key.json);;
    topup) limit=${B3_TEXTS_LIMIT_S:-420}
           gen_files=(gen/generation.json confirm/gen/raw.jsonl confirm/gen/generation.json additions/gen/attempts.jsonl
                      additions/gen/texts.jsonl additions/gen/generation.json)
           # sheet.jsonl may be empty when a part has no survivor (key.json still records items: 0)
           post_files=(confirm/candidates.json confirm/sheet_blind/sheet.md confirm/key/key.json
                       additions/sheet_blind/sheet.md additions/key/key.json);;
esac
if [[ $job == topup ]] && (( limit > 420 )); then echo "topup inner timeout must be <= 420 s" >&2; exit 2; fi
[[ "$limit" =~ ^[1-9][0-9]*$ ]] || { echo "B3_TEXTS_LIMIT_S must be a positive integer" >&2; exit 2; }
show() { printf '+'; printf ' %q' "$@"; printf '\n'; }
step() {
    show "$@"
    [[ $mode == dry ]] && return 0
    "$@"
}
py() { env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" "$v" -m analysis.exp02.build3_texts "$@"; }
preflight() {
    # Read-only, also under --dry-run.
    source scripts/build3_build_env.sh
    show env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" "$v" -m analysis.exp02.build3_texts "$job" preflight "$out"
    py "$job" preflight "$out"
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
    # As build3_resume.sh (build3_regen.sh's job environment).
    local key
    for key in ${!VLLM_@}; do [[ "$key" == VLLM_PYTHON ]] || unset "$key"; done
    source scripts/build3_build_env.sh
    export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export TMPDIR="$out/scratch" HOME="$out/scratch" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
    export XDG_CACHE_HOME="$TMPDIR/cache" XDG_CONFIG_HOME="$TMPDIR/config" HF_HOME="$TMPDIR/hf"
    export VLLM_CACHE_ROOT="$TMPDIR/vllm" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
    export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false B3_TEXTS_ALLOCATED=1
    VLLM_RPC_BASE_PATH=$(realpath -m --relative-to="$PWD" "$TMPDIR")
    export VLLM_RPC_BASE_PATH
}
allocated() {
    if [[ $mode == dry ]]; then
        show job_env "(scripts/build3_build_env.sh = build3_resume.sh job environment; TMPDIR=HOME=$out/scratch)"
    else
        job_env
    fi
    step mkdir -p "$out/scratch" "$out/gen" || exit 1
    if [[ $mode == stub ]]; then
        step env CUDA_VISIBLE_DEVICES= "$v" -m analysis.exp02.build3_texts "$job" generate "$out" --stub || exit 1
    else
        # The guard's stall check watches $out/gen only (scratch holds caches); memory guard inside it.
        step "$v" -m analysis.exp02.build3_regen guard "$gpu" "$out/gen" \
            "$v" -m analysis.exp02.build3_texts "$job" generate "$out" || exit 1
    fi
    check_outputs "${gen_files[@]}" || exit 1
    show touch-noclobber "$out/DONE"
    if [[ $mode != dry ]]; then
        ( set -C; date -u +%FT%TZ > "$out/DONE" ) || exit 1
    fi
    if [[ $mode == stub ]]; then
        step env CUDA_VISIBLE_DEVICES= "$v" -m analysis.exp02.build3_texts "$job" post "$out" --allow-stub || exit 1
    else
        step env CUDA_VISIBLE_DEVICES= "$v" -m analysis.exp02.build3_texts "$job" post "$out" || exit 1
    fi
    check_outputs "${post_files[@]}" || exit 1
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
    echo "# stub run done: $out (stub texts; never a pool or a training input)"
    exit 0
fi
preflight || exit 1
check_disk || exit 1
check_idle || exit 1
cmd=(bash scripts/gpujob3.sh "b3texts_$job" "$gpu" timeout --kill-after=60s "$limit"
     bash scripts/build3_texts.sh "$job" "$gpu" "$out" --allocated)
if [[ $mode == dry ]]; then
    show env GJ_STORAGE="$out/gpujob3" SHARE_OK=0 NGPU=1 DISK_MIN=30 "${cmd[@]}"
    echo "# then, under gpujob3 on GPU $gpu with GPUS=$gpu (inner timeout ${limit}s):"
    allocated
    echo "# $job -> $out, required ${gen_files[*]} DONE ${post_files[*]}"
    exit 0
fi
export GJ_STORAGE="$out/gpujob3" SHARE_OK=0 NGPU=1 DISK_MIN=30
exec "${cmd[@]}"
