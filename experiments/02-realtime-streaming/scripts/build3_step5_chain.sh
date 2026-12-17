#!/usr/bin/env bash
# Build 3 step 5, full build chain : resume prompts -> resume continuations (GPU) -> full build.
# Each stage starts only when the host has MemAvailable >= B3_START_MEM_GB (128) and load1 < B3_LOAD_MAX (100),
# held for B3_HOLD_S (60 s);
# while it runs, build3_regen's guard reads MemAvailable every 2 s (logged every 60 s) and stops our own process
# group below B3_MEM_MIN_GB (64) (exit 75, logged as mem_low in the stage's host.jsonl). Such a clean stop of our own job is retried after
# the host recovers, at most B3_MEM_RETRIES (5) times per stage; the stopped stage's
# partial output is moved aside (never deleted). Any other failure (including a kill by the harness or the
# kernel: no mem_low record) stops the chain for a report. The build writes to RUN/build.partial and is renamed to RUN/build only after `check` passes, so a
# killed build never leaves a mix that looks finished.
# Run from a hashed snapshot: D=$(bash scripts/snapshot.sh); git rev-parse HEAD > $D/COMMIT; bash $D/scripts/...
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
usage() { echo "Usage: bash scripts/build3_step5_chain.sh [--dry-run] RUN GPU   (RUN: new absolute directory)"; }
dry=0
args=()
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0;;
        --dry-run) dry=1;;
        -*) usage >&2; exit 2;;
        *) args+=("$1");;
    esac
    shift
done
(( ${#args[@]} == 2 )) || { usage >&2; exit 2; }
run=${args[0]} gpu=${args[1]}
[[ "$run" == /* && "$run" != */ ]] || { echo "RUN must be an absolute path without a trailing slash" >&2; exit 2; }
[[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "GPU must be one card index" >&2; exit 2; }
[[ -e "$run" ]] && { echo "$run exists: every chain run uses a fresh RUN" >&2; exit 2; }
[[ -f COMMIT ]] || (( dry )) || { echo "Run from a hashed snapshot (COMMIT missing)" >&2; exit 2; }
v="$VLLM_PYTHON"
start_mem=${B3_START_MEM_GB:-128} load_max=${B3_LOAD_MAX:-100} hold=${B3_HOLD_S:-60} wait_max=${B3_HOST_WAIT_S:-21600}
build_limit=${B3_BUILD_LIMIT_S:-10800} retries=${B3_MEM_RETRIES:-5}
show() { printf '+'; printf ' %q' "$@"; printf '\n'; }
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
host_ok() {
    local avail load
    avail=$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)
    load=$(cut -d' ' -f1 /proc/loadavg)
    last_host="MemAvailable ${avail} GiB, load1 ${load}"
    (( avail >= start_mem )) && awk -v l="$load" -v m="$load_max" 'BEGIN{exit !(l < m)}'
}
wait_host() {   # the start condition must hold continuously for $hold seconds (polled every 5 s)
    (( dry )) && { show wait_host "MemAvailable>=${start_mem}GiB" "load1<${load_max}" "held ${hold}s" "max ${wait_max}s"; return 0; }
    local end=$(( $(date +%s) + wait_max )) since=0 now
    while :; do
        now=$(date +%s)
        if host_ok; then
            (( since )) || since=$now
            (( now - since >= hold )) && { log "host ok for ${hold}s: $last_host"; return 0; }
        else
            (( since )) && log "host not ok: $last_host"
            since=0
        fi
        (( now < end )) || { log "host did not recover within ${wait_max}s: $last_host"; return 3; }
        sleep 5
    done
}
check_files() {
    local d=$1 name; shift
    (( dry )) && { show check_files "$d" "$@"; return 0; }
    for name in "$@"; do [[ -s "$d/$name" ]] || { log "missing output $d/$name"; return 1; }; done
}
cpu() {   # a CPU stage under the memory guard (no GPU check, no stall check) and a hard timeout
    local dest=$1 limit=$2; shift 2
    local cmd=(timeout --kill-after=60s "$limit" env CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
               OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
               "$v" -m analysis.exp02.build3_regen memguard "$dest" "$v" -m analysis.exp02.build3_build "$@")
    show "${cmd[@]}"
    (( dry )) && return 0
    "${cmd[@]}"
}

(( dry )) || { mkdir -p "$run/logs"; exec > >(tee -a "$run/logs/chain.log") 2>&1; }
log "chain start: RUN=$run GPU=$gpu commit=$(cat COMMIT 2>/dev/null || echo dry-run)"
# shellcheck disable=SC1091
source scripts/build3_build_env.sh

mem_low_in() { grep -qs '"mem_low"' "$1/host.jsonl"; }
retry_ok() {   # a clean memory-guard stop of stage $1 (attempt $2), whose guard dir is $3
    (( $2 < retries )) && mem_low_in "$3" && { log "stage $1: memory-guard stop (attempt $2); retry after recovery"; return 0; }
    log "stage $1 failed (attempt $2; mem_low $(mem_low_in "$3" && echo yes || echo no)): stop and report"; return 1
}

# 1. resume prompts (CPU)
n=0
while :; do
    wait_host || exit
    g="$run/logs/prompts.$n"
    cpu "$g" 3600 resume-prompts "$run/resume" && break
    retry_ok prompts $n "$g" || exit 1
    n=$((n + 1))
done
check_files "$run/resume" prompts.jsonl prompts.json || exit

# 2. resume continuations (GPU; build3_resume.sh: idle card, disk, gpujob3, timeout, guard incl. memory on gen/)
n=0
while :; do
    wait_host || exit
    show bash scripts/build3_resume.sh "$run/resume" "$gpu"   # its own --dry-run needs the prompts of step 1
    (( dry )) && break
    bash scripts/build3_resume.sh "$run/resume" "$gpu" && break
    retry_ok resume $n "$run/resume/gen" || exit 1
    [[ -e "$run/resume/DONE" ]] && { log "DONE exists after a failure: stop and report"; exit 1; }
    mv -T "$run/resume/gen" "$run/resume/gen.memlow$n" || exit
    n=$((n + 1))
done
check_files "$run/resume" gen/generations.jsonl gen/generation.json DONE rows.jsonl rows.json || exit

# 3. full build (CPU) into build.partial; renamed after check
n=0
while :; do
    wait_host || exit
    g="$run/logs/build.$n"
    cpu "$g" "$build_limit" build "$run/build.partial" --stage regen --resume "$run/resume" && break
    retry_ok build $n "$g" || exit 1
    [[ -e "$run/build.partial" ]] && { mv -T "$run/build.partial" "$run/build.memlow$n.partial" || exit; }
    n=$((n + 1))
done
check_files "$run/build.partial" mix.jsonl.gz mix.sha256 report.json || exit
cpu "$run/logs/check" 3600 check "$run/build.partial" || exit
if (( dry )); then
    show mv -T "$run/build.partial" "$run/build"
else
    mv -T "$run/build.partial" "$run/build" || exit
    ( set -C; date -u +%FT%TZ > "$run/DONE" ) || exit
fi
log "chain DONE: $run/build"
