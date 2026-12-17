#!/usr/bin/env bash
# Build 3 step 6: the B3 training arm (smodel.train_joint_head --native B3) on one fixed idle card via gpujob3.
# Mirrors scripts/build3_resume.sh's guards. Run from a hashed snapshot:
#   D=$(bash scripts/snapshot.sh); git rev-parse HEAD > $D/COMMIT; bash $D/scripts/build3_train.sh PHASE VARIANT GPU
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
usage() {
    cat <<'HELP'
Usage: bash scripts/build3_train.sh [--dry-run | --stub] PHASE VARIANT GPU
  PHASE    calibrate  lambda by gradient matching -> train/<arm>/calib.json             (cap 0.5 h)
           control    lambda = 0, --tag control --no-save, log-only guard -> train/<arm>/control/   (cap 4 h)
                      B3_CONTROL_MAX_STEPS=N limits it (after a trip: N = the trip step)
                      B3_CONTROL_SAVE=1 also saves its last weights to control/final/ (--b3-control-save)
           train      the candidate: mid save at round(3/4 x total) and the end save -> train/<arm>/candidate/
                      (cap 4 h). B3_GUARD=progress|control|static overrides the CE guard reference
                      (default: smodel/joint_head_b3.py GUARD_MODE). A trip saves stopped_at_<step>/ and exits 3.
                      It saves its full state every 40 steps (candidate/resume/state.pt, latest only).
                      B3_RESUME=1 continues a stopped candidate from that state (same guard and saves).
  VARIANT  k2 (primary mix, arm B3), k2_released (release mix, arm B3released), or k1 (lean fallback, arm B3k1).
           Pins in smodel/joint_head_b3.py MIXES. Build the release input with scripts/data/b3_released_mix.py.
  GPU      one idle card index
Guards: snapshot (COMMIT), host start condition (MemAvailable >= 128 GiB, load1 < 100, held 60 s), idle card,
>= 30 GiB free (df -BG), gpujob3 lock, timeout --kill-after inside the job, build3_regen trainguard around the
trainer (foreign compute, disk floor 25 GiB, MemAvailable < 64 GiB -> exit 75, 20-minute stall on train_log.jsonl;
no stall check for calibrate), output checks. Exit 75: stopped by the memory floor (resumable); 3: CE trip.
--dry-run  read-only preflight, prints every command, creates nothing.
--stub     local test of the allocated path: no GPU, no gpujob3, a stub trainer writing marked outputs under
           B3_TRAIN_ROOT (required, a scratch directory). B3_STUB_TRIP=N makes the stub trip at step N.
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
(( ${#args[@]} == 3 )) || { usage >&2; exit 2; }
phase=${args[0]} variant=${args[1]} gpu=${args[2]}
case "$phase" in calibrate|control|train) ;; *) echo "PHASE must be calibrate, control or train" >&2; exit 2;; esac
case "$variant" in
    k2) arm=B3;;
    k2_released) arm=B3released;;
    k1) arm=B3k1;;
    *) echo "VARIANT must be k2, k2_released or k1" >&2; exit 2;;
esac
[[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "GPU must be one card index" >&2; exit 2; }
v="$VLLM_PYTHON"
root="$RTSTREAM_ROOT/runs/timing/build3/train/$arm"
pre_extra=()
if [[ $mode == stub ]]; then
    [[ "${B3_TRAIN_ROOT:-}" == /* ]] || { echo "--stub requires an absolute scratch B3_TRAIN_ROOT" >&2; exit 2; }
    root=$B3_TRAIN_ROOT
    pre_extra+=(--root "$root")
elif [[ -n "${B3_TRAIN_ROOT:-}" ]]; then
    echo "B3_TRAIN_ROOT is for --stub only" >&2; exit 2
fi
trainer=(--native B3 --b3-variant "$variant")
case "$phase" in
    calibrate)
        limit=${B3_CALIBRATE_LIMIT_S:-1800}
        trainer+=(--calibrate)
        progress=-;;
    control)
        limit=${B3_TRAIN_LIMIT_S:-14400}
        trainer+=(--lambda-value 0 --tag control --no-save)
        if [[ -n "${B3_CONTROL_MAX_STEPS:-}" ]]; then
            [[ "$B3_CONTROL_MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "B3_CONTROL_MAX_STEPS must be a positive integer" >&2; exit 2; }
            trainer+=(--max-steps "$B3_CONTROL_MAX_STEPS")
        fi
        if [[ -n "${B3_CONTROL_SAVE:-}" ]]; then
            [[ "$B3_CONTROL_SAVE" == 1 ]] || { echo "B3_CONTROL_SAVE must be 1 or unset" >&2; exit 2; }
            trainer+=(--b3-control-save)
        fi;;
    train)
        limit=${B3_TRAIN_LIMIT_S:-14400}
        if [[ -n "${B3_RESUME:-}" ]]; then
            [[ "$B3_RESUME" == 1 ]] || { echo "B3_RESUME must be 1 or unset" >&2; exit 2; }
            trainer+=(--b3-resume)
            pre_extra+=(--resume)
        fi
        if [[ -n "${B3_GUARD:-}" ]]; then
            case "$B3_GUARD" in progress|control|static) ;; *) echo "B3_GUARD must be progress, control or static" >&2; exit 2;; esac
            trainer+=(--b3-guard "$B3_GUARD")
            pre_extra+=(--guard "$B3_GUARD")
        fi;;
esac
[[ -z "${B3_CONTROL_MAX_STEPS:-}" || $phase == control ]] || { echo "B3_CONTROL_MAX_STEPS is for the control phase" >&2; exit 2; }
[[ -z "${B3_GUARD:-}" || $phase == train ]] || { echo "B3_GUARD is for the train phase" >&2; exit 2; }
[[ -z "${B3_CONTROL_SAVE:-}" || $phase == control ]] || { echo "B3_CONTROL_SAVE is for the control phase" >&2; exit 2; }
[[ -z "${B3_RESUME:-}" || $phase == train ]] || { echo "B3_RESUME is for the train phase" >&2; exit 2; }
[[ "$limit" =~ ^[1-9][0-9]*$ ]] || { echo "Time limits must be positive integers (seconds)" >&2; exit 2; }
start_mem=${B3_START_MEM_GB:-128} load_max=${B3_LOAD_MAX:-100} hold=${B3_HOLD_S:-60} wait_max=${B3_HOST_WAIT_S:-21600}
show() { printf '+'; printf ' %q' "$@"; printf '\n'; }
step() {
    show "$@"
    [[ $mode == dry ]] && return 0
    "$@"
}
host_ok() {
    local avail load
    avail=$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)
    load=$(cut -d' ' -f1 /proc/loadavg)
    last_host="MemAvailable ${avail} GiB, load1 ${load}"
    (( avail >= start_mem )) && awk -v l="$load" -v m="$load_max" 'BEGIN{exit !(l < m)}'
}
wait_host() {   # the start condition must hold continuously for $hold seconds (polled every 5 s)
    show wait_host "MemAvailable>=${start_mem}GiB" "load1<${load_max}" "held ${hold}s" "max ${wait_max}s"
    [[ $mode == dry ]] && return 0
    local end=$(( $(date +%s) + wait_max )) since=0 now
    while :; do
        now=$(date +%s)
        if host_ok; then
            (( since )) || since=$now
            (( now - since >= hold )) && { echo "host ok for ${hold}s: $last_host"; return 0; }
        else
            since=0
        fi
        (( now < end )) || { echo "host did not recover within ${wait_max}s: $last_host" >&2; return 3; }
        sleep 5
    done
}
preflight() {
    # Read-only, also under --dry-run: mix pin, guard rows, reference pin, prerequisites, no existing outputs.
    local dry=() line
    [[ $mode == dry ]] && dry=(--dry-run)
    show env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" "$v" -m smodel.joint_head_b3 \
        preflight "$phase" "$variant" "${pre_extra[@]}" "${dry[@]}"
    line=$(env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 "$v" \
        -m smodel.joint_head_b3 preflight "$phase" "$variant" "${pre_extra[@]}" "${dry[@]}") || return 1
    IFS=$'\t' read -r out steps mid <<< "$line"
    [[ "$out" == "$root"/* && "$steps" =~ ^[1-9][0-9]*$ && "$mid" =~ ^[1-9][0-9]*$ ]] || { echo "Bad preflight: $line" >&2; return 1; }
    echo "# $arm $phase: $steps optimizer steps, mid save at step $mid; output $out"
}
check_disk() {
    show df -BG --output=avail "$RTSTREAM_ROOT"
    [[ $mode == dry ]] && return 0
    local free bytes
    free=$(df -BG --output=avail "$RTSTREAM_ROOT" | tail -1 | tr -dc 0-9)
    [[ "$free" =~ ^[0-9]+$ ]] || { echo "df failed" >&2; return 1; }
    (( free >= 30 )) || { echo "Below 30 GiB" >&2; return 1; }
    if (( free == 30 )); then
        bytes=$(df -B1 --output=avail "$RTSTREAM_ROOT" | tail -1 | tr -dc 0-9)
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
    local dir=$1 name; shift
    show check_outputs "$dir" "$@"
    [[ $mode == dry ]] && return 0
    for name in "$@"; do
        [[ -s "$dir/$name" ]] || { echo "Missing output $dir/$name" >&2; return 1; }
    done
}
job_env() {
    local key
    for key in ${!RT_@} ${!VLLM_@}; do [[ "$key" == VLLM_PYTHON ]] || unset "$key"; done
    export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export TMPDIR="$root/scratch" HOME="$root/scratch" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
    export XDG_CACHE_HOME="$TMPDIR/cache" XDG_CONFIG_HOME="$TMPDIR/config" HF_HOME="$TMPDIR/hf"
    export TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1 RT_SENT=punkt
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
}
trip_report() {   # after a failed trainer: a CE-guard trip is exit 3 when its save is complete
    local file="$out/STOPPED_CE.json" at
    [[ $phase == train && -s "$file" ]] || return 1
    at=$("$v" -c 'import json,sys; print(json.load(open(sys.argv[1]))["step"])' "$file") || return 1
    [[ "$at" =~ ^[1-9][0-9]*$ && -s "$out/stopped_at_$at/model.safetensors" ]] || { echo "CE stop without its save" >&2; return 1; }
    echo "CE guard trip at step $at: saved $out/stopped_at_$at; see $file and $out/run_info.json (ce_stop)" >&2
    return 0
}
allocated() {
    local glog="$root/logs/$phase" progress=- cmd
    if [[ $phase != calibrate ]]; then progress="$out/train_log.jsonl"; fi
    if [[ $mode == dry ]]; then
        show job_env "(TMPDIR=HOME=$root/scratch; offline HF; OMP/MKL 4 threads)"
    else
        job_env
    fi
    step mkdir -p "$root/scratch" "$glog" || exit 1
    if [[ $mode == stub ]]; then
        cmd=("$v" -m analysis.exp02.build3_regen trainguard - "$glog" "$progress"
             env CUDA_VISIBLE_DEVICES= "$v" -m smodel.joint_head_b3 stub "$phase" "$out" "$steps" "$mid")
        [[ -n "${B3_STUB_TRIP:-}" ]] && cmd+=(--trip "$B3_STUB_TRIP")
        [[ -n "${B3_CONTROL_SAVE:-}" ]] && cmd+=(--control-save)
        [[ -n "${B3_RESUME:-}" ]] && cmd+=(--resume)
    else
        cmd=("$v" -m analysis.exp02.build3_regen trainguard "$gpu" "$glog" "$progress"
             "$v" -m smodel.train_joint_head "${trainer[@]}")
    fi
    local rc=0
    step "${cmd[@]}" || rc=$?
    if (( rc )); then
        trip_report && exit 3
        (( rc == 75 )) && { echo "Stopped by the host memory floor (exit 75): resumable with B3_RESUME=1" >&2; exit 75; }
        exit 1
    fi
    case "$phase" in
        calibrate) check_outputs "$root" calib.json || exit 1;;
        control)
            check_outputs "$out" train_log.jsonl run_info.json DONE_PARTIAL.json || exit 1
            if [[ -n "${B3_CONTROL_SAVE:-}" ]]; then
                check_outputs "$out" final/model.safetensors final/DONE_PARTIAL.json || exit 1
            fi;;
        train)
            check_outputs "$out" train_log.jsonl run_info.json DONE final/DONE final/model.safetensors \
                "ckpt_step$mid/DONE" "ckpt_step$mid/model.safetensors" || exit 1
            if [[ $mode != dry ]]; then
                "$v" -c 'import json,sys
info = json.load(open(sys.argv[1]))
if info.get("mid_save_step") != int(sys.argv[2]) or int(sys.argv[2]) not in info.get("saved_steps", [int(sys.argv[2])]):
    sys.exit("run_info.json mid save differs")' "$out/run_info.json" "$mid" || exit 1
            fi;;
    esac
    echo "# $arm $phase done: $out"
}
if [[ $mode == allocated ]]; then
    [[ -f COMMIT ]] || { echo "Run from a hashed snapshot (COMMIT missing)" >&2; exit 2; }
    [[ "${GPUS:?run through gpujob3}" == "$gpu" && "${CUDA_VISIBLE_DEVICES:-}" == "$gpu" ]] || exit 2
    preflight || exit 1
    allocated
    exit 0
fi
if [[ $mode == stub ]]; then
    preflight || exit 1
    allocated
    echo "# stub run done: $root (stub outputs; never a training result)"
    exit 0
fi
[[ -f COMMIT ]] || [[ $mode == dry ]] || { echo "Run from a hashed snapshot (COMMIT missing)" >&2; exit 2; }
preflight || exit 1
wait_host || exit 1
check_disk || exit 1
check_idle || exit 1
cmd=(bash scripts/gpujob3.sh "b3train_${phase}_$arm" "$gpu" timeout --kill-after=60s "$limit"
     env "B3_CONTROL_MAX_STEPS=${B3_CONTROL_MAX_STEPS:-}" "B3_GUARD=${B3_GUARD:-}" "B3_CONTROL_SAVE=${B3_CONTROL_SAVE:-}" "B3_RESUME=${B3_RESUME:-}"
     bash scripts/build3_train.sh "$phase" "$variant" "$gpu" --allocated)
if [[ $mode == dry ]]; then
    show env GJ_STORAGE="$root/gpujob3" SHARE_OK=0 NGPU=1 DISK_MIN=30 "${cmd[@]}"
    echo "# then, under gpujob3 on GPU $gpu with GPUS=$gpu (inner timeout ${limit}s, commit $(cat COMMIT 2>/dev/null || echo 'none: dry run')):"
    allocated
    exit 0
fi
mkdir -p "$root" || exit 1
export GJ_STORAGE="$root/gpujob3" SHARE_OK=0 NGPU=1 DISK_MIN=30
exec "${cmd[@]}"
