#!/usr/bin/env bash
# Build 3: decode ONE candidate checkpoint with the decode settings, suites and seeds of the N1d160 reference reads,
# so the pre-registered gates (Amendments 1-2) can be scored on it.
# Decoding only: no gate scoring, judging or labelling; only the post-decode checks the reference scripts run.
#
# Parts (each in OUT/<part>/; default order as listed; sequential on the one GPU):
#   wait_c       build3_reference_decode.sh decode_wait + wait_env (lines 73-90, 110-143, 184-194): wait_c seeds 0 1,
#                exact_r. OUT/wait_c/{suites.json,eval/wait_c/specs_wait_c/,wait_c.DONE}
#                ~ runs/timing/build3/reference_n1d160/{suites.json,eval/wait_c,wait_c.DONE} (score-wait reads it).
#   checkin      checkin_p2_read.sh decode() + its env block (lines 25-39, 60-102): wait_a, wait_b, null_heldout
#                seeds 0 1, exact_r. OUT/checkin/{eval/<suite>/<stem>/,decode.DONE} ~ the check-in p2 start read.
#   timing       timing_b38.sh read (env lines 59-66, 90-92, 204, 220-221; steps 214-241) -> timing_rl_readck.sh
#                RUN_DIR CKPT_REL read_<CKPT_REL> (RUN_DIR = dirname CKPT; RT_EXACT_R unset, native tsample, resumable),
#                vs_timing_w2/vs_S, misses header, timing_rl_gate.py --full --detector v2 and v1, full.DONE.
#                The read lives at RUN_DIR/read_<CKPT_REL> (readck's layout); OUT/timing/read links to it.
#                ~ runs/timing/b38/N1d160/read.
#   gate_panel   collision_fix.sh gate --baseline n1d160 (env lines 141-158) -> collision_read gate --baseline n1d160
#                with CKPT as the model (analysis/exp02/build3_candidate_read.py gate-panel): seeds 0-3, exact_r_full.
#                OUT/gate_panel/ ~ runs/timing/collision/fix/gate_n1d160 (collision_read rescore DIR --judge none).
#   collision_c  build3_reference_redecode.sh (code 9ece9c3; env 107-121, decode_collision 135-184): r3 specs
#                (specs_proposed.jsonl, sha 5b61c845...), seeds 0-3, exact_r_full, env-check, receipt --model CKPT,
#                check-collision-dump. OUT/collision_c/{collision_c/,collision_c.DONE} ~ runs/timing/build3/reference_n1d160_r3.
#   holdout      checkin_p2_read.sh lines 131-133 (phase-1 full monitor, streaming-model venv, in the check-in env).
#                OUT/holdout/holdout/ ~ the check-in p2 holdout monitor (checkin_p2_gate looks for it at
#                <eval root>/../holdout, i.e. OUT/checkin/holdout: link it there before scoring).
#   retention    collision_fix.sh gate retention (lines 199-202) -> collision_read.retention(CKPT, OUT/retention)
#                (build3_candidate_read.py retention; streaming-model venv). OUT/retention/retention.json.
#
# Resume: every (suite, seed) decode is a shard with its own stamp (summary*.json.DONE, as the references write them);
# the holdout monitor and retention are one shard each; the timing read uses readck's own TIMING_READ_RESUME=1 shards.
# A rerun skips complete shards and parts (OUT/<part>/DONE) and moves the files of an incomplete shard to
# <name>.partial_<n> (never deletes) before decoding it again.
# Guards: hashed snapshot (COMMIT), >= 30 GiB free, idle card before each part, timeout -k on every step with a
# per-part limit (B3_READ_LIMIT_<PART> seconds), vLLM ipc path <= 107 chars, output checks after each step.
# Scratch: B3_READ_SCRATCH or $RTSTREAM_ROOT/s/<8 hex of sha256(OUT)>, one subdirectory per part.
# --dry-run: no GPU, no checkpoint needed, creates nothing; prints every command and "would refuse: ..." for missing
#            prerequisites (read-only checks still run). --stub: CPU stand-ins in the real layout (tests only).
# --print-env PART: the environment the part's decode command gets (sorted KEY=VALUE lines).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
usage() {
    cat <<'HELP'
Usage: bash scripts/build3_candidate_read.sh [--dry-run | --stub] CKPT OUT GPU [PART...]
       bash scripts/build3_candidate_read.sh --print-env PART CKPT OUT GPU
PARTs: wait_c checkin timing gate_panel collision_c holdout retention (default: all, in this order)
Env: B3_READ_LIMIT_<PART> (seconds; WAIT_C 3600, CHECKIN 7200, TIMING 9000, GATE_PANEL 7200, COLLISION_C 4800,
     HOLDOUT 7200, RETENTION 7200), B3_READ_SCRATCH (scratch root), B3_READ_STUB_CRASH (--stub only).
HELP
}
all_parts=(wait_c checkin timing gate_panel collision_c holdout retention)
mode=run
print_part=""
args=()
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) [[ $mode == run ]] || { usage >&2; exit 2; }; mode=dry ;;
        --stub) [[ $mode == run ]] || { usage >&2; exit 2; }; mode=stub ;;
        --print-env) [[ $mode == run && -n "${2:-}" ]] || { usage >&2; exit 2; }; mode=env; print_part=$2; shift ;;
        -*) usage >&2; exit 2 ;;
        *) args+=("$1") ;;
    esac
    shift
done
(( ${#args[@]} >= 3 )) || { usage >&2; exit 2; }
gpu=${args[2]}
[[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "GPU must be one card index" >&2; exit 2; }
parts=("${args[@]:3}")
if [[ $mode == env ]]; then
    (( ${#parts[@]} == 0 )) || { usage >&2; exit 2; }
    parts=("$print_part")
fi
(( ${#parts[@]} )) || parts=("${all_parts[@]}")
seen=" "
for part in "${parts[@]}"; do
    [[ " ${all_parts[*]} " == *" $part "* ]] || { echo "Unknown part $part (expected: ${all_parts[*]})" >&2; exit 2; }
    [[ "$seen" != *" $part "* ]] || { echo "Part $part given twice" >&2; exit 2; }
    seen+="$part "
done
dry=0 stub=0
[[ $mode == dry ]] && dry=1
[[ $mode == stub ]] && stub=1
if (( !stub )) && [[ -n "${B3_READ_STUB_CRASH:-}" ]]; then echo "B3_READ_STUB_CRASH is for --stub only" >&2; exit 2; fi
ckpt=$(realpath -m "${args[0]}") || exit $?
out=$(realpath -m "${args[1]}") || exit $?
[[ "$ckpt" != / && "$out" != / && "$out" != "$ckpt" ]] || { echo "Bad CKPT or OUT" >&2; exit 2; }
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." || exit $?
timing="$RTSTREAM_ROOT/runs/timing"
rt="$RTSTREAM_ROOT/runs/rt_p3"
py="$VLLM_PYTHON"
trainer="$TRAIN_PYTHON"
mod=analysis.exp02.build3_suites
rmod=analysis.exp02.build3_redecode
cmod=analysis.exp02.build3_candidate_read
suites="$timing/build3/suites"
wait_spec="$suites/wait_c/specs_wait_c.jsonl"
specs_r3="$timing/build3/fix_dev/run3/eval_suite_r3/specs_proposed.jsonl"
r3_sha=5b61c84539de9c6b97450c6b318f5c0bc72d9945685053496829a47daa2f81aa
run_dir=${ckpt%/*}
ckpt_rel=${ckpt##*/}
read_name="read_$ckpt_rel"
read_dir="$run_dir/$read_name"
key=$(printf '%s' "$out" | sha256sum | cut -c1-8) || exit $?
sbase=$(realpath -m "${B3_READ_SCRATCH:-$RTSTREAM_ROOT/s/$key}") || exit $?

limit_of() {
    local name="B3_READ_LIMIT_${1^^}" default value
    case "$1" in
        wait_c) default=3600 ;;
        checkin|gate_panel|holdout|retention) default=7200 ;;
        timing) default=9000 ;;
        collision_c) default=4800 ;;
    esac
    value=${!name:-$default}
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "$name must be a positive number of seconds" >&2; return 2; }
    echo "$value"
}
for part in "${parts[@]}"; do limit_of "$part" > /dev/null || exit 2; done
timing_spec() {
    # timing_rl_readck.sh's suite -> specs mapping.
    case "$1" in
        v2) echo "$RTSTREAM_ROOT/runs/dolly_v2/specs/specs.jsonl" ;;
        null_heldout) echo "$rt/null_remarks_checked/specs_null_heldout.jsonl" ;;
        p1) echo "$rt/ood_probes/p1_release/specs_null_p1.jsonl" ;;
        wait_a) echo "$rt/final_tests/specs_wait.jsonl" ;;
        wait_b) echo "$rt/final_tests/specs_wait_b.jsonl" ;;
        content) echo "$rt/eval_specs/specs.jsonl" ;;
    esac
}
timing_suites=(v2 null_heldout p1 wait_a wait_b content)
checkin_spec() {
    # checkin_p2_read.sh decode()'s suite -> specs mapping.
    case "$1" in
        wait_a) echo "$rt/final_tests/specs_wait.jsonl" ;;
        wait_b) echo "$rt/final_tests/specs_wait_b.jsonl" ;;
        null_heldout) echo "$rt/null_remarks_checked/specs_null_heldout.jsonl" ;;
    esac
}
checkin_suites=(wait_a wait_b null_heldout)

# ---------------------------------------------------------------- environment blocks
clean_env() {
    # Start every part from the same base: nothing from the caller's decode settings leaks in.
    local key
    for key in ${!RT_@} ${!VLLM_@} ${!TIMING_READ_@}; do [[ "$key" == VLLM_PYTHON ]] || unset "$key"; done
    # This launcher's own settings were read already; only the --stub stand-ins see theirs.
    for key in ${!B3_READ_@}; do
        if (( !stub )) || [[ "$key" != B3_READ_STUB_* ]]; then unset "$key"; fi
    done
    unset KEEP_RULE_ROUNDED RL_SPLIT_FROM SUITES READ_SEEDS PYTORCH_CUDA_ALLOC_CONF GPUS GPU_MEM_CAP CUDA_VISIBLE_DEVICES
}
# checkin_p2_read.sh lines 25-39 = build3_reference_decode.sh wait_env, verbatim; HOME/TMPDIR ($out/scratch there) = $1.
read_env() {
    export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export HOME="$1" TMPDIR="$1" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
    VLLM_RPC_BASE_PATH=$(realpath -m --relative-to="$PWD" "$TMPDIR") || exit $?
    export VLLM_RPC_BASE_PATH
    export XDG_CACHE_HOME="$HOME/xdg" XDG_CONFIG_HOME="$HOME/config" HF_HOME="$HOME/hf"
    export VLLM_CACHE_ROOT="$HOME/vllm" TRITON_CACHE_DIR="$HOME/triton" CUDA_CACHE_PATH="$HOME/cuda"
    export TORCHINDUCTOR_CACHE_DIR="$HOME/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    export RT_ARM=A RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_THINK_AFTER=0 RT_SYS4=short
    export RT_REPLY_CUE=1 RT_META4=0 RT_BUDGET=1 RT_LIVE_LABEL=1 RT_FMT=0
    export RT_CLEAN5=1 RT_RELAYOUT2=1 RT_EARLYCUE=1 RT_FINALREPLY=1 RT_JOIN_DIGIT=1 RT_JOIN_LETTER=1
    export RT_STRIP_BOX=1 RT_STRIP_BOX_ALL=1 RT_STRIP_BOX_THINK=1 RT_NOW_THINK=1
    export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 RT_STEP_TOPK=20 RT_CONTENT_T=0 RT_EXACT_R=1
    unset RT_TS_INJECT RT_TS_SAMPLE RT_TS_GREEDY RT_TS_MAXTOK RT_MODEL RT_CONTENT_DRAW
    unset RT_DECISION_HEAD RT_DECISION_QUERY RT_R_BIAS RT_NATIVE_RESTRICTED RT_DECISION_POINTS_ONLY RT_HEAD_TURN_ONLY
}
# collision_fix.sh lines 141-158 (gate stage) = build3_reference_redecode.sh collision_env; TMPDIR/HOME = $1.
# collision_phase2.configure() then installs the same RT_* set (build3_suites env-check verifies it key by key).
collision_env() {
    local key
    for key in ${!RT_@} ${!VLLM_@}; do [[ "$key" == VLLM_PYTHON ]] || unset "$key"; done
    source scripts/retention_r1_stream_env.sh
    export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export RT_SENT=punkt RT_EXACT_R=1 RT_CONTENT_DRAW=full RL_SPLIT_FROM=raw KEEP_RULE_ROUNDED=0
    export TMPDIR="$1" HOME="$1" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
    export XDG_CACHE_HOME="$TMPDIR/cache" XDG_CONFIG_HOME="$TMPDIR/config" HF_HOME="$TMPDIR/hf"
    export VLLM_CACHE_ROOT="$TMPDIR/vllm" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
    export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    VLLM_RPC_BASE_PATH=$(realpath -m --relative-to="$PWD" "$TMPDIR") || exit $?
    export VLLM_RPC_BASE_PATH
}
# timing_b38.sh: common block (lines 59-66), the read env (90-92: native, RT_EXACT_R unset), the read phase (204,
# 220-221); TMPDIR ($out/b38/scratch there) = $1.
timing_env() {
    export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    export TMPDIR="$1" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
    export HOME="$TMPDIR/home" HF_HOME="$TMPDIR/hf" XDG_CACHE_HOME="$TMPDIR/xdg" XDG_CONFIG_HOME="$TMPDIR/config"
    export VLLM_CACHE_ROOT="$TMPDIR/vllm" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
    export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 RT_SENT=punkt
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    unset RT_R_BIAS RT_DECISION_HEAD RT_HEAD_TURN_ONLY RT_DECISION_QUERY RT_DECISION_POINTS_ONLY RT_NATIVE_RESTRICTED
    unset RT_EXACT_R
    export RT_STEP_TOPK=20 RT_CONTENT_T=0
    export READ_SEEDS="${READ_SEEDS:-0 1}"
    export TIMING_READ_TMPDIR="$TMPDIR/read" TIMING_READ_RESUME=1 TIMING_READ_DETECTOR=v2
    unset TIMING_READ_DAGGER1 TIMING_READ_PILOT SUITES
}
part_env() {
    clean_env
    case "$1" in
        wait_c|checkin|holdout) read_env "$2" ;;
        timing) timing_env "$2" ;;
        gate_panel|collision_c|retention) collision_env "$2" ;;
    esac
}
set_prefix() {
    # The per-command env of the reference: env CUDA_VISIBLE_DEVICES=... (threshold_eval steps), checkin_p2_read.sh's
    # monitor line, gpujob3's GPUS + CUDA_VISIBLE_DEVICES (timing_b38 assigned_gpu, collision_fix --allocated).
    local cvd=$gpu
    (( stub )) && cvd=
    case "$1" in
        wait_c|checkin|collision_c) pre=(CUDA_VISIBLE_DEVICES="$cvd") ;;
        holdout) pre=(-u RT_CONTENT_T CUDA_VISIBLE_DEVICES="$cvd" RT_CONTENT_DRAW=full RL_SPLIT_FROM=raw
                      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True) ;;
        timing|gate_panel|retention) pre=(GPUS="$gpu" CUDA_VISIBLE_DEVICES="$cvd") ;;
    esac
    if (( stub )) && [[ "$1" == timing ]]; then pre+=(TIMING_READ_STUB=1); fi
}
scratch_of() {
    echo "$sbase/$1"
}

if [[ $mode == env ]]; then
    set_prefix "$print_part"
    ( part_env "$print_part" "$(scratch_of "$print_part")"; exec env "${pre[@]}" env ) \
        | grep -Ev '^(_|SHLVL|OLDPWD)=' | LC_ALL=C sort
    exit "${PIPESTATUS[0]}"
fi

# ---------------------------------------------------------------- helpers
refusals=0
refuse() {
    # A missing prerequisite: --dry-run reports it and goes on.
    if (( dry )); then echo "would refuse: $*"; refusals=$((refusals + 1)); return 0; fi
    echo "Refusing: $*" >&2
    exit 2
}
deadline=0
clamp() {
    # Requested step timeout, clamped to the time left under the part limit.
    local want=${1%s} rest=$((deadline - SECONDS))
    (( rest > 60 )) || { echo "Part limit reached ($part)" >&2; exit 3; }
    echo "$(( want < rest ? want : rest ))s"
}
step() {
    local t
    if (( dry )); then
        printf '%q ' timeout -k 60s "$@"
        printf '\n'
        return 0
    fi
    t=$(clamp "$1") || exit $?
    shift
    timeout -k 60s "$t" "$@" || exit $?
}
check() {
    # Read-only checks run in both modes, so --dry-run also validates suites, pins and the decode env.
    local rc=0
    if (( dry )); then
        printf '%q ' timeout -k 60s "$@"
        printf '\n'
        timeout -k 60s "$@" || { rc=$?; echo "would refuse: check failed (rc $rc)"; }
        return 0
    fi
    timeout -k 60s "$@" || exit $?
}
mark() {
    # Write-once marker; printed only under --dry-run.
    if (( dry )); then echo "write $1: $2"; return 0; fi
    (set -C; printf '%s\n' "$2" > "$1") || exit $?
    [[ -s "$1" ]] || exit 2
}
aside() {
    # Move an incomplete output to <name>.partial_<n>; never delete.
    local path=$1 n=1
    [[ -e "$path" || -L "$path" ]] || return 0
    while [[ -e "$path.partial_$n" || -L "$path.partial_$n" ]]; do n=$((n + 1)); done
    if (( dry )); then echo "would move aside $path -> $path.partial_$n"; return 0; fi
    mv -T -n -- "$path" "$path.partial_$n" || exit $?
    [[ ! -e "$path" && ! -L "$path" ]] || { echo "Could not move aside $path" >&2; exit 2; }
    echo "moved aside $path -> $path.partial_$n"
}
mark_once() {
    # A marker with the same text is kept; any other is moved aside first.
    if (( !dry )) && [[ -e "$1" || -L "$1" ]]; then
        if [[ ! -L "$1" && "$(<"$1")" == "$2" ]]; then return 0; fi
        aside "$1" || exit $?
    fi
    mark "$1" "$2" || exit $?
}
complete() {
    # complete STAMP_FILE STAMP FILE...: a finished shard (every file non-empty, the stamp as written).
    local done=$1 stamp=$2 name
    shift 2
    for name in "$done" "$@"; do [[ -s "$name" && ! -L "$name" ]] || return 1; done
    [[ "$(<"$done")" == "$stamp" ]]
}
reset() {
    local name
    for name in "$@"; do aside "$name" || exit $?; done
}
present() {
    # rc 0 proves nothing: every file a step should have written must exist and be non-empty.
    local name
    (( dry )) && return 0
    for name in "$@"; do
        [[ -s "$name" ]] || { echo "Missing output $name" >&2; exit 2; }
    done
}
disk() {
    local free
    if (( dry )); then echo "df -BG $RTSTREAM_ROOT"; return 0; fi
    if (( stub )); then echo 'stub: no disk floor'; return 0; fi
    free=$(timeout 30s df -BG --output=avail "$RTSTREAM_ROOT" | awk 'NR==2 {sub(/G$/, "", $1); print $1}') || exit $?
    # Rounded up to GiB. Check the boundary in bytes.
    [[ "$free" =~ ^[0-9]+$ && "$free" -ge 30 ]] || { echo 'Below 30 GiB free' >&2; exit 2; }
    if (( free == 30 )); then
        free=$(timeout 30s df -B1 --output=avail "$RTSTREAM_ROOT" | awk 'NR==2 {print $1}') || exit $?
        (( free >= 30*1024**3 )) || { echo 'Below 30 GiB free' >&2; exit 2; }
    fi
}
idle() {
    local busy used
    if (( stub )); then echo 'stub: no GPU'; return 0; fi
    if (( dry )); then
        printf '%q ' timeout -k 60s 30s nvidia-smi -i "$gpu"
        printf '\n'
        echo "require no compute apps and < 2000 MiB used on GPU $gpu"
        return 0
    fi
    timeout -k 60s 30s nvidia-smi -i "$gpu" || exit $?
    busy=$(timeout 30s nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) || exit $?
    used=$(timeout 30s nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) || exit $?
    [[ -z "$busy" && "$used" =~ ^[0-9]+$ && "$used" -lt 2000 ]] || { echo "GPU $gpu busy" >&2; exit 2; }
}
ipc_ok() {
    # vLLM's zmq socket is VLLM_RPC_BASE_PATH (relative to the code dir) + "/" + a 36-character uuid: <= 107.
    local rel
    rel=$(realpath -m --relative-to="$PWD" "$1") || exit $?
    (( ${#rel} + 37 <= 107 )) || refuse "vLLM ipc path $rel/<uuid> has $(( ${#rel} + 37 )) characters (limit 107);" \
        "run from a snapshot under \$RTSTREAM_ROOT or set B3_READ_SCRATCH to a shorter directory"
}
tev=(rtstream.eval.threshold_eval)
(( stub )) && tev=("$cmod" stub-decode)
decode() {
    # threshold_eval with the reference arguments (the CPU stand-in under --stub), under the part limit.
    step "${lim}s" env "${pre[@]}" "$py" -m "${tev[@]}" "$@" || exit $?
}

# ---------------------------------------------------------------- parts
part_wait_c() {
    # build3_reference_decode.sh decode_wait.
    local dest seed summary dump
    dest="$root/eval/wait_c/$(basename "$wait_spec" .jsonl)"
    check 120s env CUDA_VISIBLE_DEVICES= "$py" -m "$mod" verify "$suites" || exit $?
    if [[ -e "$root/suites.json" ]] && ! timeout 60s "$py" -c 'import hashlib, json, sys
suites, out = sys.argv[1:]
digest = hashlib.sha256(open(f"{suites}/manifest.json", "rb").read()).hexdigest()
sys.exit(json.load(open(f"{out}/suites.json")) != dict(suites=suites, manifest_sha256=digest))' "$suites" "$root"; then
        aside "$root/suites.json" || exit $?
    fi
    if [[ ! -e "$root/suites.json" ]]; then
        step 30s "$py" -c 'import hashlib, json, sys
suites, out = sys.argv[1:]
digest = hashlib.sha256(open(f"{suites}/manifest.json", "rb").read()).hexdigest()
with open(f"{out}/suites.json", "x") as f:
    json.dump(dict(suites=suites, manifest_sha256=digest), f, indent=2)' "$suites" "$root" || exit $?
    fi
    step 30s mkdir -p "$dest/dump" || exit $?
    for seed in 0 1; do
        summary="$dest/summary_tsample1.0_s$seed.json"
        dump="$dest/dump/tsample_c0_r1.0_seed$seed.jsonl.gz"
        if complete "$summary.DONE" "$ckpt exact_r" "$summary" "$dump"; then
            echo "skip wait_c seed $seed (complete)"
            continue
        fi
        reset "$summary" "$dump" "$summary.DONE" || exit $?
        decode --model "$ckpt" --specs "$wait_spec" --rule tsample --rule_seed "$seed" --seed "$seed" \
            --taus 1.0 --gpu_mem 0.5 --out "$summary" --dump "$dest/dump" || exit $?
        present "$summary" "$dump" || exit $?
        step 60s gzip -t "$dump" || exit $?
        step 30s "$py" -c 'import json, sys
summary, model, seed = sys.argv[1:]
info = json.load(open(summary))
run = info["runs"][f"tsample_c0_r1.0_seed{seed}"]
if (info["model"] != model or info["seed"] != int(seed) or run["rule_misses"] != 0
        or run["gsm8k"]["n"] != 1141):
    sys.exit("Unexpected exact decode result")' "$summary" "$ckpt" "$seed" || exit $?
        mark "$summary.DONE" "$ckpt exact_r" || exit $?
    done
    mark_once "$root/wait_c.DONE" "$ckpt exact_r" || exit $?
    outputs=("$root/suites.json" "$root/wait_c.DONE")
    for seed in 0 1; do
        outputs+=("$dest/summary_tsample1.0_s$seed.json" "$dest/summary_tsample1.0_s$seed.json.DONE"
                  "$dest/dump/tsample_c0_r1.0_seed$seed.jsonl.gz")
    done
}

part_checkin() {
    # checkin_p2_read.sh decode "$ckpt" "$out" (its start-read budget projection is not part of a candidate read).
    local suite spec dest seed summary dump
    outputs=("$root/decode.DONE")
    for suite in "${checkin_suites[@]}"; do
        spec=$(checkin_spec "$suite")
        dest="$root/eval/$suite/$(basename "$spec" .jsonl)"
        step 30s mkdir -p "$dest/dump" || exit $?
        for seed in 0 1; do
            summary="$dest/summary_tsample1.0_s$seed.json"
            dump="$dest/dump/tsample_c0_r1.0_seed$seed.jsonl.gz"
            outputs+=("$summary" "$summary.DONE" "$dump")
            if complete "$summary.DONE" "$ckpt exact_r" "$summary" "$dump"; then
                echo "skip checkin $suite seed $seed (complete)"
                continue
            fi
            reset "$summary" "$dump" "$summary.DONE" || exit $?
            decode --model "$ckpt" --specs "$spec" --rule tsample --rule_seed "$seed" --seed "$seed" \
                --taus 1.0 --gpu_mem 0.5 --out "$summary" --dump "$dest/dump" || exit $?
            step 60s gzip -t "$dump" || exit $?
            step 30s "$py" -c 'import json, sys
summary, model, seed = sys.argv[1:]
info = json.load(open(summary))
if (info["model"] != model or info["seed"] != int(seed)
        or info["runs"][f"tsample_c0_r1.0_seed{seed}"]["rule_misses"] != 0):
    sys.exit("Unexpected exact decode result")' "$summary" "$ckpt" "$seed" || exit $?
            present "$summary" "$dump" || exit $?
            mark "$summary.DONE" "$ckpt exact_r" || exit $?
        done
    done
    mark_once "$root/decode.DONE" "$ckpt exact_r" || exit $?
}

holdout_receipt='import json, sys
mon, model = sys.argv[1:]
done = json.load(open(f"{mon}/DONE"))
now = json.load(open(f"{mon}/summary.json"))
if done["checkpoint"] != model or now["checkpoint"] != model or done["stops"] != now["stops"]:
    sys.exit("Monitor receipt mismatch")'
part_holdout() {
    # checkin_p2_read.sh lines 131-133 and its output check (lines 135-136).
    local mon="$root/holdout"
    outputs=("$mon/DONE" "$mon/monitor_10/greedy.jsonl" "$mon/monitor_10/episodes.jsonl" "$mon/summary.json")
    if (( !dry )) && [[ -s "${outputs[0]}" && -s "${outputs[1]}" && -s "${outputs[2]}" && -s "${outputs[3]}" ]] \
            && timeout 60s "$py" -c "$holdout_receipt" "$mon" "$ckpt"; then
        echo "skip holdout monitor (complete)"
    else
        aside "$mon" || exit $?
        if (( stub )); then
            step "${lim}s" env "${pre[@]}" "$py" -m "$cmod" stub-holdout "$ckpt" "$mon" || exit $?
        else
            step "${lim}s" env "${pre[@]}" "$trainer" -m analysis.exp02.checkin_p2_monitor "$ckpt" "$mon" --parity-read || exit $?
        fi
    fi
    present "${outputs[@]}" || exit $?
    step 30s "$py" -c "$holdout_receipt" "$mon" "$ckpt" || exit $?
}

misses_py='import sys
from pathlib import Path
from analysis.exp02.timing_b38_read import miss_header, read_misses
print(miss_header(read_misses(Path(sys.argv[1]), False)))'
part_timing() {
    # timing_b38.sh read (lines 214-241) with the generic readck arguments; its B38 registration steps
    # (timing_b38_read verify, the prediction.json qualification header) do not exist for a candidate.
    local suite spec dest seed summary dump ref d detector result rc miss t
    local gate=(scripts/timing_rl_gate.py)
    (( stub )) && gate=(-m "$cmod" stub-gate)
    outputs=()
    for suite in "${timing_suites[@]}"; do
        spec=$(timing_spec "$suite")
        dest="$read_dir/eval/$suite/$(basename "$spec" .jsonl)"
        for seed in 0 1; do
            outputs+=("$dest/summary_tsample1.0_s$seed.json" "$dest/summary_tsample1.0_s$seed.json.DONE"
                      "$dest/dump/tsample_c0_r1.0_seed$seed.jsonl.gz")
        done
    done
    for ref in timing_w2 S; do
        outputs+=("$read_dir/vs_$ref/report.json" "$read_dir/vs_$ref/candidate.jsonl" "$read_dir/vs_$ref/S.jsonl")
    done
    outputs+=("$read_dir/keep_rule.txt" "$read_dir/keep_rule_v1.txt" "$read_dir/full.DONE")
    step 30s mkdir -p "$HOME" || exit $?
    if [[ -L "$root/read" ]]; then
        [[ "$(readlink "$root/read")" == "$read_dir" ]] || { echo "Refusing: $root/read links elsewhere" >&2; exit 2; }
    else
        step 30s ln -sT "$read_dir" "$root/read" || exit $?
    fi
    if (( !dry )) && [[ -s "$read_dir/full.DONE" && "$(<"$read_dir/full.DONE")" == "$sha" ]]; then
        echo "skip timing read and its post steps ($read_dir/full.DONE)"
        present "${outputs[@]}" || exit $?
        return 0
    fi
    # timing_b38.sh removes a stale full.DONE before the read; it is moved aside here.
    aside "$read_dir/full.DONE" || exit $?
    # readck resumes complete shards itself (TIMING_READ_RESUME=1) and refuses incomplete ones: move those aside.
    for suite in "${timing_suites[@]}"; do
        spec=$(timing_spec "$suite")
        dest="$read_dir/eval/$suite/$(basename "$spec" .jsonl)"
        for seed in 0 1; do
            summary="$dest/summary_tsample1.0_s$seed.json"
            dump="$dest/dump/tsample_c0_r1.0_seed$seed.jsonl.gz"
            if complete "$summary.DONE" "$ckpt" "$summary" "$dump"; then
                echo "skip timing $suite seed $seed (complete)"
                continue
            fi
            reset "$summary" "$dump" "$summary.DONE" || exit $?
        done
    done
    for ref in timing_w2 S; do
        d="$read_dir/vs_$ref"
        if [[ -e "$d" || -L "$d" ]] && ! [[ -s "$d/report.json" && -s "$d/candidate.jsonl" && -s "$d/S.jsonl" ]]; then
            aside "$d" || exit $?
        fi
    done
    step "${lim}s" env "${pre[@]}" bash scripts/timing_rl_readck.sh "$run_dir" "$ckpt_rel" "$read_name" || exit $?
    present "${outputs[@]:0:$((${#outputs[@]} - 3))}" || exit $?
    if (( dry )); then
        printf '%q ' timeout -k 60s 1800s env CUDA_VISIBLE_DEVICES= "$py" -c "$misses_py" "$read_dir"
        printf '\n'
    else
        t=$(clamp 1800s) || exit $?
        miss=$(timeout -k 60s "$t" env CUDA_VISIBLE_DEVICES= "$py" -c "$misses_py" "$read_dir") || exit $?
    fi
    for detector in v2 v1; do
        result="$read_dir/keep_rule.txt"
        if [[ "$detector" == v1 ]]; then result="$read_dir/keep_rule_v1.txt"; fi
        aside "$result" || exit $?
        if (( dry )); then
            printf '%q ' timeout -k 60s 600s env CUDA_VISIBLE_DEVICES= "$py" "${gate[@]}" "$read_dir" --full \
                --detector "$detector"
            printf '> %q\n' "$result"
            continue
        fi
        rc=0
        t=$(clamp 600s) || exit $?
        {
            printf '%s\n' "$miss"
            timeout -k 60s "$t" env CUDA_VISIBLE_DEVICES= "$py" "${gate[@]}" "$read_dir" --full \
                --detector "$detector" || rc=$?
        } > "$result"
        cat "$result" || exit $?
        if [[ "$rc" != 0 ]]; then
            [[ "$rc" == 1 ]] && grep -qx 'GATE FAIL' "$result" || exit "$rc"
        fi
    done
    mark "$read_dir/full.DONE" "$sha" || exit $?
    present "${outputs[@]}" || exit $?
}

part_gate_panel() {
    local seed flags=()
    (( stub )) && flags=(--stub)
    check 60s env CUDA_VISIBLE_DEVICES= "$py" -m "$mod" env-check || exit $?
    step "${lim}s" env "${pre[@]}" "$py" -m "$cmod" gate-panel "$ckpt" "$root" "${flags[@]}" || exit $?
    outputs=("$root/decode_mode" "$root/specs.jsonl" "$root/read.json" "$root/decode_projection.json")
    for seed in 0 1 2 3; do
        outputs+=("$root/summary_$seed.json" "$root/summary_$seed.json.DONE" "$root/dump/tsample_c0_r1.0_seed$seed.jsonl.gz")
    done
}

receipt_py='import json, sys
from analysis.exp02.build3_redecode import check_receipt
read, model, digest = sys.argv[1:]
info = json.load(open(read))
check_receipt(info)
sys.exit(info["model"] != model or info["model_sha256"] != digest)'
part_collision_c() {
    # build3_reference_redecode.sh decode_collision (its B3_REF_BUDGET_H projection belongs to the reference launch).
    local coll="$root/collision_c" seed summary dump
    check 60s env CUDA_VISIBLE_DEVICES= "$py" -m "$mod" env-check || exit $?
    check 120s env CUDA_VISIBLE_DEVICES= "$py" -m "$rmod" check-proposal || exit $?
    step 30s "$py" -m rtstream.decode_mode read "$coll" || exit $?
    present "$coll/decode_mode" || exit $?
    step 30s mkdir -p "$coll/dump" || exit $?
    if [[ -e "$coll/specs.jsonl" || -L "$coll/specs.jsonl" ]] \
            && [[ -L "$coll/specs.jsonl" || "$(sha256sum < "$coll/specs.jsonl" | cut -d' ' -f1)" != "$r3_sha" ]]; then
        aside "$coll/specs.jsonl" || exit $?
    fi
    if [[ ! -e "$coll/specs.jsonl" ]]; then step 30s cp -n "$specs_r3" "$coll/specs.jsonl" || exit $?; fi
    if [[ -e "$coll/read.json" || -L "$coll/read.json" ]] \
            && ! timeout 120s env CUDA_VISIBLE_DEVICES= "$py" -c "$receipt_py" "$coll/read.json" "$ckpt" "$sha"; then
        aside "$coll/read.json" || exit $?
    fi
    if [[ ! -e "$coll/read.json" ]]; then
        step 300s env CUDA_VISIBLE_DEVICES= "$py" -m "$rmod" receipt "$coll" --model "$ckpt" --seeds 0 1 2 3 || exit $?
    fi
    present "$coll/specs.jsonl" "$coll/read.json" || exit $?
    outputs=("$root/collision_c.DONE" "$coll/decode_mode" "$coll/read.json" "$coll/specs.jsonl")
    for seed in 0 1 2 3; do
        summary="$coll/summary_$seed.json"
        dump="$coll/dump/tsample_c0_r1.0_seed$seed.jsonl.gz"
        outputs+=("$summary" "$summary.DONE" "$dump")
        if complete "$summary.DONE" "$ckpt exact_r_full" "$summary" "$dump"; then
            echo "skip collision_c seed $seed (complete)"
            continue
        fi
        reset "$summary" "$dump" "$summary.DONE" || exit $?
        decode --model "$ckpt" --specs "$coll/specs.jsonl" --rule tsample --rule_seed "$seed" --seed "$seed" \
            --taus 1.0 --gpu_mem 0.5 --out "$summary" --dump "$coll/dump" || exit $?
        present "$summary" "$dump" || exit $?
        step 60s gzip -t "$dump" || exit $?
        step 30s "$py" -c 'import json, sys
summary, model, seed = sys.argv[1:]
info = json.load(open(summary))
run = info["runs"][f"tsample_c0_r1.0_seed{seed}"]
if (info["model"] != model or info["seed"] != int(seed) or run["rule_misses"] != 0
        or run["gsm8k"]["n"] != 224 or run["dolly"]["n"] != 224):
    sys.exit("Unexpected exact decode result")' "$summary" "$ckpt" "$seed" || exit $?
        step 300s env CUDA_VISIBLE_DEVICES= "$py" -m "$mod" check-collision-dump "$dump" "$coll/specs.jsonl" || exit $?
        mark "$summary.DONE" "$ckpt exact_r_full" || exit $?
    done
    mark_once "$root/collision_c.DONE" "$ckpt exact_r_full r3 $(basename "$specs_r3")" || exit $?
}

part_retention() {
    # collision_fix.sh lines 199-202 (collision_read retention, model = CKPT); one shard.
    local name flags=()
    (( stub )) && flags=(--stub)
    outputs=("$root/retention.json" "$root/draws.json" "$root/greedy.jsonl")
    if (( !dry )) && [[ -s "${outputs[0]}" && -s "${outputs[1]}" && -s "${outputs[2]}" ]]; then
        echo "skip retention (complete)"
    else
        for name in "$root"/*; do
            [[ -e "$name" || -L "$name" ]] || continue
            [[ "$name" == *.partial_* ]] && continue
            aside "$name" || exit $?
        done
        step "${lim}s" env "${pre[@]}" "$trainer" -m "$cmod" retention "$ckpt" "$root" "${flags[@]}" || exit $?
    fi
}

run_part() {
    part=$1
    root="$out/$part"
    scr=$(scratch_of "$part")
    lim=$(limit_of "$part") || exit 2
    deadline=$((SECONDS + lim))
    local extra="" begin
    if [[ -e "$root/DONE" || -L "$root/DONE" ]]; then
        if (( !dry )) && [[ "$(<"$root/DONE")" != "part=$part ckpt=$ckpt model_sha256=$sha "* ]]; then
            echo "Refusing: $root/DONE is from another checkpoint" >&2
            exit 2
        fi
        echo "skip $part: $root/DONE"
        return 0
    fi
    echo "# part $part: limit ${lim}s, scratch $scr"
    idle || exit $?
    disk || exit $?
    step 30s mkdir -p "$root" "$scr" || exit $?
    begin=$SECONDS
    (
        set_prefix "$part"
        part_env "$part" "$scr"
        outputs=()
        "part_$part" || exit $?
        present "${outputs[@]}" || exit $?
    ) || exit $?
    [[ "$part" == timing ]] && extra=" read=$read_dir"
    (( stub )) && extra+=" STUB"
    mark "$root/DONE" "part=$part ckpt=$ckpt model_sha256=$sha wall_s=$((SECONDS - begin)) scratch=$scr$extra" || exit $?
}

# ---------------------------------------------------------------- preflight and run
if (( dry )); then
    echo "# dry run: CKPT $ckpt, OUT $out, GPU $gpu, parts ${parts[*]}, scratch $sbase," \
        "commit $(cat COMMIT 2>/dev/null || echo none)"
fi
if (( !stub )) && [[ ! -f COMMIT ]]; then refuse "run from a hashed snapshot (COMMIT missing in $PWD)"; fi
if [[ ! -s "$ckpt/model.safetensors" || ! -s "$ckpt/DONE" ]]; then refuse "missing checkpoint $ckpt/model.safetensors or DONE"; fi
case "$out/" in "$ckpt/"*) refuse "OUT inside the checkpoint" ;; esac
for part in "${parts[@]}"; do
    case "$part" in
        wait_c) needs=("$wait_spec") ;;
        checkin) needs=("$(checkin_spec wait_a)" "$(checkin_spec wait_b)" "$(checkin_spec null_heldout)") ;;
        timing) needs=(); for suite in "${timing_suites[@]}"; do needs+=("$(timing_spec "$suite")"); done ;;
        collision_c) needs=("$specs_r3") ;;
        *) needs=() ;;
    esac
    for name in "${needs[@]}"; do [[ -s "$name" ]] || refuse "missing specs $name"; done
    if (( !stub )); then
        ipc_ok "$(scratch_of "$part")"
        if [[ "$part" == timing ]]; then ipc_ok "$(scratch_of timing)/read"; fi
    fi
done
if [[ -e "$out" && ! -d "$out" ]]; then refuse "OUT $out is not a directory"; fi
if (( dry )); then
    sha=DRY_RUN
else
    sha=$(timeout 900s sha256sum "$ckpt/model.safetensors" | cut -d' ' -f1) || exit $?
    [[ "$sha" =~ ^[0-9a-f]{64}$ ]] || exit 2
    mkdir -p "$out" || exit $?
    exec {lock}<"$out"
    flock -n "$lock" || { echo "Refusing: another read is running on $out" >&2; exit 2; }
    if [[ -e "$out/candidate.txt" ]]; then
        [[ "$(<"$out/candidate.txt")" == "$ckpt $sha" ]] || { echo "Refusing: $out belongs to another checkpoint" >&2; exit 2; }
    else
        mark "$out/candidate.txt" "$ckpt $sha" || exit $?
    fi
    if (( stub )); then export B3_READ_STUB_LOG="$out/stub_decodes.log"; fi
fi
for part in "${parts[@]}"; do
    run_part "$part" || exit $?
done
if (( dry )); then
    echo "# dry run: $refusals prerequisite(s) would refuse"
else
    echo "# done: ${parts[*]} -> $out$( (( stub )) && echo ' (STUB outputs; never a read)')"
fi
