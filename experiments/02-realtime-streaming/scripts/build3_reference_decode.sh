#!/usr/bin/env bash
# Build 3 step 2: one N1d160 reference decode of the frozen held-out suites.
#   wait_c       seeds 0, 1     exactly as checkin_p2_read.sh decode() (exact_r, layout OUT/eval/<suite>/<stem>)
#   collision_c  seeds 0..3     exactly as collision_fix.sh gate --baseline n1d160 (exact_r_full, gate_n1d160 layout)
# The frozen suite directory comes from B3_SUITES (default $RTSTREAM_ROOT/runs/timing/build3/suites).
# Budget: after wait_c seed 0 (and again after collision_c seed 0) the launch is projected and stopped
# above B3_REF_BUDGET_H GPU-h (default 1.2).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
usage() {
    echo 'Usage: bash scripts/build3_reference_decode.sh [--dry-run] OUT_DIR GPU'
    echo 'Env: B3_SUITES (frozen suites), B3_REF_BUDGET_H (default 1.2). --dry-run prints every command and touches nothing.'
}
dry=0
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --dry-run) dry=1; shift ;;
esac
[[ $# == 2 && "$2" =~ ^[0-9]+$ ]] || { usage >&2; exit 2; }
out=$(realpath -m "$1") || exit $?
gpu=$2
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." || exit $?
timing="$RTSTREAM_ROOT/runs/timing"
model="$timing/b38/N1d160/final"
suites=$(realpath -m "${B3_SUITES:-$timing/build3/suites}") || exit $?
export B3_REF_BUDGET_H="${B3_REF_BUDGET_H:-1.2}"
py="$VLLM_PYTHON"
mod=analysis.exp02.build3_suites
wait_spec="$suites/wait_c/specs_wait_c.jsonl"
wait_dest="$out/eval/wait_c/$(basename "$wait_spec" .jsonl)"
coll_dest="$out/collision_c"
[[ ! -e "$out" ]] || { echo "Refusing existing $out" >&2; exit 2; }

step() {
    if (( dry )); then
        printf '%q ' timeout -k 60s "$@"
        printf '\n'
    else
        timeout -k 60s "$@" || exit $?
    fi
}
disk() {
    local free
    if (( dry )); then echo "df -BG $RTSTREAM_ROOT"; return; fi
    free=$(timeout 30s df -BG --output=avail "$RTSTREAM_ROOT" | awk 'NR==2 {sub(/G$/, "", $1); print $1}') || exit $?
    # Rounded up to GiB. Check the boundary in bytes.
    [[ "$free" =~ ^[0-9]+$ && "$free" -ge 30 ]] || { echo 'Below 30 GiB free' >&2; exit 2; }
    if (( free == 30 )); then
        free=$(timeout 30s df -B1 --output=avail "$RTSTREAM_ROOT" | awk 'NR==2 {print $1}') || exit $?
        (( free >= 30*1024**3 )) || { echo 'Below 30 GiB free' >&2; exit 2; }
    fi
}
check() {
    # Read-only checks run in both modes, so --dry-run also validates the suites and the decode env.
    if (( dry )); then printf '%q ' timeout -k 60s "$@"; printf '\n'; fi
    timeout -k 60s "$@" || exit $?
}
mark() {
    # Write-once marker; printed only under --dry-run.
    if (( dry )); then echo "write $1: $2"; return; fi
    (set -C; printf '%s\n' "$2" > "$1") || exit $?
    [[ -s "$1" ]] || exit 2
}
idle() {
    local busy used
    step 30s nvidia-smi -i "$gpu" || exit $?
    if (( dry )); then echo "require no compute apps and < 2000 MiB used on GPU $gpu"; return; fi
    busy=$(timeout 30s nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) || exit $?
    used=$(timeout 30s nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) || exit $?
    [[ -z "$busy" && "$used" =~ ^[0-9]+$ && "$used" -lt 2000 ]] || { echo "GPU $gpu busy" >&2; exit 2; }
}

# Environment block of checkin_p2_read.sh, verbatim (HOME/TMPDIR under OUT).
wait_env() {
    export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export HOME="$out/scratch" TMPDIR="$out/scratch" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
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

# Environment of collision_fix.sh for the gate stage; collision_phase2.configure() then installs the same
# RT_* set from n1d160_refs/panel/read.json, which env-check verifies key by key.
collision_env() {
    local key
    for key in ${!RT_@} ${!VLLM_@}; do [[ "$key" == VLLM_PYTHON ]] || unset "$key"; done
    source scripts/retention_r1_stream_env.sh
    export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    export RT_SENT=punkt RT_EXACT_R=1 RT_CONTENT_DRAW=full RL_SPLIT_FROM=raw KEEP_RULE_ROUNDED=0
    export TMPDIR="$out/scratch/collision_c" HOME="$out/scratch/collision_c" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
    export XDG_CACHE_HOME="$TMPDIR/cache" XDG_CONFIG_HOME="$TMPDIR/config" HF_HOME="$TMPDIR/hf"
    export VLLM_CACHE_ROOT="$TMPDIR/vllm" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
    export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    VLLM_RPC_BASE_PATH=$(realpath -m --relative-to="$PWD" "$TMPDIR") || exit $?
    export VLLM_RPC_BASE_PATH
}

decode_wait() {
    local seed summary dump begin
    step 30s mkdir -p "$wait_dest/dump" || exit $?
    for seed in 0 1; do
        summary="$wait_dest/summary_tsample1.0_s$seed.json"
        dump="$wait_dest/dump/tsample_c0_r1.0_seed$seed.jsonl.gz"
        begin=$SECONDS
        step 1800s env CUDA_VISIBLE_DEVICES="$gpu" "$py" -m rtstream.eval.threshold_eval \
            --model "$model" --specs "$wait_spec" --rule tsample --rule_seed "$seed" --seed "$seed" \
            --taus 1.0 --gpu_mem 0.5 --out "$summary" --dump "$wait_dest/dump" || exit $?
        step 60s gzip -t "$dump" || exit $?
        step 30s "$py" -c 'import json, sys
summary, model, seed = sys.argv[1:]
info = json.load(open(summary))
run = info["runs"][f"tsample_c0_r1.0_seed{seed}"]
if (info["model"] != model or info["seed"] != int(seed) or run["rule_misses"] != 0
        or run["gsm8k"]["n"] != 1141):
    sys.exit("Unexpected exact decode result")' "$summary" "$model" "$seed" || exit $?
        if (( !dry )); then [[ -s "$summary" && -s "$dump" ]] || exit 2; fi
        mark "$summary.DONE" "$model exact_r" || exit $?
        if [[ "$seed" == 0 ]]; then
            # Reference rates: wait_a 900 specs took 448 s per seed; gate_n1d160 896 specs x 4 seeds
            # were projected at 3,847 s. A collision_c seed (448 specs) is scaled from this shard.
            step 30s "$py" -c 'import os, sys
elapsed = int(sys.argv[1])
collision_seed = elapsed * (3847.45 / 4 * 448 / 896) / (448 * 1141 / 900)
hours = (2 * elapsed + 4 * collision_seed) / 3600
print(f"Projected GPU hours for this launch {hours:.3f} after wait_c s0 ({elapsed}s)")
if hours > float(os.environ["B3_REF_BUDGET_H"]):
    sys.exit("Projection exceeds B3_REF_BUDGET_H")' "$((SECONDS-begin))" || exit $?
        fi
    done
    mark "$out/wait_c.DONE" "$model exact_r" || exit $?
}

decode_collision() {
    local seed summary dump begin
    check 60s env CUDA_VISIBLE_DEVICES= "$py" -m "$mod" env-check || exit $?
    step 30s "$py" -m rtstream.decode_mode read "$coll_dest" || exit $?
    step 30s mkdir "$coll_dest/dump" || exit $?
    step 30s cp -n "$suites/collision_c/specs.jsonl" "$coll_dest/specs.jsonl" || exit $?
    step 300s env CUDA_VISIBLE_DEVICES= "$py" -m "$mod" receipt "$coll_dest" --suites "$suites" \
        --model "$model" --seeds 0 1 2 3 || exit $?
    for seed in 0 1 2 3; do
        summary="$coll_dest/summary_$seed.json"
        dump="$coll_dest/dump/tsample_c0_r1.0_seed$seed.jsonl.gz"
        begin=$SECONDS
        step 1800s env CUDA_VISIBLE_DEVICES="$gpu" "$py" -m rtstream.eval.threshold_eval \
            --model "$model" --specs "$coll_dest/specs.jsonl" --rule tsample --rule_seed "$seed" --seed "$seed" \
            --taus 1.0 --gpu_mem 0.5 --out "$summary" --dump "$coll_dest/dump" || exit $?
        step 60s gzip -t "$dump" || exit $?
        step 30s "$py" -c 'import json, sys
summary, model, seed = sys.argv[1:]
info = json.load(open(summary))
run = info["runs"][f"tsample_c0_r1.0_seed{seed}"]
if (info["model"] != model or info["seed"] != int(seed) or run["rule_misses"] != 0
        or run["gsm8k"]["n"] != 224 or run["dolly"]["n"] != 224):
    sys.exit("Unexpected exact decode result")' "$summary" "$model" "$seed" || exit $?
        step 300s env CUDA_VISIBLE_DEVICES= "$py" -m "$mod" check-collision-dump "$dump" "$coll_dest/specs.jsonl" || exit $?
        if (( !dry )); then [[ -s "$summary" && -s "$dump" ]] || exit 2; fi
        mark "$summary.DONE" "$model exact_r_full" || exit $?
        if [[ "$seed" == 0 ]]; then
            step 30s "$py" -c 'import os, sys
waits, elapsed = map(int, sys.argv[1:])
hours = (waits + 4 * elapsed) / 3600
print(f"Projected GPU hours for this launch {hours:.3f} after collision_c s0 ({elapsed}s)")
if hours > float(os.environ["B3_REF_BUDGET_H"]):
    sys.exit("Projection exceeds B3_REF_BUDGET_H")' "$wait_total" "$((SECONDS-begin))" || exit $?
        fi
    done
    mark "$out/collision_c.DONE" "$model exact_r_full" || exit $?
}

wait_env
check 120s env CUDA_VISIBLE_DEVICES= "$py" -m "$mod" verify "$suites" || exit $?
if (( !dry )); then [[ -s "$model/DONE" && -s "$wait_spec" ]] || exit 2; fi
step 30s mkdir -p "${out%/*}" || exit $?
step 30s mkdir "$out" || exit $?
step 30s mkdir "$HOME" || exit $?
step 30s mkdir -p "$out/scratch/collision_c" || exit $?
step 30s "$py" -c 'import hashlib, json, sys
suites, out = sys.argv[1:]
digest = hashlib.sha256(open(f"{suites}/manifest.json", "rb").read()).hexdigest()
with open(f"{out}/suites.json", "x") as f:
    json.dump(dict(suites=suites, manifest_sha256=digest), f, indent=2)' "$suites" "$out" || exit $?
idle || exit $?
disk || exit $?
start=$SECONDS
decode_wait || exit $?
wait_total=$((SECONDS-start))
collision_env
idle || exit $?
disk || exit $?
decode_collision || exit $?
if (( !dry )); then
    expected=("$out/suites.json" "$out/wait_c.DONE" "$out/collision_c.DONE" "$coll_dest/decode_mode"
              "$coll_dest/read.json" "$coll_dest/specs.jsonl")
    for seed in 0 1; do
        expected+=("$wait_dest/summary_tsample1.0_s$seed.json" "$wait_dest/summary_tsample1.0_s$seed.json.DONE"
                   "$wait_dest/dump/tsample_c0_r1.0_seed$seed.jsonl.gz")
    done
    for seed in 0 1 2 3; do
        expected+=("$coll_dest/summary_$seed.json" "$coll_dest/summary_$seed.json.DONE"
                   "$coll_dest/dump/tsample_c0_r1.0_seed$seed.jsonl.gz")
    done
    for name in "${expected[@]}"; do
        [[ -s "$name" ]] || { echo "Missing output $name" >&2; exit 2; }
    done
fi
mark "$out/DONE" "$model $((SECONDS-start))" || exit $?
