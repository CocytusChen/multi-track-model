#!/usr/bin/env bash
# Build 3, amendment 2 : N1d160 re-decode of collision_c on the r3 suite version, seeds 0..3,
# exactly as decode_collision in build3_reference_decode.sh (exact_r_full, the same env block, build3_suites
# env-check, receipt, per-seed checks, check-collision-dump). Specs: run3/eval_suite_r3/specs_proposed.jsonl,
# pinned by sha256 in analysis/exp02/build3_redecode.py (any other file is refused by the receipt).
# Layout: OUT/collision_c/{decode_mode,read.json,specs.jsonl,summary_<s>.json[.DONE],dump/...}, OUT/collision_c.DONE,
# OUT/DONE. Budget: after seed 0 the launch is projected and stopped above B3_REF_BUDGET_H GPU-h (default 0.8).
# Every step runs under timeout -k, clamped to an overall cap of B3_REDEC_CAP_S seconds (default 3600).
# --stub: CPU only (CUDA_VISIBLE_DEVICES=), the decode is build3_redecode stub-decode, no nvidia-smi and no disk
# floor; B3_REDEC_MODEL may then name a stand-in model folder. Never use --stub output as a read.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
usage() {
    echo 'Usage: bash scripts/build3_reference_redecode.sh [--dry-run|--stub] OUT_DIR GPU'
    echo 'Env: B3_REF_BUDGET_H (default 0.8), B3_REDEC_CAP_S (default 3600). --dry-run prints every command and'
    echo 'creates nothing (read-only checks still run). --stub: CPU stand-in decode for tests.'
}
dry=0
stub=0
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --dry-run) dry=1; shift ;;
    --stub) stub=1; shift ;;
esac
[[ $# == 2 && "$2" =~ ^[0-9]+$ ]] || { usage >&2; exit 2; }
out=$(realpath -m "$1") || exit $?
gpu=$2
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." || exit $?
timing="$RTSTREAM_ROOT/runs/timing"
model="$timing/b38/N1d160/final"
if [[ -n "${B3_REDEC_MODEL:-}" ]]; then
    (( stub )) || { echo 'B3_REDEC_MODEL is for --stub only' >&2; exit 2; }
    model=$(realpath -m "$B3_REDEC_MODEL") || exit $?
fi
if [[ -n "${B3_REDEC_STUB_DROP:-}" ]] && (( !stub )); then echo 'B3_REDEC_STUB_DROP is for --stub only' >&2; exit 2; fi
specs_r3="$timing/build3/fix_dev/run3/eval_suite_r3/specs_proposed.jsonl"
export B3_REF_BUDGET_H="${B3_REF_BUDGET_H:-0.8}"
cap="${B3_REDEC_CAP_S:-3600}"
[[ "$cap" =~ ^[0-9]+$ ]] || { echo 'B3_REDEC_CAP_S must be seconds' >&2; exit 2; }
py="$VLLM_PYTHON"
mod=analysis.exp02.build3_suites
rmod=analysis.exp02.build3_redecode
coll_dest="$out/collision_c"
[[ ! -e "$out" ]] || { echo "Refusing existing $out" >&2; exit 2; }
deadline=$((SECONDS + cap))

limit() {
    # Requested step timeout, clamped to the time left under the overall cap.
    local want=${1%s} left=$((deadline - SECONDS))
    (( left > 60 )) || { echo "Overall cap of ${cap}s reached" >&2; exit 3; }
    echo "$(( want < left ? want : left ))s"
}
step() {
    local t
    if (( dry )); then
        printf '%q ' timeout -k 60s "$@"
        printf '\n'
    else
        t=$(limit "$1") || exit $?
        shift
        timeout -k 60s "$t" "$@" || exit $?
    fi
}
disk() {
    local free
    if (( dry )); then echo "df -BG $RTSTREAM_ROOT"; return; fi
    if (( stub )); then echo 'stub: no disk floor'; return; fi
    free=$(timeout 30s df -BG --output=avail "$RTSTREAM_ROOT" | awk 'NR==2 {sub(/G$/, "", $1); print $1}') || exit $?
    # Rounded up to GiB. Check the boundary in bytes.
    [[ "$free" =~ ^[0-9]+$ && "$free" -ge 30 ]] || { echo 'Below 30 GiB free' >&2; exit 2; }
    if (( free == 30 )); then
        free=$(timeout 30s df -B1 --output=avail "$RTSTREAM_ROOT" | awk 'NR==2 {print $1}') || exit $?
        (( free >= 30*1024**3 )) || { echo 'Below 30 GiB free' >&2; exit 2; }
    fi
}
check() {
    # Read-only checks run in both modes, so --dry-run also validates the specs pin and the decode env.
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
    if (( stub )); then echo 'stub: no GPU'; return; fi
    step 30s nvidia-smi -i "$gpu" || exit $?
    if (( dry )); then echo "require no compute apps and < 2000 MiB used on GPU $gpu"; return; fi
    busy=$(timeout 30s nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) || exit $?
    used=$(timeout 30s nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) || exit $?
    [[ -z "$busy" && "$used" =~ ^[0-9]+$ && "$used" -lt 2000 ]] || { echo "GPU $gpu busy" >&2; exit 2; }
}
present() {
    # rc 0 proves nothing: every file a step should have written must exist and be non-empty.
    local name
    (( dry )) && return
    for name in "$@"; do
        [[ -s "$name" ]] || { echo "Missing output $name" >&2; exit 2; }
    done
}

# Environment of collision_fix.sh for the gate stage, verbatim from build3_reference_decode.sh collision_env;
# env-check verifies the RT_* set key by key against n1d160_refs/panel/read.json.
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

decode() {
    # threshold_eval exactly as decode_collision; --stub swaps in the CPU stand-in with the same arguments.
    local seed=$1 summary=$2
    local args=(--model "$model" --specs "$coll_dest/specs.jsonl" --rule tsample --rule_seed "$seed" --seed "$seed"
                --taus 1.0 --gpu_mem 0.5 --out "$summary" --dump "$coll_dest/dump")
    if (( stub )); then
        step 300s env CUDA_VISIBLE_DEVICES= "$py" -m "$rmod" stub-decode "${args[@]}" || exit $?
    else
        step 1800s env CUDA_VISIBLE_DEVICES="$gpu" "$py" -m rtstream.eval.threshold_eval "${args[@]}" || exit $?
    fi
}

decode_collision() {
    local seed summary dump begin
    check 60s env CUDA_VISIBLE_DEVICES= "$py" -m "$mod" env-check || exit $?
    step 30s "$py" -m rtstream.decode_mode read "$coll_dest" || exit $?
    present "$coll_dest/decode_mode" || exit $?
    step 30s mkdir "$coll_dest/dump" || exit $?
    step 30s cp -n "$specs_r3" "$coll_dest/specs.jsonl" || exit $?
    step 300s env CUDA_VISIBLE_DEVICES= "$py" -m "$rmod" receipt "$coll_dest" --model "$model" --seeds 0 1 2 3 || exit $?
    present "$coll_dest/specs.jsonl" "$coll_dest/read.json" || exit $?
    for seed in 0 1 2 3; do
        summary="$coll_dest/summary_$seed.json"
        dump="$coll_dest/dump/tsample_c0_r1.0_seed$seed.jsonl.gz"
        begin=$SECONDS
        decode "$seed" "$summary" || exit $?
        present "$summary" "$dump" || exit $?
        step 60s gzip -t "$dump" || exit $?
        if (( stub )); then
            step 30s "$py" -c 'import json, sys
summary, model, seed = sys.argv[1:]
info = json.load(open(summary))
run = info["runs"][f"tsample_c0_r1.0_seed{seed}"]
if (not info.get("stub") or info["model"] != model or info["seed"] != int(seed) or run["rule_misses"] != 0
        or run["gsm8k"]["n"] != 224 or run["dolly"]["n"] != 224):
    sys.exit("Unexpected stub decode result")' "$summary" "$model" "$seed" || exit $?
        else
            step 30s "$py" -c 'import json, sys
summary, model, seed = sys.argv[1:]
info = json.load(open(summary))
run = info["runs"][f"tsample_c0_r1.0_seed{seed}"]
if (info["model"] != model or info["seed"] != int(seed) or run["rule_misses"] != 0
        or run["gsm8k"]["n"] != 224 or run["dolly"]["n"] != 224):
    sys.exit("Unexpected exact decode result")' "$summary" "$model" "$seed" || exit $?
        fi
        step 300s env CUDA_VISIBLE_DEVICES= "$py" -m "$mod" check-collision-dump "$dump" "$coll_dest/specs.jsonl" || exit $?
        mark "$summary.DONE" "$model exact_r_full" || exit $?
        if [[ "$seed" == 0 ]]; then
            # The 14 Dec collision_c seeds took 646 s (first, under load), then about 420, 420 and 300 s.
            step 30s "$py" -c 'import os, sys
spent, elapsed, cap = map(int, sys.argv[1:])
total = spent + 3 * elapsed
hours = total / 3600
print(f"Projected GPU hours for this launch {hours:.3f} after collision_c s0 ({elapsed}s)")
if hours > float(os.environ["B3_REF_BUDGET_H"]):
    sys.exit("Projection exceeds B3_REF_BUDGET_H")
if total > cap:
    sys.exit("Projection exceeds the overall cap B3_REDEC_CAP_S")' "$((SECONDS-start))" "$((SECONDS-begin))" "$cap" || exit $?
        fi
    done
    mark "$out/collision_c.DONE" "$model exact_r_full r3 $(basename "$specs_r3")" || exit $?
}

collision_env
check 120s env CUDA_VISIBLE_DEVICES= "$py" -m "$rmod" check-proposal || exit $?
if (( !dry )); then [[ -s "$model/DONE" && -s "$specs_r3" ]] || { echo "Missing model or specs" >&2; exit 2; }; fi
step 30s mkdir -p "${out%/*}" || exit $?
step 30s mkdir "$out" || exit $?
step 30s mkdir -p "$out/scratch/collision_c" || exit $?
idle || exit $?
disk || exit $?
start=$SECONDS
decode_collision || exit $?
expected=("$out/collision_c.DONE" "$coll_dest/decode_mode" "$coll_dest/read.json" "$coll_dest/specs.jsonl")
for seed in 0 1 2 3; do
    expected+=("$coll_dest/summary_$seed.json" "$coll_dest/summary_$seed.json.DONE"
               "$coll_dest/dump/tsample_c0_r1.0_seed$seed.jsonl.gz")
done
present "${expected[@]}" || exit $?
mark "$out/DONE" "$model $((SECONDS-start))$( (( stub )) && echo ' STUB')" || exit $?
