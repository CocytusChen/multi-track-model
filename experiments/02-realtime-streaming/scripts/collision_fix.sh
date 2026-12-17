#!/usr/bin/env bash
# One fixed card via gpujob3. The pilot never queues the remaining stages.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
usage() {
    cat <<'HELP'
Usage: bash scripts/collision_fix.sh STAGE [GPU] [--plan plan_v2b] [--limit 40] [--half-share | --control replay] [--shadow-guard] [--tag r2] [--dry-run | --check-output]
CPU stages: plan, project, dry, export
Use --plan plan_v2b for plan, project, regen and export. Required for project and regen.
GPU stages: pilot (200 teacher attempts), regen, policy, topup, gate (includes retention except gate GPU --baseline n1d160, decode only)
Pilot writes pilot2/ or, with --limit 40, pilot2_mini/. Inspect projection.json before regen.
Then run policy, export, topup and gate in order. Supply one idle index. Card 3 is allowed only for topup.
Topup accepts --shadow-guard for logging without CE stops and --control replay for a trajectory without saves.
--half-share on topup or gate selects the 1:7 remedy. --check-output needs no GPU.
--tag r2 selects fresh mix, topup, retention and gate paths ending in _r2 (after _half).
HELP
}
case ${1:-} in -h|--help) usage; exit 0;; esac
phase=${1:?missing stage}
shift
gpu="" shadow="" mode=run suffix="" tag="" flags=() pilot_args=() plan_args=()
while (( $# )); do
    arg=$1
    shift
    case "$arg" in
        --help|-h) usage; exit 0;;
        --dry-run|--check-output|--allocated) mode=$arg;;
        --half-share) [[ -z "$suffix" ]] || exit 2; suffix=_half; flags+=(--half-share);;
        --baseline)
            [[ "$phase" == gate && -z "$suffix" && "${1:-}" == n1d160 ]] || exit 2
            suffix=_n1d160
            flags+=(--baseline n1d160)
            shift;;
        --control)
            [[ "$phase" == topup && -z "$suffix" && "${1:-}" == replay ]] || exit 2
            suffix=_ctrl
            flags+=(--control replay)
            shift;;
        --shadow-guard)
            [[ "$phase" == topup ]] || exit 2
            shadow=1
            flags+=(--shadow-guard);;
        --tag)
            [[ -z "$tag" && "${1:-}" == r2 ]] || exit 2
            tag=$1
            shift;;
        --plan)
            [[ "${1:-}" == plan_v2b && ${#plan_args[@]} == 0 ]] || { echo "Use --plan plan_v2b" >&2; exit 2; }
            plan_args=(--plan plan_v2b)
            shift;;
        --limit)
            [[ "$phase" == pilot && "${1:-}" == 40 && ${#pilot_args[@]} == 0 ]] || exit 2
            pilot_args=(--limit 40)
            shift;;
        *) [[ -z "$gpu" && "$arg" =~ ^(0|[1-9][0-9]*)$ ]] || exit 2; gpu=$arg;;
    esac
done
if [[ -n "$tag" ]]; then
    [[ "$suffix" != _ctrl && "$suffix" != _n1d160 ]] || exit 2
    suffix+=_"$tag"
    flags+=(--tag "$tag")
fi
[[ -z "$suffix" || "$phase" == topup || "$phase" == gate ]] || exit 2
root="$RTSTREAM_ROOT/runs/timing/collision/fix"
stage=$phase$suffix
case "$phase" in
    project|regen)
        (( ${#plan_args[@]} )) || { echo "$phase requires --plan plan_v2b" >&2; exit 2; }
        if [[ "$phase" == project ]]; then stage=plan_v2b; fi;;
    plan) stage=plan_v2b;;
    export) plan_args=(--plan plan_v2b);;
    *) (( ${#plan_args[@]} == 0 )) || exit 2;;
esac
if [[ "$phase" == pilot ]]; then
    stage=pilot2
    if (( ${#pilot_args[@]} )); then stage=pilot2_mini; fi
fi
dest="$root/$stage"
v="$VLLM_PYTHON"
p="$TRAIN_PYTHON"
limit=0
case "$phase" in
    plan) expected=(specs.jsonl heldout.json gate.jsonl manifest.json phrase_exclusion.json);;
    project) expected=(projection.json);;
    dry) expected=(train.jsonl mix.jsonl.gz dry.json);;
    export) expected=(train.jsonl mix.jsonl.gz export.json phrase_exclusion.json);;
    pilot) expected=(attempts.jsonl raw.jsonl.gz cleaned.jsonl.gz accepted.jsonl projection.json); limit=5400;;
    regen) expected=(attempts.jsonl raw.jsonl.gz cleaned.jsonl.gz accepted.jsonl generation.json effective.jsonl); limit=64800;;
    policy) expected=(recovery.jsonl summary_0.json); limit=10800;;
    topup)
        limit=10800
        if [[ "$suffix" == _ctrl ]]; then
            expected=(train_log.jsonl run_info.json DONE)
        else
            expected=(final/model.safetensors final/DONE DONE)
            if [[ "$suffix" == _half* ]]; then expected+=(ckpt_step20/model.safetensors ckpt_step20/DONE); fi
            if [[ -n "$shadow" ]]; then expected+=(train_log.jsonl run_info.json); fi
        fi;;
    gate)
        limit=14400
        expected=(read.json metrics.json judged.jsonl observations.jsonl)
        if [[ "$suffix" == _n1d160 ]]; then
            expected=(read.json)
            for seed in 0 1 2 3; do
                expected+=("summary_$seed.json" "dump/tsample_c0_r1.0_seed$seed.jsonl.gz")
            done
        fi;;
    *) usage >&2; exit 2;;
esac
check_outputs() {
    if [[ "$phase" == gate && "$suffix" != _n1d160 && ! -s "$root/retention$suffix/retention.json" ]]; then
        echo "Missing output $root/retention$suffix/retention.json" >&2
        exit 1
    fi
    if [[ "$phase" == topup ]]; then
        [[ ! -e "$dest/STOPPED_CE.json" ]] || { echo "Stopped $dest" >&2; exit 1; }
        if [[ "$suffix" == _ctrl ]] && { [[ -e "$dest/final" ]] || compgen -G "$dest/ckpt_step*" >/dev/null; }; then
            echo "Unexpected model output in $dest" >&2
            exit 1
        fi
    fi
    for name in "${expected[@]}"; do
        if [[ ! -s "$dest/$name" ]]; then echo "Missing output $dest/$name" >&2; exit 1; fi
    done
}
case "$mode" in
    --check-output) check_outputs; exit 0;;
    --dry-run)
        case "$phase" in
            topup) echo "mix -> $root/mix$suffix, shadow guard ${shadow:-0}";;
            gate)
                if [[ "$suffix" == _n1d160 ]]; then
                    echo "model $RTSTREAM_ROOT/runs/timing/b38/N1d160/final, decode only"
                else
                    echo "model $root/topup$suffix/final, retention -> $root/retention$suffix"
                fi;;
        esac
        echo "$phase -> $dest, required ${expected[*]}, inner timeout ${limit}s, GPU ${gpu:-unassigned}"; exit 0;;
esac
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
for key in ${!RT_@} ${!VLLM_@}; do [[ "$key" == VLLM_PYTHON ]] || unset "$key"; done
source scripts/retention_r1_stream_env.sh
export RT_SENT=punkt RT_EXACT_R=1 RT_CONTENT_DRAW=full RL_SPLIT_FROM=raw KEEP_RULE_ROUNDED=0
case "$phase" in
    dry|pilot|regen)
        # RT_FILLSPAN is per correction spec in this mixed-task batch.
        export RT_CORRVAL=1 RT_HALFSENT=1 RT_HALFSENT_JOINS=all RT_CORR_DIRECT=3;;
esac
export TMPDIR="$root/scratch/$stage" HOME="$root/scratch/$stage" NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
mkdir -p "$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache" XDG_CONFIG_HOME="$TMPDIR/config" HF_HOME="$TMPDIR/hf"
export VLLM_CACHE_ROOT="$TMPDIR/vllm" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
VLLM_RPC_BASE_PATH=$(realpath --relative-to="$PWD" "$TMPDIR")
export VLLM_RPC_BASE_PATH
if (( limit == 0 )); then
    export CUDA_VISIBLE_DEVICES="" RT_COLLIDE=1
    if [[ "$phase" == export ]]; then
        "$v" -m analysis.exp02.collision_topup export "${plan_args[@]}"
    else
        "$v" -m analysis.exp02.collision_fix "$phase" "${plan_args[@]}"
    fi
    check_outputs
    exit 0
fi
[[ "$gpu" =~ ^[0-9]+$ && ( "$gpu" != 3 || "$phase" == topup ) && ! -e "$dest" ]] || { echo "Need one free card (3 only for topup) and fresh $dest" >&2; exit 2; }
# Check before queueing and again under the shared lock. Treat query errors as fatal.
free=$(df -BG --output=avail "$root" | tail -1 | tr -dc 0-9)
(( free >= 30 )) || { echo "Below 30 GiB" >&2; exit 1; }
nvidia-smi -i "$gpu"
busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ -z "$busy" && "$used" =~ ^[0-9]+$ && "$used" -lt 2000 ]] || { echo "Card busy" >&2; exit 1; }
if [[ "$mode" != --allocated ]]; then
    export CUDA_VISIBLE_DEVICES=""
    "$v" -m analysis.exp02.collision_guard preflight "$phase$suffix" "${plan_args[@]:1}"
    if [[ "$phase" == topup ]]; then
        "$p" -m analysis.exp02.collision_topup mix "${flags[@]}"
    fi
    export GJ_STORAGE="$root/gpujob3" SHARE_OK=0 NGPU=1 DISK_MIN=30
    exec bash scripts/gpujob3.sh "collision_$stage" "$gpu" timeout --kill-after=60s "$limit" \
        bash scripts/collision_fix.sh "$phase" "$gpu" --allocated "${plan_args[@]}" "${flags[@]}" "${pilot_args[@]}"
fi
[[ "${GPUS:?run through gpujob3}" == "$gpu" && "${CUDA_VISIBLE_DEVICES:-}" == "$gpu" ]]
mkdir "$dest"
guarded() {
    "$v" -m analysis.exp02.collision_guard "$gpu" "$1" "${@:2}"
}
case "$phase" in
    pilot|regen)
        export RT_COLLIDE=1
        guarded "$dest" "$v" -m analysis.exp02.collision_fix "$phase" "${plan_args[@]}" "${pilot_args[@]}";;
    policy) guarded "$dest" "$v" -m analysis.exp02.collision_read policy;;
    topup) guarded "$dest" "$p" -m analysis.exp02.collision_topup topup "${flags[@]}";;
    gate)
        if [[ "$suffix" != _n1d160 ]]; then
            mkdir "$root/retention$suffix"
            guarded "$root/retention$suffix" "$p" -m analysis.exp02.collision_read retention "${flags[@]}"
            [[ -s "$root/retention$suffix/retention.json" ]]
        fi
        guarded "$dest" "$v" -m analysis.exp02.collision_read gate "${flags[@]}";;
esac
check_outputs
if [[ "$phase" == pilot ]]; then
    cat "$dest/projection.json"
    if grep -Eq '"markdown_alert":[[:space:]]*true' "$dest/projection.json"; then
        echo "Inspect markdown_latex by task. Check collision speech instructions." >&2
    fi
    if grep -Eq '"alert_main":[[:space:]]*true' "$dest/projection.json"; then
        echo "Regeneration stopped. Projected cost exceeds 8 GPU-h." >&2
    fi
fi
