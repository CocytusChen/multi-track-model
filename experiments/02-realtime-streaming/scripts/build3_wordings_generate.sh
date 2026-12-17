#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

usage() {
    echo 'Usage: bash scripts/build3_wordings_generate.sh [--dry-run] OUT GPU'
    echo 'Optional B3_SEED, B3_PROMPT, B3_COUNT and space-separated B3_KINDS, B3_POOLS, B3_PRIOR.'
}
dry=0
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --dry-run) dry=1; shift ;;
esac
[[ $# == 2 && -n "$1" && "$2" =~ ^[0-9]+$ ]] || { usage >&2; exit 2; }
out=$(realpath -m "$1")
gpu=$2
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${RTSTREAM_ROOT:?}"
py="$VLLM_PYTHON"
export HOME="$out/scratch" TMPDIR="$out/scratch" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export XDG_CACHE_HOME="$HOME/xdg" XDG_CONFIG_HOME="$HOME/config" HF_HOME="$HOME/hf"
export VLLM_CACHE_ROOT="$HOME/vllm" TRITON_CACHE_DIR="$HOME/triton" CUDA_CACHE_PATH="$HOME/cuda"
export TORCHINDUCTOR_CACHE_DIR="$HOME/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
VLLM_RPC_BASE_PATH=$(realpath -m --relative-to="$PWD" "$TMPDIR")
export VLLM_RPC_BASE_PATH

step() {
    if (( dry )); then
        printf '%q ' timeout -k 10s "$@"
        printf '\n'
    else
        timeout -k 10s "$@"
    fi
}

step 30s mkdir -p "$TMPDIR"
step 30s bash -euo pipefail -c '
free=$(df -BG --output=avail "$1" | awk "NR==2 {print \$1}")
if [[ "$free" == 30G ]]; then
    # df rounds up to whole GiB. Resolve the boundary in bytes.
    bytes=$(df -B1 --output=avail "$1" | awk "NR==2 {print \$1}")
    [[ "$bytes" =~ ^[0-9]+$ && "$bytes" -ge 32212254720 ]] || free=0G
fi
[[ "$free" =~ ^[0-9]+G$ && "${free%G}" -ge 30 ]] || { echo "Need 30 GiB free" >&2; exit 2; }
' disk "$out"
for name in candidates.json receipt.json progress.json; do
    step 10s test ! -e "$out/$name"
done
args=(--seed "${B3_SEED:-20261214}")
if [[ -n "${B3_PROMPT:-}" ]]; then args+=(--prompt "$B3_PROMPT"); fi
if [[ -n "${B3_COUNT:-}" ]]; then args+=(--count "$B3_COUNT"); fi
if [[ -n "${B3_POOLS:-}" ]]; then
    read -r -a pools <<< "$B3_POOLS"
    args+=(--pools "${pools[@]}")
fi
if [[ -n "${B3_PRIOR:-}" ]]; then
    read -r -a prior <<< "$B3_PRIOR"
    for dir in "${prior[@]}"; do args+=(--prior "$dir"); done
fi
if [[ -n "${B3_KINDS:-}" ]]; then
    read -r -a kinds <<< "$B3_KINDS"
    args+=(--kinds "${kinds[@]}")
fi
step 30s nvidia-smi -i "$gpu"
step 2880s env CUDA_VISIBLE_DEVICES="$gpu" "$py" -m analysis.exp02.build3_wordings generate "$out" "${args[@]}"
for name in candidates.json receipt.json progress.json; do
    step 10s test -s "$out/$name"
done
