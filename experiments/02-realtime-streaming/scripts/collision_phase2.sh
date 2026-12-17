#!/usr/bin/env bash
# bash scripts/collision_phase2.sh GPU_NUMBER [--v2]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
out="$RTSTREAM_ROOT/runs/timing/collision/phase2"
limit=1790
version=()
if [[ ${2:-} == --v2 ]]; then
    out="$out/v2"
    limit=2510
    version=(--v2)
    set -- "$1"
fi
[[ -s "$out/specs.jsonl" && -s "$out/panel_manifest.json" && ! -e "$out/run" ]]
if [[ ${1:-} != --allocated ]]; then
    [[ $# == 1 && $1 =~ ^[0-9]+$ ]]
    export GJ_STORAGE="$out/gpujob3" SHARE_OK=0 NGPU=1 DISK_MIN=30
    exec bash scripts/gpujob3.sh collision_phase2 "$1" timeout --kill-after=8s "${limit}s" bash "$0" --allocated "${version[@]}"
fi
[[ "${GPUS:?run via gpujob3}" =~ ^[0-9]+$ && "${CUDA_VISIBLE_DEVICES:-}" == "$GPUS" ]]
COLLISION_START=$(date +%s)
export COLLISION_START
nvidia-smi -i "$GPUS"
export TMPDIR="$out/scratch" HOME="$out/scratch" PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
for key in ${!RT_@} ${!VLLM_@}; do [[ "$key" == VLLM_PYTHON ]] || unset "$key"; done
export HF_HOME="$TMPDIR/hf" HF_HUB_CACHE="$TMPDIR/hf/hub" HF_DATASETS_CACHE="$TMPDIR/hf/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT="$TMPDIR/vllm" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
export XDG_CACHE_HOME="$TMPDIR/xdg" XDG_CONFIG_HOME="$TMPDIR/config" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR"
VLLM_RPC_BASE_PATH=$(realpath --relative-to="$PWD" "$TMPDIR")
export VLLM_RPC_BASE_PATH
"$VLLM_PYTHON" -m analysis.exp02.collision_phase2 run "${version[@]}"
[[ -s "$out/metrics.json" ]]
