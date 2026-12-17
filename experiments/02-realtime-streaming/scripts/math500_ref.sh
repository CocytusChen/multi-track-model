#!/usr/bin/env bash
# Run via gpujob3.sh on a single idle GPU.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
case "${1:-}" in
    math500-reference) [[ $# == 3 ]]; args=("$2" "$3") ;;
    math500-candidate) [[ $# == 4 ]]; args=("$2" "$4" --reference "$3") ;;
    *) exit 2 ;;
esac
[[ "${GPUS:?run via gpujob3}" =~ ^[0-9]+$ && "${CUDA_VISIBLE_DEVICES:-}" == "$GPUS" ]]
nvidia-smi -i "$GPUS"
out=${args[1]}
mkdir -p "$(dirname "$out")"
mkdir "$out"
export TMPDIR="$out/scratch" PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
for key in ${!RT_@} ${!VLLM_@}; do [[ "$key" == VLLM_PYTHON ]] || unset "$key"; done
export HOME="$TMPDIR/home" HF_HOME="$TMPDIR/hf" XDG_CACHE_HOME="$TMPDIR/xdg" XDG_CONFIG_HOME="$TMPDIR/config"
export HF_DATASETS_CACHE="$HF_HOME/datasets" HF_HUB_CACHE="$HF_HOME/hub"
export VLLM_CACHE_ROOT="$TMPDIR/vllm" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$HOME"
VLLM_RPC_BASE_PATH=$(realpath --relative-to="$PWD" "$TMPDIR")
export VLLM_RPC_BASE_PATH
arrows=("$RTSTREAM_DATASETS_CACHE"/HuggingFaceH4___math-500/default/*/*/math-500-test.arrow)
[[ ${#arrows[@]} == 1 && -s "${arrows[0]}" ]]
export RT_MATH500_ARROW="${arrows[0]}" RT_SENT=punkt RT_EXACT_R=1 RT_CONTENT_DRAW=full
source scripts/retention_r1_stream_env.sh
exec "$VLLM_PYTHON" -m analysis.exp02.math500_ref "${args[@]}"
