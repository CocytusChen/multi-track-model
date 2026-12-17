#!/usr/bin/env bash
# Usage: p5_paired_check.sh CKPT GPU OUT --cells gsm8k,corr,dolly,null --init_cache DIR
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$repo"
python="$VLLM_PYTHON"
if [[ -n "${P5_CHECK_RATE_LIMIT:-}" ]]; then
    args=("$@")
    cells="gsm8k,corr,dolly,null"
    for ((i=3; i<${#args[@]}-1; i++)); do
        if [[ "${args[i]}" == --cells ]]; then cells="${args[i+1]}"; fi
    done
    rc=0
    "$python" "$P5_CHECK_RATE_LIMIT" "$3" "$cells" || rc=$?
    if [[ "$rc" == 10 ]]; then exit 0; fi
    if [[ "$rc" != 0 ]]; then exit "$rc"; fi
fi
exec "$python" "$repo/scripts/p5_paired_check.py" --gpu_mem "${P5_CHECK_GPU_MEM:-0.5}" "$@"
