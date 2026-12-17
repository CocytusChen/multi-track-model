#!/usr/bin/env bash
set -euo pipefail

reuse_venvs=false
if [[ ${1:-} == --reuse-venvs ]]; then
    reuse_venvs=true
    shift
fi
dtype_args=()
if [[ ${1:-} == --dtype && $# -ge 2 ]]; then
    dtype_args=("$1" "$2")
    shift 2
fi
if [[ $# -ne 2 ]]; then
    echo "Usage: $0 [--reuse-venvs] [--dtype {float32,bfloat16,config}] FOLDER OUTDIR" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/../lib.sh"
folder=$(realpath -- "$1")
outdir=$(realpath -m -- "$2")
venv_root=$(realpath -m -- "$RTSTREAM_ROOT/venvs_release")

if [[ ! -f "$folder/model.safetensors" ]]; then
    echo "FOLDER must contain model.safetensors" >&2
    exit 2
fi
case "$outdir/" in
    "$folder/"*) echo "OUTDIR must be outside FOLDER" >&2; exit 2 ;;
    "$venv_root/"*) echo "OUTDIR must be outside the release virtual environments" >&2; exit 2 ;;
esac
for label in tf457 tf519; do
    if "$reuse_venvs"; then
        if [[ ! -x "$venv_root/$label/bin/python" ]]; then
            echo "Missing reusable interpreter at $venv_root/$label/bin/python" >&2
            exit 2
        fi
    elif [[ -e "$venv_root/$label" || -L "$venv_root/$label" ]]; then
        echo "Expected a fresh venv path at $venv_root/$label" >&2
        exit 2
    fi
done

mkdir -p -- "$outdir"
if ! "$reuse_venvs"; then
    mkdir -p -- "$venv_root"
fi
export CUDA_VISIBLE_DEVICES="" UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_INSTALLS=4 UV_CONCURRENT_BUILDS=1

run_check() {
    local label=$1 transformers_version=$2 tokenizers_version=$3
    local venv="$venv_root/$label"
    if "$reuse_venvs"; then
        "$venv/bin/python" -IB - "$transformers_version" "$tokenizers_version" <<'PY'
from importlib.metadata import version
import sys

for package, expected in zip(("transformers", "tokenizers"), sys.argv[1:]):
    actual = version(package)
    if actual != expected:
        sys.exit(f"Expected {package}=={expected} in {sys.prefix}, got {actual}")
PY
    else
        uv venv --no-config --python 3.12 "$venv"
        uv pip install --no-config --python "$venv/bin/python" \
            --default-index https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
        uv pip install --no-config --python "$venv/bin/python" \
            "transformers==$transformers_version" "tokenizers==$tokenizers_version" \
            'safetensors==0.8.0' 'jinja2==3.1.6'
    fi

    if ! TMPDIR="$outdir" HF_HOME="$outdir/.hf-cache" XDG_CACHE_HOME="$outdir/.cache" \
        "$venv/bin/python" -IB "$script_dir/load_check.py" "$folder" --outdir "$outdir/$label" "${dtype_args[@]}" \
        2>"$outdir/$label.stderr.log"; then
        cat -- "$outdir/$label.stderr.log" >&2
        return 1
    fi
}

run_check tf457 4.57.1 0.22.2
run_check tf519 5.19.0 0.23.3
"$venv_root/tf519/bin/python" -IB "$script_dir/compare_load_checks.py" \
    "$outdir/tf457/load_check.json" "$outdir/tf519/load_check.json" | tee "$outdir/comparison.json"
