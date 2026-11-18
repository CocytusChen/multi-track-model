#!/usr/bin/env bash
# Placeholder: the released data are rebuilt into the work layout by scripts/data/assemble_mixes.py (Hugging Face
# dataset configs + the id manifests in data/mixes/; docs/data.md). This wrapper only forwards its arguments.
# Usage: scripts/data/assemble_mixes.sh --hf <local dataset dir or hub id> --out $TURNSTREAM_ROOT/data [--items]
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f scripts/data/assemble_mixes.py ] || { echo "scripts/data/assemble_mixes.py is missing" >&2; exit 2; }
exec "${TRAIN_PYTHON:-python}" scripts/data/assemble_mixes.py "$@"
