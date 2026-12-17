#!/usr/bin/env bash
# Snapshot the experiment at HEAD for reproducible runs. Print the snapshot directory.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$E_DIR"
sha=$(git rev-parse --short HEAD)
dest="$RTSTREAM_ROOT/code/$sha"
repo=$(git rev-parse --show-toplevel)
prefix=$(git rev-parse --show-prefix)
mkdir -p "$dest"
tree=HEAD
if [[ -n "$prefix" ]]; then
    tree="HEAD:${prefix%/}"
fi
git -C "$repo" archive "$tree" | tar -x -C "$dest"
git rev-parse HEAD > "$dest/COMMIT"
printf '%s\n' "$dest"
