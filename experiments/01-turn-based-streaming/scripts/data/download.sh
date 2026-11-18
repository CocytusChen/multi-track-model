#!/usr/bin/env bash
# Raw inputs that the builders read from local files (the Hugging Face datasets GSM8K, SQuAD, HotpotQA, MuSiQue,
# IFEval and MATH-500 are loaded through `datasets` / the hub cache when a step needs them):
#   $TURNSTREAM_ROOT/raw/dolly/databricks-dolly-15k.jsonl   databricks/databricks-dolly-15k (CC BY-SA 3.0)
#   $TURNSTREAM_ROOT/raw/ami/x/                             AMI manual annotations v1.6.2 (CC BY 4.0), unpacked
# Usage: scripts/data/download.sh   (training or vLLM environment: needs huggingface_hub; curl, md5sum, unzip)
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
RAW=$TURNSTREAM_ROOT/raw
mkdir -p "$RAW/dolly" "$RAW/ami"
"$TRAIN_PYTHON" - "$RAW/dolly" <<'PY'
import shutil, sys
from huggingface_hub import hf_hub_download
p = hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset")
shutil.copyfile(p, sys.argv[1] + "/databricks-dolly-15k.jsonl")
print("dolly:", sys.argv[1] + "/databricks-dolly-15k.jsonl")
PY
Z=$RAW/ami/ami_public_manual_1.6.2.zip
[ -s "$Z" ] || curl -fL -o "$Z" https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip
echo "b9db091820ca3bd2d8f41a774e43d475  $Z" | md5sum -c -
[ -d "$RAW/ami/x" ] || unzip -q "$Z" -d "$RAW/ami/x"
echo "ami annotations: $RAW/ami/x"
