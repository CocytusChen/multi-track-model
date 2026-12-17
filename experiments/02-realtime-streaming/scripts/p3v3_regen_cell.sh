#!/usr/bin/env bash
# Run a prepared P3v3 batch with the P2 teacher and cleaner on one assigned GPU.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$E_DIR"
specs=${1:?spec file}
out=${2:?output directory}
gpu=${3:?assigned GPU}
teacher=${4:?local teacher path}
resamples=${5:?resample cap}
stage4=${6:?stage-4 resample cap}
memory=${7:?GPU memory utilization}
ref_cache=$8
resample_limits=${9:-}

py="$VLLM_PYTHON"
export CUDA_VISIBLE_DEVICES="$gpu" RT_TP=1 PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

"$py" - "$specs" <<'PY'
import importlib.util
import json
import os
from pathlib import Path
import sys

with open(sys.argv[1]) as f:
    noisy = [spec for line in f if (spec := json.loads(line)).get("asr_noise")]
if noisy:
    if importlib.util.find_spec("rtstream.asr_noise") is None:
        sys.exit("P3v3 ASR regeneration requires B4's rtstream.asr_noise integration.")
    from rtstream.format import Ids
    from rtstream.p2_build import episode
    from rtstream.stable_tok import StableTokenizer
    from rtstream.stub_check import load_tokenizer

    from rtstream import paths
    tok = load_tokenizer(Path(paths.root()))
    ids, stable = Ids.of(tok), StableTokenizer(tok)
    for spec in noisy:
        result = episode(spec, tok, ids, stable).spec
        realized = result["asr_noise"]
        if ("align" not in realized
                or (realized["policy"] == "garble1" and not realized.get("garbled_span"))):
            sys.exit(f"{spec['id']}: ASR assignment did not realize with alignment and required garble metadata.")
        expected = spec["asr_noise"].get("heard_text")
        if expected is not None and "".join(text for _, text, _ in result["units"]) != expected:
            sys.exit(f"{spec['id']}: realized speech differs from the real ASR transcript.")
PY
nvidia-smi -i "$gpu"
[ -d "$teacher" ]
[ ! -e "${out}_clean" ]
mkdir -p "$(dirname "$out")"
mkdir "$out"
"$py" - "$specs" "$out/specs.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as src, open(sys.argv[2], "x") as dest:
    json.dump([json.loads(line) for line in src], dest)
PY
if [ -n "$ref_cache" ]; then
    cp "$ref_cache" "$out/ref_think.json"
fi
exec > "$out/run.log" 2>&1
tasks=()
if [ -n "${RT_REGEN_RESAMPLE_TASKS:-}" ]; then
    tasks=(--resample_tasks "$RT_REGEN_RESAMPLE_TASKS")
fi
limits=()
if [ -n "$resample_limits" ]; then
    limits=(--resample_limits "$resample_limits")
fi
"$py" -m rtstream.p2_build --specs "$out/specs.json" --seed 13 --k 1 "${tasks[@]}" "${limits[@]}" \
    --resample_corr "$resamples" --resample_stage4 "$stage4" --gpu_mem "$memory" --teacher "$teacher" --out "$out"
"$py" -m rtstream.p2_clean "$out"
"$py" -m rtstream.p2_audit "${out}_clean" > "${out}_clean/audit.json"
"$py" analysis/exp02/clean_eval.py "${out}_clean" --specs "$(wc -l < "$specs")" > "${out}_clean/eval.json"
touch "$out/DONE"
