# Shared settings for the experiment's shell entry points.
: "${RTSTREAM_ROOT:?Set RTSTREAM_ROOT to the work directory (see scripts/env.example.sh)}"
RTSTREAM_ROOT=$(realpath -m -- "$RTSTREAM_ROOT")
export RTSTREAM_ROOT
E_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$E_DIR${PYTHONPATH:+:$PYTHONPATH}"
export TRAIN_PYTHON="${TRAIN_PYTHON:-python}" VLLM_PYTHON="${VLLM_PYTHON:-python}"
export HF_HOME="${HF_HOME:-$RTSTREAM_ROOT/cache/huggingface}"
export RTSTREAM_HUB_CACHE="${RTSTREAM_HUB_CACHE:-${HF_HUB_CACHE:-$HF_HOME/hub}}"
export RTSTREAM_DATASETS_CACHE="${RTSTREAM_DATASETS_CACHE:-${HF_DATASETS_CACHE:-$HF_HOME/datasets}}"
export NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
export TMPDIR="${TMPDIR:-$RTSTREAM_ROOT/tmp}"
export RTSTREAM_TRANSPORT="${RTSTREAM_TRANSPORT:-$RTSTREAM_ROOT/tmp/sm_p4}"
LMEVAL=${LMEVAL:-lm_eval}
HF_LMEVAL=${HF_LMEVAL:-$LMEVAL}

rtstream_snapshot() {
    "$VLLM_PYTHON" -c 'import sys; from rtstream.paths import base_model, model_snapshot, teacher_model
role = sys.argv[1]
print(model_snapshot(base_model() if role == "base" else teacher_model(role)))' "$1"
}
