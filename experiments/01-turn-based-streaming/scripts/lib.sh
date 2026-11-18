# Sourced by every script in scripts/: checks the environment and sets defaults.
#   TURNSTREAM_ROOT (required): work directory (generated data, runs, raw inputs, tmp); see scripts/env.example.sh
#   TRAIN_PYTHON / VLLM_PYTHON / SILERO_PYTHON: interpreters of the training, vLLM and Silero environments
#     (requirements/{train,vllm,silero}.txt); default: python on PATH. LMEVAL: the lm-eval CLI (default lm_eval).
: "${TURNSTREAM_ROOT:?TURNSTREAM_ROOT is not set (copy scripts/env.example.sh to env.sh, edit it and source it)}"
E_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)  # the experiment folder
cd "$E_DIR"
TRAIN_PYTHON=${TRAIN_PYTHON:-python}
VLLM_PYTHON=${VLLM_PYTHON:-python}
SILERO_PYTHON=${SILERO_PYTHON:-python}
LMEVAL=${LMEVAL:-lm_eval}
BASE_MODEL=${TURNSTREAM_BASE_MODEL:-Qwen/Qwen3-1.7B}
DATA=$TURNSTREAM_ROOT/data
RUNS=$TURNSTREAM_ROOT/runs
export PYTHONUNBUFFERED=1
export PYTHONPATH=$E_DIR${PYTHONPATH:+:$PYTHONPATH}  # the package and analysis/ without an install
mkdir -p "$DATA" "$RUNS" "$TURNSTREAM_ROOT/tmp"
