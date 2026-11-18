# Environment for the scripts of this experiment. Copy to env.sh (git-ignored), edit, then `source env.sh`.
export TURNSTREAM_ROOT=/path/to/workdir   # required, no default: generated data, runs, raw inputs, tmp

# Base model (default: the Hugging Face hub id at a pinned revision; or a local snapshot directory).
# export TURNSTREAM_BASE_MODEL=Qwen/Qwen3-1.7B
# export TURNSTREAM_BASE_REVISION=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e

# Interpreters of the environments (requirements/train.txt, vllm.txt, silero.txt). Default: python on PATH.
# export TRAIN_PYTHON=/path/to/.venv-train/bin/python
# export VLLM_PYTHON=/path/to/.venv-vllm/bin/python
# export SILERO_PYTHON=/path/to/.venv-silero/bin/python
# export LMEVAL=/path/to/.venv-vllm/bin/lm_eval

# GRPO control directory (the trainer dumps bf16 weights there every step, about 3.4 GB; a tmpfs is recommended).
# export TURNSTREAM_CTL_DIR=${TMPDIR:-/tmp}/turnstream_rl

# Caches (optional; the libraries' defaults otherwise).
# export HF_HOME=...
# export VLLM_CACHE_ROOT=...
# export TRITON_CACHE_DIR=...
# export TMPDIR=...
