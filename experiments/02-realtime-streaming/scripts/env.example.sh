# Set a work directory and source this file before running the experiment.
export RTSTREAM_ROOT=/path/to/workdir

# Interpreters and entry points from the pinned environments.
# export TRAIN_PYTHON=/path/to/train-venv/bin/python
# export VLLM_PYTHON=/path/to/vllm-venv/bin/python
# export LMEVAL=/path/to/vllm-venv/bin/lm_eval
# export HF_LMEVAL=/path/to/train-venv/bin/lm_eval

# Model IDs or local snapshots. Defaults and revisions are defined in rtstream/paths.py.
# export RTSTREAM_BASE_MODEL=Qwen/Qwen3-1.7B
# export RTSTREAM_BASE_REVISION=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
# export RTSTREAM_TEACHER_8B=Qwen/Qwen3-8B
# export RTSTREAM_TEACHER_8B_REVISION=b968826d9c46dd6066d109eabc6255188de91218
# export RTSTREAM_TEACHER_32B=Qwen/Qwen3-32B
# export RTSTREAM_TEACHER_FP8=Qwen/Qwen3.8-27B-FP8

# Set local caches and scratch directories when needed.
# export HF_HOME=/path/to/huggingface-cache
# export RTSTREAM_HUB_CACHE=/path/to/huggingface-cache/hub
# export RTSTREAM_DATASETS_CACHE=/path/to/huggingface-cache/datasets
# export RTSTREAM_MEMWATCH=/path/to/host-status.json
# export TMPDIR=/path/to/scratch
# export RTSTREAM_TRANSPORT=/path/to/weight-transport
# export RTSTREAM_REFERENCE_CODE=/path/to/reference-code-snapshot
# export RTSTREAM_N1D160_PREREGISTRATION=/path/to/n1d160_confirmation_preregistration.md
# export RTSTREAM_WORDLIST=/path/to/american-english  # defaults to RTSTREAM_ROOT/raw/american-english
# export RTSTREAM_SHARED_GPU=2
# export RTSTREAM_EXCLUSIVE_GPU=3
