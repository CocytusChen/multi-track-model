#!/usr/bin/env bash
# Retention outside the streaming harness (docs/stage0_design.md §2): MMLU (5-shot loglikelihood, no chat template)
# and IFEval (generation, chat template, non-thinking) with lm-evaluation-harness 0.4.13 on the vLLM backend
# (installed in $RTSTREAM_ROOT/venvs/vllm). BACKEND=hf uses the HF backend in $RTSTREAM_ROOT/venvs/lmeval.
# The model is evaluated as a plain causal LM: layout E checkpoints are stock Qwen3. MS (layout C) checkpoints need
# their backbone exported first (not handled here).
# ifeval_end (tasks_lmeval/): IFEval with the layout E end-of-input mark, since a layout E model waits on open input.
# ifeval_end_think: the same with thinking on (reasoning stripped before scoring; vLLM backend only). This is the
# retention protocol for layout E : the layout's own end-of-input mark, the model writes its own think
# block; base under the same conditions. ifeval / ifeval_end force an empty think block (read as a wait): artefact.
# Usage: scripts/run_retention.sh GPU MODEL_DIR OUT_DIR [TASKS]   (TASKS default: mmlu,ifeval_end_think)
set -e
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$E_DIR"
GPU=$1; M=$2; OUT=$3; TASKS=${4:-mmlu,ifeval_end_think}
include=tasks_lmeval
selection=()
if [[ -n "${RETENTION_MMLU_INCLUDE:-}" ]]; then
  # R1 supplies isolated offline caches and the stock MMLU tasks with the cached dataset path.
  [[ "$TASKS" == mmlu && -n "${RTSTREAM_ROOT:-}" ]] || exit 2
  include=$RETENTION_MMLU_INCLUDE
  selection=(--samples "${RETENTION_MMLU_SAMPLES:?R1 requires subject-specific IDs}")
else
  export HF_DATASETS_CACHE=$RTSTREAM_ROOT/cache/hf_datasets HF_HUB_CACHE=$RTSTREAM_ROOT/cache/huggingface/hub
  export VLLM_CACHE_ROOT=$RTSTREAM_ROOT/tmp/vllm_cache
fi
# SM_DRYRUN=DIR (scripts/queue_dryrun.sh): parse-only, CPU-only; outputs go under DIR; no model, GPU or remote work.
if [ -n "${SM_DRYRUN:-}" ]; then  # lm-eval has no parse-only mode: check the model and the task names only
  [ -e "$M/config.json" ] || echo "DRYRUN WARN missing model: $M" >&2
  for t in ${TASKS//,/ }; do [ $t = mmlu ] || [ -d tasks_lmeval/$t ] || { echo "DRYRUN FAIL unknown task $t" >&2; exit 2; }; done
  echo "DRYRUN retention ok: $TASKS" >&2; exit 0
fi
mkdir -p $OUT
for t in ${TASKS//,/ }; do
  FS=; CT=--apply_chat_template  # MMLU: plain 5-shot loglikelihood (no chat template); IFEval: chat, non-thinking
  [ $t = mmlu ] && { FS="--num_fewshot 5"; CT=; }
  TH=enable_thinking=False,max_model_len=4096
  [[ $t == *_think ]] && TH="enable_thinking=True,think_end_token=</think>,max_model_len=8192"
  if [ "${BACKEND:-vllm}" = hf ]; then
    CUDA_VISIBLE_DEVICES=$GPU "$HF_LMEVAL" --model hf \
      --model_args pretrained=$M,dtype=bfloat16,enable_thinking=False --tasks $t $FS --batch_size auto \
      $CT --include_path "$include" "${selection[@]}" --log_samples --output_path $OUT/$t > $OUT/$t.log 2>&1
  else
    CUDA_VISIBLE_DEVICES=$GPU "$LMEVAL" --model vllm \
      --model_args pretrained=$M,dtype=bfloat16,$TH,gpu_memory_utilization=0.6 \
      --tasks $t $FS --batch_size auto $CT --include_path "$include" "${selection[@]}" --log_samples --output_path $OUT/$t > $OUT/$t.log 2>&1
  fi
done
