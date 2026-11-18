#!/usr/bin/env bash
# Retention outside the streaming harness (docs/method.md), with lm-evaluation-harness 0.4.13 on the vLLM backend:
#   mmlu               5-shot loglikelihood, no chat template
#   ifeval_end_think   one-round IFEval with the layout E end-of-input mark ("[end of input]") and thinking on; the
#                      reasoning is stripped before scoring (tasks_lmeval/ifeval_end_think). This is the retention
#                      protocol for layout E: the layout's own end mark, the model writes its own think block; the
#                      base model is evaluated under the same conditions.
# The model is evaluated as a plain causal LM (layout E checkpoints are stock Qwen3).
# Usage: scripts/eval_retention.sh GPU MODEL_DIR OUT_DIR [TASKS]   (TASKS default: mmlu,ifeval_end_think)
#   LMEVAL: the lm-eval CLI of the vLLM environment (default lm_eval); GPU_MEM: vLLM gpu_memory_utilization (0.85)
#   BACKEND=hf: the HF backend instead (non-thinking tasks only)
set -euo pipefail
source "$(dirname "$0")/lib.sh"
GPU=$1; M=$2; OUT=$3; TASKS=${4:-mmlu,ifeval_end_think}
mkdir -p "$OUT"
for t in ${TASKS//,/ }; do
  FS=(); CT=(--apply_chat_template)  # MMLU: plain 5-shot loglikelihood (no chat template); IFEval: chat template
  [ "$t" = mmlu ] && { FS=(--num_fewshot 5); CT=(); }
  TH=enable_thinking=False,max_model_len=4096
  [[ $t == *_think ]] && TH="enable_thinking=True,think_end_token=</think>,max_model_len=8192"
  if [ "${BACKEND:-vllm}" = hf ]; then
    CUDA_VISIBLE_DEVICES=$GPU "$LMEVAL" --model hf --model_args "pretrained=$M,dtype=bfloat16,enable_thinking=False" \
      --tasks "$t" "${FS[@]}" --batch_size auto "${CT[@]}" --include_path tasks_lmeval --log_samples \
      --output_path "$OUT/$t" > "$OUT/$t.log" 2>&1
  else
    CUDA_VISIBLE_DEVICES=$GPU "$LMEVAL" --model vllm \
      --model_args "pretrained=$M,dtype=bfloat16,$TH,gpu_memory_utilization=${GPU_MEM:-0.85}" \
      --tasks "$t" "${FS[@]}" --batch_size auto "${CT[@]}" --include_path tasks_lmeval --log_samples \
      --output_path "$OUT/$t" > "$OUT/$t.log" 2>&1
  fi
done
