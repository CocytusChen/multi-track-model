#!/usr/bin/env bash
# P3 cold-start SFT : one run on one GPU.
# Usage: [BASE=... P2_EXAMPLES=... OUT=... OPEN_W=0 TS_W=1 LIMIT=... MAX_STEPS=...] scripts/p3_sft.sh ARM SEED GPU
#   FSDP="shard_grad_op auto_wrap" with GPU a list ("1,2"): one process per GPU under torchrun (4B at 12k)     ARM in A8 | A17 | A8full; data from rtstream.p3_data (runs/rt_p3/data)
set -e
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$E_DIR"
export TMPDIR="${P3_SFT_TMPDIR:-$TMPDIR}"
ARM=$1; SEED=$2; GPU=$3
O=${OUT:-$RTSTREAM_ROOT/runs/rt_p3/sft_${ARM}${SUFFIX:-}_s${SEED}}
mkdir -p "$O" "$TMPDIR"
NP=$(echo "$GPU" | tr ',' '\n' | wc -l)
LAUNCH=(-m smodel.train)
FA=(); [ -n "${FSDP:-}" ] && FA=(--fsdp "$FSDP")
[ "$NP" -gt 1 ] && LAUNCH=(-m torch.distributed.run --nproc_per_node "$NP" --master_port $((29500 + RANDOM % 400)) -m smodel.train)
PYTHONPATH=. CUDA_VISIBLE_DEVICES=$GPU "$TRAIN_PYTHON" "${LAUNCH[@]}" "${FA[@]}" \
  --p2_examples "${P2_EXAMPLES:-$RTSTREAM_ROOT/runs/rt_p3/data/$ARM.jsonl}" --model "${BASE:-$RTSTREAM_ROOT/runs/rt_base_markers}" --out "$O" \
  --open_w "${OPEN_W:-0}" --ts_w "${TS_W:-1}" ${LIMIT:+--limit "$LIMIT"} \
  --layout event --max_len ${MAX_LEN:-4096} --epochs ${EPOCHS:-3} --micro_batch ${MB:-8} --global_batch 64 --backbone_lr 1e-5 --head_lr 1e-5 \
  --warmup_ratio 0.1 --lr_scheduler cosine --weight_decay 1e-4 --max_grad_norm 0.5 --seed $SEED --workers 2 ${MAX_STEPS:+--max_steps $MAX_STEPS} ${NO_SAVE:+--no_save} \
  > "$O/train.log" 2>&1
