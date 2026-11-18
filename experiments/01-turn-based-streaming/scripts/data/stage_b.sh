#!/usr/bin/env bash
# Stage B data (docs/method.md):
#   B1  turnstream.data.stage_a.tx_mixes build_b2: the tx4wx mix rendered with pause ticks -> data/sa/coldstart_b2p_mix.jsonl
#   B2  turnstream.data.stage_b.general_items build (vLLM environment: lm-eval's IFEval instruction classes)
#       -> data/stage_b/general_{train,eval}.jsonl (verifiable general items: Dolly tasks + our constraint sentences)
# Usage: scripts/data/stage_b.sh   (CPU)
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
"$TRAIN_PYTHON" -m turnstream.data.stage_a.tx_mixes build_b2
"$VLLM_PYTHON" -m turnstream.data.stage_b.general_items build
echo "b2p: $DATA/sa/coldstart_b2p_mix.jsonl; general items: $DATA/stage_b/general_{train,eval}.jsonl"
