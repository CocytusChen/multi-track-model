#!/usr/bin/env bash
# Pause GRPO (Stages B and C; docs/method.md): pause episodes over math / events / general (and question-first)
# groups with the structural reward (turnstream.train.pause_env). Defaults: 150 steps, G 8, 64 groups per step,
# lr 1e-6, beta 0.02, lambda 0.1, kappa 10, livemind_tp, round caps 1024 / 2048 (every round from the completing round
# on gets 2048), checkpoints after steps 50 and 100 (OUT/ckpt_<step>), the final in OUT/final, per-episode rollouts
# dumped at steps 0, 50 and 99 (OUT/rollouts_<step>.jsonl). Later arguments override these.
# The general items of the B4t2 SFT are left out of the RL pool (manifest data/dolly/manifests/general_excl_b4t2.json);
# Stage C runs add the C2 keys (--general_excl MANIFEST,data/dolly/manifests/c2_keys.json).
# Usage: scripts/grpo_pause.sh ROLL_GPU TRAIN_GPU RUN INIT [turnstream.train.grpo args ...]   (RL_SEED, WORKER_MAXLEN)
# The main line (reward v3 from the c1dv SFT):
#   TURNSTREAM_PAUSE_PMF=vad2 TURNSTREAM_PAUSE_INDEX=1 WORKER_MAXLEN=12288 scripts/grpo_pause.sh 0 1 sa_c1dvrl_v3 \
#     $TURNSTREAM_ROOT/runs/sa_e_c1dv/final --steps 100 --save_at 50 --b3_reward v3 --dump_at 0 50 99 \
#     --b3_one_round 0.33 --b3_mix 20,16,20,8 --b3_qfirst $TURNSTREAM_ROOT/data/stage_c/qfirst_rl.jsonl \
#     --b3_general_false_end 0.25 --b3_uncapped \
#     --general_excl data/dolly/manifests/general_excl_b4t2.json,data/dolly/manifests/c2_keys.json
set -euo pipefail
source "$(dirname "$0")/lib.sh"
RG=$1; TG=$2; RUN=$3; INIT=$4; shift 4
GRP=$DATA/cf/gsm8k_train/groups.jsonl  # required by the parser; --b3 builds its own pools
EXCL=$E_DIR/data/dolly/manifests/general_excl_b4t2.json
scripts/grpo.sh "$RG" "$TG" "$RUN" "$INIT" "$GRP" --b3 --G 8 --groups_per_step 64 --steps 150 --lr 1e-6 --beta 0.02 \
  --lam 0.1 --kappa 10 --sys livemind_tp --max_round 1024 --max_final 2048 --save_at 50 100 --save_final \
  --dump_at 0 50 99 --final_dir "$RUNS/$RUN/final" --general_excl "$EXCL" --seed "${RL_SEED:-0}" "$@"
