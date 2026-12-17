# Build 3 step 5: the rtstream environment the collision bank and the step-4 partners were generated under
# (scripts/build3_regen.sh job_env = collision_fix.sh pilot/regen). The replays in build3_collision
# (form substitution, stop continuations, resume prompts and rows) differ without it (unit splitting).
# Source from the repository root before any `python -m analysis.exp02.build3_build` stage.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
for key in ${!RT_@}; do unset "$key"; done
source "$(dirname "${BASH_SOURCE[0]}")/retention_r1_stream_env.sh"
export RT_SENT=punkt RT_EXACT_R=1 RT_CONTENT_DRAW=full RL_SPLIT_FROM=raw KEEP_RULE_ROUNDED=0
export RT_CORRVAL=1 RT_HALFSENT=1 RT_HALFSENT_JOINS=all RT_CORR_DIRECT=3 RT_COLLIDE=1
export NLTK_DATA="${NLTK_DATA:-$RTSTREAM_ROOT/nltk_data}"
# Build 3 collision fix, final pools (15 Dec): the final confirm pool (train 52 / eval 35) and the 41 eval addition
# texts (collision_c r3); the --fix build refuses to run without them on the A19 exclusion list.
export B3_CONFIRM_POOL="${B3_CONFIRM_POOL:-$RTSTREAM_ROOT/runs/timing/build3/fix_dev/run3/confirm_pool_r3/confirm_pool.json}"
export B3_EVAL_ADDITIONS="${B3_EVAL_ADDITIONS:-$RTSTREAM_ROOT/runs/timing/build3/fix_dev/run3/eval_suite_r3/heldout_additions.json}"
