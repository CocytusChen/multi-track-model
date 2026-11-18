# Reproduce the report cells

All commands run from this folder with the environment of `scripts/env.example.sh` sourced. `$D` stands for
`$TURNSTREAM_ROOT/data` and `$R` for `$TURNSTREAM_ROOT/runs`. `XL` is the general-item exclusion list of the Stage C
RL runs: `XL=data/dolly/manifests/general_excl_b4t2.json,data/dolly/manifests/c2_keys.json`. Every SFT run uses
`--layout event --placement asap --epochs 3 --max_steps 345 --lr_scheduler cosine` (written `SFT` below). The GRPO
runs take a rollout GPU and a trainer GPU (`0 1` below).

## SFT cells

| cell | mix (`$D/sa/coldstart_<mix>_mix.jsonl`) | pmf | command |
|---|---|---|---|
| sa_e_l2stx4wx (Stage A) | l2s_tx4wx | - | `scripts/train_sft.sh 0 sa_e_l2stx4wx $D/sa/coldstart_l2s_tx4wx_mix.jsonl SFT` |
| sa_e_b2p (Stage B) | b2p | aligned | `scripts/train_sft.sh 0 sa_e_b2p $D/sa/coldstart_b2p_mix.jsonl SFT` |
| sa_e_c1b, sa_e_c1t, sa_e_c1bi (Stage C, think-marker finding) | c1b, c1t, c1bi | aligned | `scripts/train_sft.sh 0 sa_e_c1bi $D/sa/coldstart_c1bi_mix.jsonl SFT` (second seed: `--seed 43`, run sa_e_c1bi_s1) |
| sa_e_c1di, sa_e_c12di | c1diu, c12diu | aligned | `scripts/train_sft.sh 0 sa_e_c1di $D/sa/coldstart_c1diu_mix.jsonl SFT` |
| **sa_e_c1dv** (main line) | c1dvu | vad2 | `TURNSTREAM_PAUSE_PMF=vad2 scripts/train_sft.sh 0 sa_e_c1dv $D/sa/coldstart_c1dvu_mix.jsonl SFT` |

## GRPO cells

Stage A (outcome reward on CF groups, `scripts/grpo_cf.sh`; also runs the Stage A suite on the final):

```bash
TURNSTREAM_STRIP_WAIT=[wait] SYS=livemind_tw scripts/grpo_cf.sh 0 1 sa_g_l2stx4wx_cf $R/sa_e_l2stx4wx/final cf
```

Pause GRPO (`scripts/grpo_pause.sh`). Common Stage C arguments, written `C` below:
`--steps 100 --save_at 50 --b3_one_round 0.33 --b3_mix 20,16,20,8 --b3_qfirst $D/stage_c/qfirst_rl.jsonl --b3_general_false_end 0.25 --general_excl $XL`.
Stage C runs set `TURNSTREAM_PAUSE_INDEX=1 WORKER_MAXLEN=12288`; the second seeds (`_s1`) add `RL_SEED=1`.

| cell | start | arguments |
|---|---|---|
| sa_b3b (`_s1`) | $R/sa_e_b2p/final | `--steps 100 --save_at 50 --b3_reward v2 --b3_one_round 0.33` (no pause index) |
| sa_c1dirl (`_s1`) | $R/sa_e_c1di/final | `C --b3_reward v2` |
| sa_c12dirl | $R/sa_e_c12di/final | `C --b3_reward v2` |
| sa_c1dirlu (`_s1`) | $R/sa_e_c1di/final | `C --b3_reward v2 --b3_uncapped` |
| sa_c1dirlu_v3 (`_s1`) | $R/sa_e_c1di/final | `C --b3_reward v3 --b3_uncapped` |
| **sa_c1dvrl_v3** (main line) | $R/sa_e_c1dv/final | `TURNSTREAM_PAUSE_PMF=vad2`, `C --b3_reward v3 --b3_uncapped` |

For example, the main line:

```bash
TURNSTREAM_PAUSE_PMF=vad2 TURNSTREAM_PAUSE_INDEX=1 WORKER_MAXLEN=12288 scripts/grpo_pause.sh 0 1 sa_c1dvrl_v3 \
  $R/sa_e_c1dv/final --steps 100 --save_at 50 --b3_reward v3 --b3_one_round 0.33 --b3_mix 20,16,20,8 \
  --b3_qfirst $D/stage_c/qfirst_rl.jsonl --b3_general_false_end 0.25 --b3_uncapped \
  --general_excl data/dolly/manifests/general_excl_b4t2.json,data/dolly/manifests/c2_keys.json
```

## Evaluations

- **Pause suite (vad2 main table):** every cell is evaluated with the vad2 pmf, greedy, 9 sets x 2 prompts:
  `scripts/eval_pause_suite.sh 0 $R/<cell>/final $R/<cell>/c_pause_vad2`. The pause index is a property of the model:
  `TURNSTREAM_PAUSE_INDEX=1` (the default of the script) for the models trained with "[pause k]" (c1b onwards), and
  `TURNSTREAM_PAUSE_INDEX=0` for sa_e_b2p and sa_b3b. Pass `TURNSTREAM_PAUSE_PMF=aligned` for the aligned-pmf tables.
  The base model is evaluated the same way (`$TURNSTREAM_BASE_MODEL`, with `TURNSTREAM_PAUSE_INDEX=0`, its native format).
- **Stage A suite:** `TURNSTREAM_STRIP_WAIT=[wait] MAXF=4096 SYS=<sys> scripts/eval_stage_a.sh 0 MODEL OUT cf,math500,retention,stream`
  (SYS: the model's training prompt, e.g. livemind_tw for the tx4w / tx4wx models).
- **Retention only:** `scripts/eval_retention.sh 0 MODEL OUT` (lm-eval MMLU + `ifeval_end_think`).
- Optional diagnostics: `turnstream.eval.think_track` (think as its own track, base model), `analysis/stage_c/lora_prob_check.py`
  (vLLM vs the training forward pass), `turnstream.eval.eot_gate` (product-style baseline; downloads TEN_Turn_Detection).

## Report tables

The scripts behind the report tables are in `analysis/` (their docstrings give the inputs):

| table / finding | script(s) |
|---|---|
| noise gates of every comparison | `analysis/stage_a/repeat_noise.py` |
| Stage A rows, follow-ups, retraction cost | `analysis/stage_a/{eval_rows,lenient,followups,mu_evasion}.py`, `turnstream/eval/claims.py` |
| Stage B pause probe, GSM8K breakdown | `python -m turnstream.eval.pause_probe score`, `analysis/stage_b/gsm8k_breakdown.py` |
| AMI turn ends, AMI caveats | `analysis/stage_b/{ami_turnend,ami_turnend_vad2,ami_sensitivity}.py`, `turnstream/data/ami/gap_audit.py` |
| Stage C and vad2 tables | `analysis/stage_c/{two_seed,v3_compare,rl_compare,retention_split,latency_split,answer_ticks,t7_wait_diag}.py` |
| data and environment checks | `analysis/stage_c/{hazard_audit,render_pause_audit,rl_env_audit,false_end_audit,reward_v3_audit,math_diag}.py` |
| empty-think end-round marker | `analysis/stage_c/{think_struct,think_marker_audit}.py` (table: `docs/think_marker_audit.tsv`) |
| real-time outlook | `analysis/realtime/time_budget.py` |
