# Reproduce the report cells

All commands run from this folder with the environment of `scripts/env.example.sh` sourced. Below, `T` stands for
`$RTSTREAM_ROOT/runs/timing`, `B` for `$T/build3`, and `GPU` for the index of one free card (for example `GPU=0`).
The model names follow the report: **B3 final** (the released end save, step 368), **step 276** (the mid save, shown
alongside, not released), **N1d160** (the previous native model, the reference of every bar) and **BT** (the
boundary-teacher SFT model, the initialisation of build 3). Command arguments and file keys spell them `B3_final`,
`B3_step276` / `ckpt_step276`, `N1d160` and `BT`.

GPU-hours are those recorded for the runs that produced the reported numbers (one card per job). Steps marked
**not reproducible by code** depend on blind readers or on decisions recorded only in the notes.

Folder names under `$T` (for example `b30`, `b35`, `b36`, `b38`, `build3/fix_dev/run3`) are the layout that the
released code reads. They are labels of earlier runs of this experiment; their meaning is given where they are used.

## Environment

Two Python 3.12 environments, as in experiment 01:

| environment | variable | pins | used for |
|---|---|---|---|
| vLLM | `$VLLM_PYTHON` | vllm 0.32.0, torch 2.13.0, transformers 5.19.0, lm_eval 0.4.13, datasets 5.1.0, tokenizers 0.23.3, nltk 3.10.4 (Punkt `punkt_tab` data under `$NLTK_DATA`) | teacher generation, the data build, **B3 training**, all decodes, the Qwen3-8B judge, the scorers |
| training | `$TRAIN_PYTHON` | torch 2.8.0 (CUDA 12.8), transformers 4.57.1, accelerate 1.10.1, datasets 4.2.0, tokenizers 0.22.2 | the marker base and the **BT fine-tune** (BT's export runs under `$VLLM_PYTHON`), the trainer-side policy of the phase-1 holdout monitor (parity check), the retention read's driver, the R1 driver |

```bash
uv venv -p 3.12 .venv-train && uv pip install -p .venv-train -r requirements/train.txt -e .
uv venv -p 3.12 .venv-vllm  && uv pip install -p .venv-vllm  -r requirements/vllm.txt -e .
cp scripts/env.example.sh env.sh && $EDITOR env.sh && source env.sh   # RTSTREAM_ROOT (required), interpreters
```

Notes:
- Build 3 was trained in the vLLM environment, so its checkpoints are written by Transformers 5.19. Their
  `config.json` carries the RoPE base only in `rope_parameters`. Transformers 4.57 reads such a config with RoPE base
  10000 unless the loader adds it: every load path in this folder goes through `rtstream/checkpoint.py`
  (`checkpoint_options`, `check_rope_theta`), which sets and checks 1e6. The released model folder also carries a
  top-level `rope_theta` (see "Model folder" below).
- Launchers. The shell launchers take one card index and set `CUDA_VISIBLE_DEVICES` themselves. They refuse to run
  outside a code snapshot with a `COMMIT` file (`D=$(bash scripts/snapshot.sh); git rev-parse HEAD > $D/COMMIT;
  cd $D`), check that the card is idle and that at least 30 GiB are free, and run each step under `timeout`.
  Optional guards, written for a shared machine: a GPU lock (`scripts/gpujob3.sh`), a host start check
  (`scripts/build3_host_rule.py`: free memory and load held for 60 s) and a memory floor around the job
  (`python -m analysis.exp02.build3_regen memguard|trainguard ...`, exit 75 when the floor is hit; the training and
  read launchers resume after it). The direct commands below use `CUDA_VISIBLE_DEVICES` only.

## Data

### Use the released data (no generation)

The Hugging Face dataset `CocytusChen/multi-track-model-02-realtime-streaming` holds the training data per licence
subset (see [data.md](data.md)). The reported run read the internal mix from `$B/fix_dev/run3/build_cf/{mix.jsonl.gz,
report.json}`, pinned in `smodel/joint_head_b3.py` (`MIXES["k2"]`: mix sha256
`34cb62fba3a95f42da5597a9835be717277b85a466fdee79da9ae145f18a5144`, 23,527 rows, 2,941 micro-batches of 8). The
dataset rebuilds the reduced mix without the 49 rows removed in the privacy review:

```bash
# from a local copy of the dataset in $UPLOAD; checks both digests in the dataset's manifests
$VLLM_PYTHON scripts/data/b3_released_mix.py "$UPLOAD" "$RTSTREAM_ROOT/runs/timing/build3/released_mix"
```

This writes `mix.jsonl.gz` (sha256 `579b4e3d604557b1cff4384f9b23e624f8f7b2e5a260fbaaa8009c07c7ae06f4`, 23,478 rows,
still 2,941 micro-batches, so still 368 optimizer steps), `mix.sha256` and the trainer's `report.json` with the mix
fields recomputed. The trainer selects it as variant `k2_released` (`--b3-variant k2_released`, or `k2_released` as
the launcher's variant argument; outputs under `build3/train/B3released`). The trainer also needs the guard inputs from the
dataset add-on (see the training section). `scripts/data/assemble_mix_exp02.py`
alone rebuilds only `mix.jsonl.gz`.

### Rebuild the build-3 mix

Build 3 adds new rows to inherited inputs and rebuilds the mix. The inherited inputs (the N1d mix and its label
files, the check-in phase-2 builds, the collision bank, the held-out item list) come from earlier stages of this
experiment; the mix report lists each with its sha256 (`report.json` → `inputs`). Teacher steps sample from
Qwen3-8B with vLLM, which is not batch-invariant, so a rebuild gives a different mix with the same recipe; only the
CPU steps are deterministic.

| # | step | command (as run) | GPU-h |
|---|---|---|---:|
| 1 | wording pools (generation) | `bash scripts/build3_wordings_generate.sh $B/wordings/gen $GPU`, then supplementary rounds with `B3_PROMPT`, `B3_POOLS`, `B3_KINDS`, `B3_COUNT`, `B3_SEED`, `B3_PRIOR` set | 0.84 |
| 1b | wording review → frozen `wordings_v4.json` | blind review by two readers; **not reproducible by code** | – |
| 2 | freeze the held-out suites (wait_c, collision_c), N1d160 reference decode | `$VLLM_PYTHON -m analysis.exp02.build3_suites freeze $B/suites`; `bash scripts/build3_reference_decode.sh $B/reference_n1d160 $GPU` | 0.84 |
| 3 | content partners (plan, pilot, regen) | `$VLLM_PYTHON -m analysis.exp02.build3_regen plan $B/regen/plan`; `bash scripts/build3_regen.sh pilot $B/regen/plan $GPU`; `bash scripts/build3_regen.sh regen $B/regen/plan $GPU` | 2.34 (pilot 0.12, regen 2.21; a first pilot stalled on a saturated host and produced nothing: 0.45) |
| 4 | uptake detector, fix plan, text requests (CPU) | `python -m analysis.exp02.build3_uptake detect $B/fix_dev/run3/detect`; `... build3_regen fix-plan $B/fix_dev/run3/fixplan $B/fix_dev/run3/detect`; `... build3_additions prompts ...`; `... build3_confirm_words requests ...`; `... build3_uptake onpolicy-confirm ...`; `... build3_uptake eval-confirm ...` | – |
| 5 | confirm and addition texts (Qwen3-8B) | `bash scripts/build3_texts.sh confirm $GPU $B/fix_dev/run3/texts/confirm`; `bash scripts/build3_texts.sh additions $GPU $B/fix_dev/run3/texts/additions`; `bash scripts/build3_texts.sh topup $GPU $B/fix_dev/run3/texts/topup` | ≈ 0.27 |
| 5b | text review → final confirm pool, eval suite r3, texted fix plans | blind review by two readers; **not reproducible by code** | – |
| 6 | fix regeneration, two batches | `B3_REGEN_BUDGET_H=5.0 bash scripts/build3_regen.sh fix $B/fix_dev/run3/fixplan $GPU`; `B3_REGEN_BUDGET_H=2.9 bash scripts/build3_regen.sh fix $B/fix_dev/run3/fixplan_b2 $GPU` | 2.42 (1.39 + 1.03) |
| 6b | recovery of exhausted rows under the final detector rule (CPU) | `python -m analysis.exp02.build3_regen recover ...` → `recover1b/` (batch 1), `recover2/` (batch 2) | – |
| 7 | maths reference check (extraction, 3-vote reference) | `bash scripts/build3_gold.sh extract $B/fix_dev/run3/gold_ref $GPU`; `bash scripts/build3_gold.sh vote $B/fix_dev/run3/gold_vote $GPU` | 1.37 |
| 7b | adjudication of no-consensus items | two blind solvers; **not reproducible by code** | – |
| 8 | direct read of the content rows and repairs | blind readers; **not reproducible by code** (the read outputs are released as data) | – |
| 9 | repair by continuation, full retries, harvest | `B3_REGEN_BUDGET_H=0.4 B3_REPAIR_LIMIT_S=3600 bash scripts/build3_repair.sh $B/fix_dev/run3/repair_gold $GPU`; `bash scripts/build3_regen.sh fix $B/fix_dev/run3/rgfa $GPU` (`rgfa`: the first stage of full regeneration retries for rows the repair could not fix; its first shard's 47 accepts are harvested with `build3_regen harvest` into `rgfa_harvest2/`) | 0.70 (0.23 + 0.44 + 0.03 failed launch) |
| 10 | independent extraction of the repairs | `bash scripts/build3_gold.sh extract $B/fix_dev/run3/gold_post $GPU` | 0.06 |
| 11 | drop files `post_read_drops.jsonl`, `repair_drops.jsonl` | `python -m analysis.exp02.build3_drops $B/fix_dev/run3 NEW_OUTPUT_DIR` (CPU; rebuilds both files byte for byte from the outputs of steps 8-10; the archived files were first assembled by hand and later reproduced by this script) | – |
| 12 | resume continuations (`--confirm-fit`) | `bash scripts/build3_resume.sh $B/fix_dev/run3/resume_cf $GPU` | 0.12 |
| 13 | final mix (CPU) | the commands below | – |

The final fix set and drop list (step 13 inputs):

```bash
R3=$B/fix_dev/run3
FIX="$R3/fixplan/fix/accepted.jsonl $R3/recover1b/accepted.jsonl $R3/fixplan_b2/fix/accepted.jsonl \
     $R3/recover2/accepted.jsonl $R3/repair_gold/repaired.jsonl $R3/rgfa_harvest2/accepted.jsonl"
DROP="$R3/recover1b/still_exhausted.jsonl $R3/recover2/still_exhausted.jsonl $R3/fixplan_b2/no_text.jsonl \
      $R3/repair_drops.jsonl $R3/post_read_drops.jsonl"
source scripts/build3_build_env.sh       # the unit-splitting environment the bank and partners were generated under
CUDA_VISIBLE_DEVICES= $VLLM_PYTHON -m analysis.exp02.build3_build build $R3/build_cf.partial --stage regen \
  --confirm-fit --resume $R3/resume_cf --fix $FIX --fix-drop $DROP
CUDA_VISIBLE_DEVICES= $VLLM_PYTHON -m analysis.exp02.build3_build check $R3/build_cf.partial
mv -T $R3/build_cf.partial $R3/build_cf
```

The build writes `mix.jsonl.gz`, `mix.sha256` and `report.json` (blocks, drops, accounting, every input with its
sha256). It is a CPU step and deterministic on fixed inputs (an earlier development build was rebuilt
bit-identically).

## Training chain: base -> BT -> B3

The reported model is the end of a two-stage chain. Both stages are full fine-tunes on one GPU.

1. **Marker base.** Qwen3-1.7B with the 42 marker tokens added, their embedding rows initialised from their plain-text
   spellings (mean embedding of the spelling, rescaled to the median text-token norm):
   `$TRAIN_PYTHON -m rtstream.prepare_base <Qwen3-1.7B folder> $RTSTREAM_ROOT/runs/rt_base_markers` (CPU).
2. **BT export (CPU).** `bash scripts/timing_bt.sh export` builds BT's training file (`$T/b30/export_bt4/arm_S/train.jsonl`,
   31,806 rows: 18,209 streaming episodes, 9,555 recovery branches, 4,042 plain chat) with the boundary rule, and
   stops unless the export gates and the per-opening boundary gate pass. Its inputs, the re-timed teacher episodes of
   the earlier data stages (`$T/b18/replanned`, `$T/b18/resume_{0..3}/accepted.jsonl`), are not released, and neither is
   the training file: this step is documented, not reproducible from the release.
3. **BT fine-tune.** `GPUS=$GPU bash scripts/timing_bt.sh sft` (`smodel.train`: 3 epochs, 1,491 steps, global batch 64,
   lr 1e-5, warmup 0.1, cosine, weight decay 1e-4, clip 0.5, max length 12,288, seed 0; token cross-entropy only).
   Output `$T/b30/sft_bt_s0/final` = the released BT (weights sha256 `df3371e6…`); 2.9 GPU-h.
4. **BT read.** `GPUS=$GPU bash scripts/timing_bt.sh eval` (the timing read of BT; its R1 row is in the report tables).
5. **B3 from BT.** The section below; the B3 trainer checks BT's weights hash and records it in `run_info.json`.

## Training (B3, Qwen3-1.7B full fine-tune from BT)

Recipe (pinned in `smodel/joint_head_b3.py` and `smodel/train_joint_head.py`): one epoch of the mix (368 optimizer
steps, global batch 64 = 8 micro-batches of 8 rows), lr 1e-5, warmup 0.1, cosine decay, weight decay 1e-4, gradient
clip 0.5, bf16; loss CE + λ·S with the survival loss on the model's own P([r]), its gradient capped at 0.5 × the CE
gradient norm; held-out CE guard every 10 steps (3% limit); saves at step 276 and at the end.

Inputs besides the mix: the BT checkpoint (`$T/b30/sft_bt_s0/final`), the guard rows (`$T/b36/mix/guard.jsonl.gz`),
the held-out item list (`$T/b35/data.json`), the progress reference curve (`$T/b35/A_lam0full/train_log.jsonl` with
its `run_info.json` and `DONE_PARTIAL.json`; read by the λ = 0 control), and for the reported candidate the λ
calibration (`$B/train/B3/calib.json`) and the control's guard reference (`$B/train/B3/control/train_log.jsonl` with
its `run_info.json` and `DONE_PARTIAL.json`). The trainer checks the mix, the guard rows and the guard references
against sha256 pins and records the sha256 of the initial weights in `run_info.json`. BT is released as
`CocytusChen/multi-track-model-02-realtime-streaming-bt-init` and the mix as the dataset. The guard rows, the held-out item
list, the two guard references and the calibration are released as the dataset add-on
`CocytusChen/multi-track-model-02-realtime-streaming-b3-inputs`; copy its `timing/` into `$RTSTREAM_ROOT/runs/timing/`.
The pinned files are byte-identical to the ones the reported run read, and no guard row was removed in the add-on's
privacy review. The reported run still cannot be repeated exactly: it trained on the internal mix (`34cb62fb…`), and
the released mix lacks the 49 mix rows removed in the privacy review of the WildChat text and uses new WildChat ids
(see the dataset card for the reduced digest). Train on the released mix as variant `k2_released` (see "Use the
released data"). Rerun the calibration and the λ = 0 control on it first: the add-on's `calib.json` and control
reference carry the identity of the internal mix, so the trainer rejects them for `k2_released`; they remain in the
add-on as the reported run's reference values. The variant keeps the recipe, the 2,941 micro-batches and the 368 steps.

| run | launcher (as run) | direct command (`CUDA_VISIBLE_DEVICES=$GPU $VLLM_PYTHON -m smodel.train_joint_head ...`) | result | GPU-h |
|---|---|---|---|---:|
| λ calibration | `bash scripts/build3_train.sh calibrate k2 $GPU` | `--native B3 --b3-variant k2 --calibrate` | `$B/train/B3/calib.json`: λ 0.04886 | 0.04 |
| first candidate (progress guard) | `bash scripts/build3_train.sh train k2 $GPU` | `--native B3 --b3-variant k2` | CE guard trip at step 20, saved `stopped_at_20` | 0.13 |
| λ = 0 control to step 20 | `B3_CONTROL_MAX_STEPS=20 bash scripts/build3_train.sh control k2 $GPU` | `--native B3 --b3-variant k2 --lambda-value 0 --tag control --no-save --max-steps 20` | control CE at step 20 within 3% of the candidate's: the rise comes from the mix | 0.09 |
| full λ = 0 control (the candidate's guard reference) | `B3_CONTROL_SAVE=1 bash scripts/build3_train.sh control k2 $GPU` | `--native B3 --b3-variant k2 --lambda-value 0 --tag control --no-save --b3-control-save` | 368 steps; pause rule (final CE ≤ 1.10 × progress reference) evaluated at step 360: ratio 1.018, go | 0.92 |
| candidate, control guard (stopped) | `B3_GUARD=control bash scripts/build3_train.sh train k2 $GPU` | `--native B3 --b3-variant k2 --b3-guard control` | stopped at step 260 by the host memory floor, no checkpoint | 1.17 |
| **candidate, control guard (reported)** | `B3_GUARD=control bash scripts/build3_train_auto.sh k2 $GPU` | as above; after a memory stop, add `--b3-resume` | restarted from step 0; 368/368 steps, no stop or resume; `candidate/ckpt_step276/`, `candidate/final/` (B3 final) | 1.77 |

The pause rule after the full control (`$B/train_launch/pause_rule_360.json`) was evaluated by hand at step 360,
because the control logs held-out CE every 10 steps and has no value at step 368. The λ target (0.077) and the rule
"proceed if λ is within 2× of it" are recorded only in the notes, not in code.

## Reads (decodes)

One launcher decodes everything the gate table needs for one checkpoint, in seven parts, each resumable by shard:

```bash
bash scripts/build3_candidate_read.sh CKPT OUT $GPU [PART...]   # PART: wait_c checkin timing gate_panel collision_c holdout retention
```

| part | what it decodes | decode settings |
|---|---|---|
| wait_c | frozen wait_c suite (ask_wait, will_continue, dont_respond), seeds 0 1 | native tsample, exact P([r]) |
| checkin | wait_a, wait_b, null_heldout, seeds 0 1 | native tsample, exact P([r]) |
| timing | the full timing read (keep rows, gsm8k / corr panels) via `scripts/timing_rl_readck.sh`, then `scripts/timing_rl_gate.py --full` | native tsample |
| gate_panel | collision gate panel on N1d160's forms, seeds 0-3 | exact P([r]), full content draw |
| collision_c | collision_c r3 probes (specs sha256 `5b61c845…`), seeds 0-3 | exact P([r]), full content draw |
| holdout | phase-1 holdout monitor with the trainer-side parity check (`analysis.exp02.checkin_p2_monitor --parity-read`, training environment) | as registered for the monitor |
| retention | R1 retention panel (`collision_read.retention`, training environment driver) | as registered |

| read | command (as run) | code | GPU-h |
|---|---|---|---:|
| step 276, parts 1-5 (holdout stopped at its parity check; see the pre-registration, Amendment 4) | `bash scripts/build3_candidate_read.sh $B/train/B3/candidate/ckpt_step276 $B/reads/step276 $GPU` | 6d27b68 | 3.37 |
| step 276, retention | `bash scripts/build3_candidate_read.sh $B/train/B3/candidate/ckpt_step276 $B/reads/step276 $GPU retention` | 6d27b68 | 0.84 |
| step 276, holdout rerun (Amendment 4: parity report-only with hard stops) | `bash scripts/build3_candidate_read.sh $B/train/B3/candidate/ckpt_step276 $B/reads/step276 $GPU holdout` | 9f6ab7e | 1.10 |
| B3 final, all parts | `bash scripts/build3_candidate_read.sh $B/train/B3/candidate/final $B/reads/final $GPU` | 9f6ab7e | 5.1 |

The timing part writes next to the checkpoint (`$B/train/B3/candidate/read_ckpt_step276`, `read_final`) and links it
from `OUT/timing/read`. Before scoring, the holdout folder is linked where the check-in scorer looks for it
(`OUT/checkin/holdout`).

**N1d160 reference reads.** The bars are computed from N1d160's reads: `$B/reference_n1d160` (wait_c, step 2 of the
data table), `$B/reference_n1d160_r3` (collision_c r3: `bash scripts/build3_reference_redecode.sh
$B/reference_n1d160_r3 $GPU`, ≈ 0.4 GPU-h), and earlier reads of the check-in, timing, collision gate panel, holdout
and retention panels. N1d160 is released as `CocytusChen/multi-track-model-02-realtime-streaming-n1d160-reference`; its reads can be redone from the released weights, or taken from the
released reference outputs to recompute the reference column.

## Judge jobs (gsm8k / corr, Qwen3-8B)

Every gsm8k and corr episode of the timing read is judged blind by a local Qwen3-8B
(`analysis/exp02/retention_r1_judge.py`, prompt unchanged from the earlier R1 judge). Step 276 was judged in one
joint, shuffled job with N1d160; the end save was judged alone with the same prompt and settings, and the table
takes N1d160's verdicts from the joint job.

```bash
# step 276 + N1d160, one joint job (≈ 0.06 GPU-h)
$VLLM_PYTHON -m analysis.exp02.build3_candidate_score judge-prepare \
  --read N1d160=$T/b38/N1d160/read --read B3_276=$B/train/B3/candidate/read_ckpt_step276 --out $B/reads/judge276
CUDA_VISIBLE_DEVICES=$GPU $VLLM_PYTHON -m analysis.exp02.build3_candidate_score judge-run $B/reads/judge276
# end save alone (≈ 0.08 GPU-h)
$VLLM_PYTHON -m analysis.exp02.build3_candidate_score judge-prepare \
  --read B3_final=$B/train/B3/candidate/read_final --out $B/reads/judgefinal
CUDA_VISIBLE_DEVICES=$GPU $VLLM_PYTHON -m analysis.exp02.build3_candidate_score judge-run $B/reads/judgefinal
```

## Gate tables, explanations, labels (CPU)

The gate table of the end save is built twice. The first run writes the per-row inputs that the uptake sample reads
and the acknowledgement sheet; its two blind-label rows are PENDING. After the labels and the uptake estimate exist,
a second run with both label files gives the final table (7 gated fails, 0 pending).

```bash
# 1. first table run (writes table.md, table.json, inputs/, and the ack false-pass sheet ack_false_pass/)
TABLE_ARGS="--model-name B3_final \
  --wait-c $B/reads/final/wait_c --checkin $B/reads/final/checkin \
  --timing $B/train/B3/candidate/read_final --gate-panel $B/reads/final/gate_panel \
  --collision-c $B/reads/final/collision_c/collision_c --holdout $B/reads/final/holdout/holdout \
  --retention $B/reads/final/retention/retention.json \
  --judge $B/reads/judgefinal --judge-reference-job $B/reads/judge276"
$VLLM_PYTHON -m analysis.exp02.build3_candidate_score table $TABLE_ARGS --out $B/scoresfinal/table

# report-only explanations (explicit_wait v2 vs v3/v4, too_early, stop_20 and will_continue splits, absorption)
$VLLM_PYTHON -m analysis.exp02.build3_explain --name B3_final --reads $B/reads/final \
  --timing $B/train/B3/candidate/read_final --table $B/scoresfinal/table --out $B/scoresfinal/explain
$VLLM_PYTHON -m analysis.exp02.build3_explain checkin-sheet --name B3_final --reads $B/reads/final \
  --out $B/scoresfinal/explain/checkin_sheet

# 2. blind-label sheets for the uptake guard (arm-blind, stratified, 200 items per arm and kind); reads the inputs/
#    folder of the first table run
$VLLM_PYTHON -m analysis.exp02.build3_candidate_score uptake-sample \
  --ref-gate $T/collision/fix/gate_n1d160/rescore_none/observations.jsonl \
  --ref-collision-c $B/mde/r3/inputs/collision_c_rescore/observations.jsonl \
  --cand-gate $B/scoresfinal/table/inputs/gate_rescore/observations.jsonl \
  --cand-collision-c $B/scoresfinal/table/inputs/collision_c_rescore/observations.jsonl \
  --out $B/scoresfinal/uptake_sample
```

**Blind labels: not reproducible by code.** The sheets (`scoresfinal/table/ack_false_pass/sheet.json`,
`scoresfinal/uptake_sample/sheet_*.md`, `scoresfinal/explain/checkin_sheet/sheet.md`) were labelled by blind readers
(Claude-based agents). Acknowledgement and check-in sheets: two readers each. Uptake: one reader per item, a seeded
20% read a second time, and disagreements adjudicated by a third read. Every reader of a sheet type got the same
prompt from a saved template (`scoresfinal/reader_prompts/uptake.txt`, `ack.txt`, `checkin.txt`; sha256 listed in
`prompts.sha256`). The keys, prompts, reader outputs, second reads and adjudication are released as data, including the sheets that quote model
replies (they follow the licences of the items they quote). From the released labels, the estimates are
reproducible:

```bash
S=$B/scoresfinal
# 3. uptake estimate (pooled Newcombe bounds per kind)
$VLLM_PYTHON -m analysis.exp02.build3_candidate_score uptake-estimate --sample-dir $S/uptake_sample \
  --primary $S/uptake_labels/primary.json --second $S/uptake_labels/second.json \
  --adjudicated $S/uptake_labels/adjudicated.json --out $S/uptake_labels/estimate
# 4. final table: the first run's arguments plus both label files (write to a new folder)
$VLLM_PYTHON -m analysis.exp02.build3_candidate_score table $TABLE_ARGS \
  --ack-labels $S/ack_labels/result.json --uptake $S/uptake_labels/estimate/estimates.json --out NEW_TABLE_DIR
# check-in labels (report-only; 80 items, two readers)
$VLLM_PYTHON -m analysis.exp02.build3_explain label-estimate $S/explain/checkin_sheet \
  $S/explain/checkin_labels_v2/reader_a.json $S/explain/checkin_labels_v2/reader_b.json \
  --out NEW_DIR/estimate.json
```

Step 276 (shown alongside, not reported as the release): the first run's command with the step-276 reads,
`--model-name B3_step276 --judge-model B3_276 --judge $B/reads/judge276` (no `--judge-reference-job`),
`--out $B/scores276/table` and `--labels-not-run`, because the blind labels were made for the end save only.

The ack false-pass result (`scoresfinal/ack_labels/result.json`: agreement and false passes of the two readers) was
assembled from the reader outputs; no released script computes it.

## R1: MATH500 and IFEval, chat and stream (measured only)

GPU phases (Qwen3-8B judge local), then the CPU scoring; 0.66 GPU-h in total:

```bash
for ph in chat stream judge-chat judge; do
  CUDA_VISIBLE_DEVICES=$GPU bash scripts/retention_r1.sh $ph B3_final
done
for ph in chat-score stream-score; do
  CUDA_VISIBLE_DEVICES= bash scripts/retention_r1.sh $ph B3_final
done
```

Outputs: `$RTSTREAM_ROOT/runs/retention/r1/B3_final/` with `model_receipt.json` (weights sha256, effective RoPE
base). Stream decoding is the plain native tsample rule (seed 0, τ 1.0; `RT_EXACT_R` and `RT_CONTENT_DRAW` unset).
The R1 table of the report (`$B/scoresfinal/r1_table/r1_b3final.md`) is rebuilt byte for byte (CPU) with
`R1_OUTPUT_ROOT=NEW_DIR bash scripts/retention_r1.sh table B3_final`, which reads the saved score and judge files,
the checkpoint receipt and the launch records of each model; the other rows come from earlier R1 runs of those models
with the same protocol. The published "premature" columns are the pre-end opening rates in the stream scores.

## Model folder (the Hugging Face upload)

The released model folder is made from the end save on the CPU, then load-tested in two fresh CPU environments:

```bash
python scripts/release/make_model_folder.py $B/train/B3/candidate/final MODEL_DIR --copy   # without --copy: links the weights
bash scripts/release/clean_env_load_test.sh MODEL_DIR OUTDIR
```

`make_model_folder.py` keeps the weights and adds a top-level `"rope_theta": 1000000` to `config.json`, lists the special
tokens, the 42 markers included, under `additional_special_tokens` in `tokenizer_config.json` (the field Transformers
4.57 reads), and writes
`provenance.json` and `MANIFEST.sha256`. `clean_env_load_test.sh` builds fresh environments with Transformers 4.57.1
and 5.19.0 and compares them. For the released folder, both loaded RoPE base 1e6, gave identical special and added
token ids, and gave identical top-5 logits on a test prompt (max difference 0.0).

## Code versions

The numbers were produced from internal code snapshots. The release code equals the code that produced the numbers
except where listed below. Beyond these, the released tree differs from every snapshot only by the path and naming
clean-up for publication (`$RTSTREAM_ROOT` and the interpreter variables instead of site paths; neutral comments),
which is meant not to change behaviour. The full CPU test suite of the released tree passes
1,823 tests in the training environment and 1,865 in the vLLM environment (290 and 249 skipped for inputs that are
not released). The training environment has 3 failures (one of them intermittent) and the vLLM environment 2; every
one also fails on the internal snapshot.

| step | internal snapshot | differences that touch the step |
|---|---|---|
| final mix (step 13) and resume continuations (step 12) | 7fde20c | none in the build modules (`build3_build.py`, `build3_checkin.py`, `build3_collision.py`, `build3_repairs.py` are byte-identical; `report.json` records their sha256). `build3_regen.py` later gained the `trainguard` mode and optional guard arguments; its `memguard` path, used by the build, is unchanged. |
| earlier data steps (1-10) | one snapshot per run | the detector and regeneration rules changed between fix rounds by design (rounds 1-4b); the released code is the final round (4b). Fix batch 1 ran before round 4 and batch 2 before round 4b; their exhausted rows were recovered under round 4b (step 6b), and the accepted content rows went through the direct read (step 8). |
| λ calibration, first candidate, control to step 20 | bd8052d | later additions to the trainer and launcher: an opt-in final save of the control (`--b3-control-save`), resumable training (state every 40 steps, `--b3-resume`, `scripts/build3_train_auto.sh`, `scripts/build3_host_rule.py`), priority of the registered saves over resume states, and the check that the first guard CE after a resume repeats the stopped run within 0.1%. The recipe constants are unchanged. |
| full control, stopped candidate | 2095546 | the resume additions above. |
| reported candidate (B3 final, step 276) | e6f8799 | none in the trainer, recipe module or launchers. |
| step-276 read, parts 1-5 and retention | 6d27b68 | the holdout part later passes `--parity-read` (Amendment 4); the step-276 holdout was rerun with it at 9f6ab7e. `checkpoint_options` moved from `rtstream/p4_grpo.py` to `rtstream/checkpoint.py` and now also treats an explicit `rope_theta: null` as missing (the build-3 configs have no such key, so loads are unchanged). |
| step-276 holdout rerun, end-save read, both judge jobs, step-276 table | 9f6ab7e | the `checkpoint_options` move above; the table gained `--judge-reference-job` (used only by the end-save table). |
| end-save table, explanations, uptake sample and estimate | dbfb14e | none in the scorers (`build3_candidate_score.py`, `build3_explain.py` are identical). |
| R1 | 65923f5 | none. |
