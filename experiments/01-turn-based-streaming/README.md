# 01: turn-based streaming input

Status: finished (November 2026). Technical report: [docs/report.md](docs/report.md). Method details:
[docs/method.md](docs/method.md). Data and licences: [docs/data.md](docs/data.md). Commands for every report cell:
[docs/reproduce.md](docs/reproduce.md). Model weights are not released.

## What we explored

In this round the user's message arrives one sentence per round. The pretrained Qwen3-1.7B is fine-tuned to think on
every round and to reply "[wait]" until it judges the input complete. The streams (user rounds, thinking, reply) are
interleaved round by round in one ordinary token sequence (layout E).

1. **Stage A, explicit end-of-input mark.** How do the following change accuracy, early answers and retention?
   - the level of the SFT data: format only, full-view content, or content generated round by round from the
     arrived prefix;
   - its coverage of input forms and tasks.

   Does outcome-reward GRPO change early commitment?
2. **Stage B, pauses instead of the mark.** Can the model find the end of the input when silence comes as pause ticks
   drawn from AMI meeting statistics? What do pause SFT and RL with a structural reward add?
3. **Stage C, harder inputs:**
   - inputs where the question comes first;
   - multi-round general text;
   - reward variants (v2, v3);
   - a pause distribution re-measured from headset audio (vad2).

The headline numbers, with their noise gates, are in the report.

## Layout

| path | contents |
|---|---|
| `turnstream/` | the package: trace format, renderers (`render/`), pause model, data builders (`data/`), SFT and GRPO (`train/`), evaluations (`eval/`) |
| `scripts/` | one script per step (`scripts/data/` for the data pipeline); `env.example.sh` |
| `analysis/` | the scripts behind the report tables |
| `data/` | small files: mix manifests, exclusion manifests, AMI pause pmfs (the bulk data is on Hugging Face) |
| `tasks_lmeval/` | the lm-eval task for retention (`ifeval_end_think`) |
| `tests/`, `docs/` | tests; method, data, reproduction notes and the report |

## Reproduce (in this order)

```bash
# 0. install: two environments (training; generation / rollouts / evals), plus an optional Silero one
uv venv -p 3.12 .venv-train && uv pip install -p .venv-train -r requirements/train.txt -e .
uv venv -p 3.12 .venv-vllm  && uv pip install -p .venv-vllm  -r requirements/vllm.txt -e .
cp scripts/env.example.sh env.sh && $EDITOR env.sh && source env.sh   # TURNSTREAM_ROOT (required), interpreters

# 1a. data from the release (no generation): the Hugging Face dataset, then rebuild the SFT mixes
#     https://huggingface.co/datasets/CocytusChen/multi-track-model-01-turn-based-streaming  (one config per licence subset; docs/data.md)
python scripts/data/assemble_mixes.py --out $TURNSTREAM_ROOT/data --items   # --hf defaults to CocytusChen/multi-track-model-01-turn-based-streaming; a local folder also works
scripts/data/stage_c.sh 0 M1      # the other Stage C mixes from the released ones (CPU, deterministic)

# 1b. or rebuild the data from the public sources (GPU for the generation steps; sampled, so not identical)
scripts/data/download.sh          # Dolly jsonl and the AMI annotations (HF datasets load on demand)
scripts/data/ami_pmf.sh           # optional: re-measure the pause pmfs (11 GB AMI headset audio, Silero environment)
scripts/data/cf_groups.sh 0       # operator items and CF groups (GSM8K train / test, events, T7, SQuAD)
scripts/data/gen_stage_a.sh 0     # per-round causal generation (2 shards) -> the Stage A mix tx4wx
scripts/data/stage_b.sh           # the b2p pause mix and the verifiable general items
scripts/data/stage_c.sh 0         # question-first and multi-round general generation, the c1dv mix chain

# 2. train (main line: SFT on c1dv, then GRPO with reward v3; rollouts on GPU 0, trainer on GPU 1)
TURNSTREAM_PAUSE_PMF=vad2 scripts/train_sft.sh 0 sa_e_c1dv $TURNSTREAM_ROOT/data/sa/coldstart_c1dvu_mix.jsonl \
  --layout event --placement asap --epochs 3 --max_steps 345 --lr_scheduler cosine
TURNSTREAM_PAUSE_PMF=vad2 TURNSTREAM_PAUSE_INDEX=1 WORKER_MAXLEN=12288 scripts/grpo_pause.sh 0 1 sa_c1dvrl_v3 \
  $TURNSTREAM_ROOT/runs/sa_e_c1dv/final --steps 100 --save_at 50 --b3_reward v3 --b3_one_round 0.33 \
  --b3_mix 20,16,20,8 --b3_qfirst $TURNSTREAM_ROOT/data/stage_c/qfirst_rl.jsonl --b3_general_false_end 0.25 \
  --b3_uncapped --general_excl data/dolly/manifests/general_excl_b4t2.json,data/dolly/manifests/c2_keys.json

# 3. evaluate (9 sets x 2 prompts, vad2 pauses; retention with lm-eval)
scripts/eval_pause_suite.sh 0 $TURNSTREAM_ROOT/runs/sa_c1dvrl_v3/final $TURNSTREAM_ROOT/runs/sa_c1dvrl_v3/c_pause_vad2
scripts/eval_retention.sh 0 $TURNSTREAM_ROOT/runs/sa_c1dvrl_v3/final $TURNSTREAM_ROOT/runs/sa_c1dvrl_v3/retention

# 4. report tables: the scripts in analysis/ (docs/reproduce.md lists which script makes which table)
```

The other cells of the report (the Stage A tx4wx SFT and GRPO-cf with `scripts/eval_stage_a.sh`, b2p / B3b, c1di /
c12di and their RL arms, second seeds) are listed with their exact options in [docs/reproduce.md](docs/reproduce.md).
Tests: `python -m pytest tests` (the general-item test needs the vLLM environment's lm-eval).

Optional: the product-style baseline `turnstream/eval/eot_gate.py` requires downloading TEN_Turn_Detection
(Apache-2.0, about 16 GB); it is not needed for the main line.

## Citation

```bibtex
@misc{chen2026multitrack01,
  title        = {Multi-Track Model, experiment 01: turn-based streaming input},
  author       = {Chen, Cocytus},
  year         = {2026},
  howpublished = {\url{https://github.com/CocytusChen/multi-track-model}}
}
```
