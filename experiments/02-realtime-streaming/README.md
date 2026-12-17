# 02: real-time streaming

Status: finished (December 2026). Technical report: [docs/report.md](docs/report.md). Method details:
[docs/method.md](docs/method.md). Data and licences: [docs/data.md](docs/data.md). Commands for every report cell:
[docs/reproduce.md](docs/reproduce.md).

Weights: [CocytusChen/multi-track-model-02-realtime-streaming](https://huggingface.co/CocytusChen/multi-track-model-02-realtime-streaming).
Training start ([BT](https://huggingface.co/CocytusChen/multi-track-model-02-realtime-streaming-bt-init)) and gate reference
([N1d160](https://huggingface.co/CocytusChen/multi-track-model-02-realtime-streaming-n1d160-reference)) are released too.
Data: [CocytusChen/multi-track-model-02-realtime-streaming](https://huggingface.co/datasets/CocytusChen/multi-track-model-02-realtime-streaming).
The B3 trainer's guard rows, held-out item list and guard references are in the dataset add-on
[CocytusChen/multi-track-model-02-realtime-streaming-b3-inputs](https://huggingface.co/datasets/CocytusChen/multi-track-model-02-realtime-streaming-b3-inputs).

## What we explored

Experiment 01 let the model think for free while the user waited. Here the model runs on a fixed clock (50 tokens/s), and
user text arrives at its real time, also while the model is thinking or speaking. Starting from Qwen3-1.7B, we
fine-tune one model to decide by itself when to open a reply, keep talking, yield, wait or check in. There is no external
end-of-turn detector and no decoding threshold.

1. **Format and runtime.** One ordinary token sequence: user input is inserted at its arrival time between decoding
   steps, and the model switches between thinking, speaking and sleeping with marker tokens. The runtime uses an unchanged
   vLLM engine with prefix caching.
2. **Data.** An open teacher generates content inside the simulated clock from the input that has arrived. Opening times
   follow a causal policy that sees only the content so far and the elapsed silence. Defects are repaired by resuming
   from the point of the defect.
3. **Training.** Token cross-entropy plus a survival loss on the model's own reply-opening token. There is no extra head.
4. **Scenarios.** Waits and "don't respond", check-ins after long silence, and interjections during the reply:
   backchannels, continue requests, confirmations, additions, new questions, corrections and explicit stops.
5. **What did not work.** RL on timing, explicit turn-state tokens, decision heads, SFT mixes and DAgger. Report
   section 6.

The final model fails 7 of its pre-registered gates: four failures are real, one may be real and two are measurement
artefacts. The report lists them all.

## Layout

| path | contents |
|---|---|
| `rtstream/` | format, simulated clock, event driver, decision rule, teacher generation, evaluation |
| `smodel/` | trainers: SFT and the native survival loss |
| `analysis/` | data builds, detectors, gate tables, explanations |
| `scripts/` | launchers, data assembly, model-folder and load-test tools |
| `frozen/` | pre-registrations as shipped, with the list of redactions |
| `tasks_lmeval/`, `requirements/`, `tests/` | IFEval and MATH tasks, pinned environments, CPU tests |
| `docs/` | report, method, data, reproduce, report tables |

Some modules belong to superseded lines and are kept only because the final code imports them.

## Reproduce

Two Python 3.12 environments, one GPU. Full commands and GPU-hours are in [docs/reproduce.md](docs/reproduce.md).

1. Install the two environments and set `env.sh`.
2. Download the dataset and rebuild the training mix: `scripts/data/b3_released_mix.py`.
3. Train from BT: λ calibration, λ = 0 control, then the candidate.
4. Decode the evaluation suites, judge the math answers and build the gate table.

The released mix lacks 49 rows that we removed in a privacy review after training, so a rerun follows the same recipe but
does not repeat the reported run exactly.

Demo: `$VLLM_PYTHON -m rtstream.demo_replay --model DIR --script rtstream/demo_scripts/spoken_math.json` (add `--dry-run`
without a GPU). A script replays a scripted user turn (text with arrival times) through the released weights on the
simulated clock and prints the timeline. A wall-clock interactive driver is not included yet: in our latency harness only
the in-process engine held the 20 ms step budget.

## Use of closed models

Thinking, replies and generated wordings in the training data come from open models (Qwen3-8B, Qwen3-32B, Qwen3-4B for
plain-chat rows, and our Qwen3-1.7B fine-tunes for rollouts). Closed models contributed in three ways:

- **Fixed text in the code.** Claude and Codex helped write the pipeline, and some strings in that code appear in the training
  rows: the instruction line, templates for part of the user's remarks, detail requests, corrections and interjections, and 184 short
  wait-acknowledgement phrases, which are assistant targets in 47 distinct rows (94 rows of the mix). Rule-based code
  written with Claude and Codex rewrote Markdown and LaTeX in the teacher's text into plain words and edited boxed answers;
  it adds operator words and punctuation, no sentences.
- **Reading and selecting data.** Claude-based agents screened wordings, accepted or rejected rows, validated filters and
  selected some evaluation items, and reviewed the WildChat rows for privacy. They also solved 59 disputed maths items to
  settle the reference answers; these decided only whether a row was kept, repaired or dropped. Their labels trained the
  1.7B scorer that filters data.
- **Evaluation labels.** Claude-based agents labelled content take-up, wait acknowledgements and check-ins blind.

Counts per kind of text, side and dataset are in [docs/data.md](docs/data.md) section 3.

## Citation

```bibtex
@misc{chen2026multitrack02,
  title        = {Multi-Track Model, experiment 02: real-time streaming},
  author       = {Chen, Cocytus},
  year         = {2026},
  howpublished = {\url{https://github.com/CocytusChen/multi-track-model}}
}
```
