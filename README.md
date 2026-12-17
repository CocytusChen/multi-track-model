# Multi-Track Model

Exploratory experiments on multi-track models: models that handle several streams at once, such as the
user's input as it arrives, the model's thinking and its reply. The experiments cover training data, SFT, RL and
model architecture. Each round is archived self-contained in its own folder: code, data-generation scripts, docs and
a technical report. The data we may redistribute is published as a Hugging Face dataset per round. Model weights are
released from experiment 02 on.

Repository: https://github.com/CocytusChen/multi-track-model

## Experiments

| # | folder | topic | report |
|---|---|---|---|
| 01 | [experiments/01-turn-based-streaming](experiments/01-turn-based-streaming/) | Qwen3-1.7B receiving its input in rounds: thinking on each round, replying "[wait]" until the input is complete; SFT on per-round generated traces, GRPO with pause ticks | [report](experiments/01-turn-based-streaming/docs/report.md) |
| 02 | [experiments/02-realtime-streaming](experiments/02-realtime-streaming/) | Qwen3-1.7B on a real-time clock: input arrives while the model thinks or speaks, and the model itself decides when to reply, wait, check in or yield; native survival loss on the reply token | [report](experiments/02-realtime-streaming/docs/report.md) |

## Licence

Code: Apache-2.0 (LICENSE, NOTICE). Data subsets keep their sources' licences; see each experiment's `docs/data.md`.
