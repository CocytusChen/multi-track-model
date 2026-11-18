# Multi-Track Model

Exploratory experiments on multi-track models: models that handle several streams at once, such as the
user's input as it arrives, the model's thinking and its reply. The experiments cover training data, SFT, RL and
model architecture. Each round is archived self-contained in its own folder: code, data-generation scripts, docs and
a technical report. The data we may redistribute is published as a Hugging Face dataset per round. Model weights are
not released.

Repository: https://github.com/CocytusChen/multi-track-model

## Experiments

| # | folder | topic | report |
|---|---|---|---|
| 01 | [experiments/01-turn-based-streaming](experiments/01-turn-based-streaming/) | Qwen3-1.7B receiving its input in rounds: thinking on each round, replying "[wait]" until the input is complete; SFT on per-round generated traces, GRPO with pause ticks | [report](experiments/01-turn-based-streaming/docs/report.md) |

## Licence

Code: Apache-2.0 (LICENSE, NOTICE). Data subsets keep their sources' licences; see each experiment's `docs/data.md`.
