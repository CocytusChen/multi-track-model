"""Write the dataset card (README.md) of the Hugging Face dataset folder produced by export_hf.py. The YAML configs,
splits and row counts are read from the Parquet files, so the card always matches the folder.
Usage: python hf_card.py HF_DIR
"""

from __future__ import annotations

import collections
import glob
import os
import sys

import pyarrow.parquet as pq

HUB_ID = "CocytusChen/multi-track-model-01-turn-based-streaming"
REPO = "https://github.com/CocytusChen/multi-track-model"
LIC = {"gsm8k": "MIT", "dolly": "CC BY-SA 3.0", "squad_hotpotqa": "CC BY-SA 4.0", "musique": "CC BY 4.0",
       "ami_pauses": "CC BY 4.0"}
DESC = {
    "gsm8k_traces": "streaming traces built on GSM8K problems (plain, and with a correction or a null interjection)",
    "gsm8k_cf_groups": "counterfactual (CF) groups on GSM8K: a question prefix, alternative continuations, target answers",
    "gsm8k_items": "T7 correction / null items (GSM8K test) and event items (GSM8K train problems with an inserted "
                   "correction or null interjection, the source of the event traces and events_train CF groups)",
    "dolly_traces": "streaming traces on Dolly instructions (one-round and multi-round general text)",
    "dolly_general_items": "verifiable general-instruction items: a Dolly task plus 1-3 instruction constraints",
    "squad_hotpotqa_traces": "question-first streaming traces on SQuAD v1.1 train and HotpotQA",
    "squad_hotpotqa_qfirst_items": "question-first evaluation / RL items (SQuAD, HotpotQA)",
    "squad_hotpotqa_squad_eval": "SQuAD v1.1 dev evaluation items and their CF groups",
    "musique_traces": "question-first streaming traces on MuSiQue",
    "musique_qfirst_items": "question-first evaluation / RL items (MuSiQue)",
    "ami_pauses": "within-turn and end-of-turn pause distributions (200 ms ticks) measured on the AMI Meeting Corpus"}
# which splits are for training (SFT / RL) and which are evaluation-only
USE = {"train": "training", "gsm8k_train": "training (SFT data source, RL)", "events_train": "training (RL, SFT data source)",
       "gsm8k_test": "evaluation", "t7": "evaluation", "t7_o1": "evaluation", "t7_null": "evaluation",
       "event_items": "training (source of the event traces)", "eval": "evaluation", "rl": "training (RL pool)",
       "items": "evaluation", "cf_groups": "evaluation"}


def main():
    hf = sys.argv[1]
    cfgs = sorted(d for d in os.listdir(hf) if os.path.isdir(os.path.join(hf, d)) and not d.startswith("."))
    rows = {}
    y = ["---", "license:", "- mit", "- cc-by-sa-3.0", "- cc-by-sa-4.0", "- cc-by-4.0", "- apache-2.0", "language:", "- en",
         "task_categories:", "- text-generation", "size_categories:", "- 10K<n<100K",
         "pretty_name: Multi-Track Model, experiment 01 (turn-based streaming)", "configs:"]
    for c in cfgs:
        sp = collections.OrderedDict()
        for f in sorted(glob.glob(os.path.join(hf, c, "*.parquet"))):
            s = os.path.basename(f).split("-")[0]
            sp[s] = sp.get(s, 0) + pq.read_metadata(f).num_rows
        rows[c] = sp
        y += [f"- config_name: {c}", "  data_files:"]
        for s in sp:
            y += [f"  - split: {s}", f"    path: {c}/{s}-*.parquet"]
    y.append("---")
    sub = lambda c: next(k for k in LIC if c.startswith(k))  # noqa: E731
    tab = ["| config | licence | contents | splits (rows): use |", "|---|---|---|---|"]
    for c in cfgs:
        tab.append(f"| `{c}` | {LIC[sub(c)]} | {DESC[c]} | "
                   + "; ".join(f"`{s}` ({n:,}): {'pause model (used by the renderer)' if c == 'ami_pauses' else USE.get(s, '?')}"
                               for s, n in rows[c].items()) + " |")
    body = BODY.format(table="\n".join(tab), hub=HUB_ID, repo=REPO)
    open(os.path.join(hf, "README.md"), "w").write("\n".join(y) + "\n" + body)
    print(f"{len(cfgs)} configs, {sum(sum(v.values()) for v in rows.values()):,} rows")


BODY = """
# Multi-Track Model: data of experiment 01 (turn-based streaming)

Dataset id: `{hub}`. This dataset belongs to the code repository **multi-track-model** ({repo} [link
placeholder]). The repository collects exploratory experiments on multi-track models: data construction, SFT, RL and
model architecture. These files are the data of its first experiment, `experiments/01-turn-based-streaming`.

That experiment fine-tunes a decoder (currently Qwen3-1.7B) to read a user message that arrives in rounds. The model
thinks per round, replies `[wait]` until it should answer, and then answers. The experiment's README and technical
report describe the setup and results.

## Configs

{table}

Use the training splits for SFT / RL and keep the evaluation splits for evaluation only: they are the held-out
items of the experiment's tables (the SQuAD and question-first evaluation articles are disjoint from the training
articles; the T7 items come from GSM8K test).

Each config has one licence, the licence of the source data it is built on (see "Sources and attribution"). Text
that we wrote ourselves from templates is Apache-2.0, like the code: correction and null-event sentences,
instruction-constraint paraphrases, and answer-format lines. Every released item wraps third-party text, so each
item carries its source's licence, and there is no separate template-only config.

## Format

All configs share four flat columns: `id`, `source` (the source dataset), `license`, `kind`.

- **Traces** (`*_traces`) add `task`, `rounds`, `answer_json` and `trace_json`.
  - `rounds` is a list of structs `{{user, think, reply, event}}`, one per user segment. It holds the segment text,
    the model's thinking and reply written for that round, and whether the segment is an anchored event (for
    example a correction after an answer).
  - `trace_json` is the complete trace as one JSON string: streams of segments with their dependency labels, the
    source and generator metadata, and the answer.
  - Traces are render-agnostic. The per-mix render settings (`source.pause_render`, `source.pause_index`) are
    stored in the code repository's mix manifests (`experiments/01-turn-based-streaming/data/mixes/`).
- **Items and CF groups** (`*_items`, `*_cf_groups`, `*_squad_eval`) add three columns:
  - `key`: the item's original id;
  - `text`: a readable field (the prompt, question or prefix);
  - `item_json`: the exact item as one JSON string.

  Row ids are `<split>/<line>`.
- **Pause distributions** (`ami_pauses`) add `tau` (the tick length in seconds), `within_sent` and `end_turn` (the
  probability per tick, 0..50) and `meta_json`. There are two rows:
  - `aligned`: from the AMI forced-aligned word times. It is kept for reference: its within-sentence pauses are an
    alignment artefact (77% are exactly zero).
  - `vad2`: from headset voice-activity detection on 40 meetings, the mean of a smoothed energy detector and Silero
    VAD. This is the distribution used by the current runs. Its validation against aligned word gaps passed at the
    margin (median |diff| 100 ms); short-pause values carry that uncertainty.

## Pauses are rendered at training time

The traces do not contain pause ticks. At training time the renderer in the code repository inserts `[pause]` rounds
between user segments, drawn from the `vad2` distribution, and places the answer at a fixed tick after the question
completes. The mix manifests record the settings (answer tick, pause options, tick index) per trace.

`experiments/01-turn-based-streaming/scripts/data/assemble_mixes.py` rebuilds the exact training mixes (JSONL) from
this dataset plus those manifests. `--hf` defaults to this dataset id and also accepts a local folder. The rebuild
was checked byte for byte against the files used for training.

## Provenance of every text field

| field | written by |
|---|---|
| trace `rounds.user`; item questions, passages, instructions; CF `prefix` / `segments` | the source dataset (split into sentences / rounds) |
| correction and null-event sentences (event traces, CF `real` / `perturb` / `null` branches, T7 and event items) | our templates; the corrected numbers and answers are computed by re-executing GSM8K's calculator annotations |
| instruction constraints of the general items | our paraphrase templates; constraint types and checker arguments from the IFEval instruction classes in lm-evaluation-harness |
| question-first prompt lines (`fmt`, `lead`) | our templates |
| trace `rounds.think` / `rounds.reply` | Qwen3-1.7B, generated round by round (causal: each round sees only the input so far) |
| CF `q` branches (continuations of the question or passage) and `a_tgt` (target answers) | Qwen3-1.7B |
| `answer_json`, `gold`, SQuAD substitution spans | the source dataset's answers, or computed (corrections, same-context span substitution) |
| `ami_pauses` | statistics measured by our scripts on AMI annotations / audio |

- The T7 correction items were also checked with Qwen3-8B (Apache-2.0) and kept only where the check passed. No
  text from that model is included.
- No text in this dataset comes from any other model. We checked this field by field against the generator scripts
  and their logs.

## Intended use and limitations

- This is research data for experiments on streaming input and turn timing (when to wait, when to answer). It is
  not a general instruction-tuning set.
- The thinking and replies are model-generated and not human-verified.
  - Math traces were filtered by the gold final answer.
  - Question-first traces were filtered by a lenient answer match (containment or token F1 ≥ 0.5).
  - General-text replies were not filtered for correctness.
- The traces may contain errors and carry the base model's habits: verbosity, restating the question, hedging.
- The pause distributions come from English meeting speech (AMI) and may not match other settings.

## Generator

The thinking and reply texts are **outputs of Qwen/Qwen3-1.7B** (https://huggingface.co/Qwen/Qwen3-1.7B; the base
model's licence is Apache-2.0). Target answers in the CF groups are also Qwen3-1.7B outputs. See "Provenance of
every text field" above.

## Sources and attribution

Changes common to all sources:
- texts are split into rounds (sentences);
- some items get an appended correction or null event, or 1-3 instruction constraints;
- model thinking and replies are added;
- items are filtered and sampled as described in the code repository.

- **GSM8K** (MIT), Cobbe et al., 2021. https://github.com/openai/grade-school-math ,
  https://huggingface.co/datasets/openai/gsm8k . The math problems and their numeric answers; a correction changes
  one number in the problem.
- **databricks-dolly-15k** (CC BY-SA 3.0), Databricks, 2023.
  https://huggingface.co/datasets/databricks/databricks-dolly-15k . Instructions (and context where used). The
  general items add our own constraint sentences. Under the ShareAlike terms, adaptations remain CC BY-SA 3.0.
- **SQuAD v1.1** (CC BY-SA 4.0), Rajpurkar et al., 2016. https://rajpurkar.github.io/SQuAD-explorer/ .
  - Train passages are used for the question-first traces, with 40 train articles held out for evaluation.
  - The dev set provides the evaluation items.
- **HotpotQA** (CC BY-SA 4.0), Yang et al., 2018. https://hotpotqa.github.io/ . Gold paragraphs plus one
  distractor, with the question.
- **MuSiQue** (CC BY 4.0), Trivedi et al., 2022. https://github.com/StonyBrookNLP/musique . Answerable items:
  supporting paragraphs plus one other, with the question.
- **AMI Meeting Corpus** (CC BY 4.0). "AMI Meeting Corpus, AMI Consortium (https://groups.inf.ed.ac.uk/ami/corpus/),
  licensed under CC BY 4.0." Only derived pause statistics are included: no AMI text, audio, or per-boundary
  measurements.

## Not included

- Model weights.
- Evaluation outputs (the model's replies on the evaluation sets).
- IFEval and MATH-500, which the evaluation loads from their own sources.
- AMI audio or transcripts.
- Any data from third-party datasets without a clear licence.
- The rendered (paused) training files themselves: they are rebuilt locally with `assemble_mixes.py`.

## Citation

```
@misc{{chen2026multitrack,
  title  = {{Multi-Track Model: exploratory experiments}},
  author = {{Chen, Cocytus}},
  year   = {{2026}},
  url    = {{{repo}}}
}}
```
Please also cite the source datasets above.
"""

if __name__ == "__main__":
    main()
