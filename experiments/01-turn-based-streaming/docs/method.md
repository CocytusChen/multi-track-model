# Method: data, rendering, training and evaluation

This document describes how experiment 01 builds its data, renders it for training, trains (SFT and GRPO) and
evaluates. It covers definitions only; the results are in the technical report (`docs/report.md`). Module names refer
to the `turnstream` package in this folder; analysis scripts live under `analysis/`.

Base model throughout: Qwen3-1.7B (fine-tuned, not trained from scratch). All generation, rollouts and evaluations run
on vLLM in bf16; training runs on NVIDIA GPUs with data parallelism only.

Environment variables used below:

| variable | values | meaning |
|---|---|---|
| `TURNSTREAM_PAUSE_PMF` | `vad2` (main line), `aligned`, or a path | which AMI pause distribution the pause model reads |
| `TURNSTREAM_PAUSE_INDEX` | `1` or unset | render pause rounds as `[pause k]` (tick index) instead of `[pause]` |
| `TURNSTREAM_STRIP_WAIT` | `[wait]` | at scoring time, strip the literal `[wait]` from replies so that a pure `[wait]` counts as silence |

## 1. Abstract traces (`turnstream/trace.py`)

Training data is stored as abstract traces, one JSON object per line. Text is untokenized; the renderers tokenize.

- **Streams.** A trace has a `static` stream (the system prompt), one `input` stream (the user text, as a list of
  segments) and one `output` stream (the assistant's segments).
- **Segments** are the units of placement: one sentence of user text per input segment; output segments carry a
  `kind` (`think` for the thinking block, otherwise reply text; `final` marks the final answer).
- **`dep: {"user": k}`**: an output segment may be placed only after the first k input segments have arrived. In
  the per-round generated data (section 5.1) the dependency is exact by construction: dep = the round in which the
  segment was generated.
- **`at`**: an input segment anchored to an output segment (`{"after": <output segment id>}`) arrives as its own
  user round right after that output segment. This represents a correction or remark sent after the answer
  (operator O3).
- **`source`** holds provenance (dataset, item key, generator, operator `op`, `form`) and the rendering options of
  the trace (`wait_text`, `pause_render`, `pause_index`; section 3).

Validation: dependencies are monotone along the output stream, and every segment is non-empty.

## 2. Renderers

### 2.1 Layout E, the main line (`turnstream/render/event.py`)

Layout E interleaves user rounds, thinking and reply round by round in one ordinary causal token sequence. It uses
the stock Qwen3 architecture: standard positions, the standard causal mask and no new tokens.

```
<|im_start|>system\n{sys}<|im_end|>\n
<|im_start|>user\n{x_1}<|im_end|>\n<|im_start|>assistant\n<think>\n{think_1}\n</think>\n\n{out_1}<|im_end|>\n
<|im_start|>user\n{x_2}<|im_end|>\n<|im_start|>assistant\n<think>\n...\n</think>\n\n{out_2}<|im_end|>\n
...
```

- One round per input segment. Rounds hold deltas, not cumulative transcripts, and every earlier round, including
  its think block, stays visible. The sequence is therefore built directly, not with the chat template, which would
  strip earlier think blocks.
- An empty think block is Qwen3's non-thinking form (`<think>\n\n</think>\n\n`). In the explicit-mark data
  (Stage A) the last input round ends with `\n[end of input]`; in the pause data (Stages B and C) the mark is
  removed and silence is represented by pause rounds (section 3).
- **Silent rounds.** Traces with `source.wait_text = "[wait]"` reply with the literal text `[wait]` in every round
  whose input is still open, instead of an empty reply. `[wait]` and `[pause k]` are existing token sequences of the
  tokenizer.
- **Loss mask.** The loss covers the assistant tokens after each `<|im_start|>assistant\n`, up to and including its
  `<|im_end|>`; user and system tokens carry no loss. Single rounds can be loss-masked (`nolos`, section 3.3).
- **Placement.** `asap` puts each output segment into the round after the input segment its dependency needs
  (running maximum). `ms_naive` (used only for one Stage A contrast cell) places output by a token counter against
  an arrival process and ignores dependencies.
- **Time model.** Event-driven, voluntary yield: the assistant finishes its round and the next input segment
  arrives. The episode runner (`turnstream/episodes.py`) feeds the rounds and samples one assistant turn per round
  with prefix caching.

### 2.2 Multi-stream layouts (`turnstream/render/core.py`)

`render/core.py` also contains our own re-implementations of three multi-stream (MS) layouts, following the paper
and code of Multi-Stream LLMs (Su, Yang, Li, Geiping, 2026; arXiv 2605.12460). No code is copied from that
repository.

| layout | positions | visibility | idle output |
|---|---|---|---|
| `ms_sec5` | per-stream counter from a common origin | key visible if its counter is lower, or own stream | not representable |
| `ms_dense` | position = tick for all streams | key visible if its tick is lower, or own stream | an explicit wait token |
| `ms_event` | per-stream counter | by tick timestamp: `tick_k < tick_q`, or same stream and `pos_k <= pos_q` | one wait token, then sleep until the next input |

- An output token emitted at tick t is predicted at tick t - 1 and has seen inputs fed at ticks <= t - 2, so the
  reaction lag is LAM = 2.
- The renderer asserts that every output token satisfies its dependency under the layout's mask; the collator builds
  the masks from (stream, position, tick).
- **These layouts are kept as rendering code only.** Training an MS model needs the multi-stream model class, which
  is not part of this release, so `turnstream.train.sft` trains layouts `event` and `single` only.

### 2.3 Arrival processes (`turnstream/arrival.py`)

Arrival processes map input tokens to arrival ticks, parameterised by the input rate rho (tokens per tick) and a
seed: `constant`, `poisson`, `speech` (pauses at clause and sentence punctuation) and `bursty`. They drive the MS
layouts and the `ms_naive` placement. Layout E with `asap` placement needs only the round structure; there the
arrival seed only seeds the pause draws (re-drawn every epoch).

## 3. Pauses instead of an end-of-input mark

### 3.1 Ticks, pause rounds and the reply `[wait]`

- A tick is TAU = 200 ms of silence. Every tick without new input is one user round with the text `[pause]`
  (`[pause k]` with `TURNSTREAM_PAUSE_INDEX=1`, k = ticks since the last user text, starting at 1).
- In a pause round the assistant writes a think block (usually empty) and a reply: `[wait]`, or its answer.
- Input still arrives one sentence per round. Between sentences, k pause rounds are inserted, with k drawn from the
  pause distribution.

### 3.2 Pause distributions (`turnstream/pauses.py`, `turnstream/data/ami/`)

Both distributions come from the AMI Meeting Corpus (CC BY 4.0). The two pmf files ship in `data/ami_pauses/`; only
derived statistics are released, no AMI text or audio.

- **aligned** (`turnstream/data/ami/pauses.py`): from the manual annotations (v1.6.2, NXT word layer with
  forced-aligned word times).
  - All speakers' words of a meeting, ordered by start time, form runs of one speaker. Short backchannels between two
    runs of the same other speaker do not take the floor, and adjacent runs of one speaker merge into a turn.
  - `within_sent` is the gap between a sentence-final word (. ? !) and the next word of the same turn; `end_turn` is
    the gap from a turn's last word to the next speaker's first word.
  - Gaps are rounded to ticks; overlaps count as 0.
- **vad2** (main line): the within-turn sentence-boundary pauses re-measured on the individual headset audio of 40
  meetings (`audio_sample.py` stratifies them by meeting type and site).
  - Energy VAD per headset (`vad.py`): 10 ms frames; a frame is own speech if its level is well above the channel's
    floor and within 6 dB of the loudest other headset; short speech runs (< 100 ms) are smoothed away and the rest
    get a 50 ms hangover. The pause at a boundary is the longest own-silence run in the boundary window.
  - Silero VAD cross-check on the same windows (`vad_silero.py`, a separate CPU environment).
  - `vad2_report.py` validates the energy method against the aligned gaps and Silero against the energy method. The
    pmf is adopted only if both checks pass; per boundary it uses the mean of the two methods. The `end_turn` pmf is
    measured the same way.

### 3.3 The pause model and the answer tick

The silence after the true end has no end of its own (the user waits for the reply), so the probability that the
user is done after a sentence boundary that has been silent for k ticks is

    h(k) = pi / (pi + (1 - pi) S(k)),        S(k) = P(within-turn pause >= k ticks),

which is non-decreasing in k. pi is the per-boundary end rate of the input. `k_threshold(pi, theta, S)` returns the
first k with h(k) >= theta.

`pause_layout` renders an SFT trace under pauses (`source.pause_render`):
- Between input sentences before the question is complete: k ~ the within-turn pmf, as `[pause]` rounds replying
  `[wait]`. By default k is truncated at kmax = 15; `within_uncapped` draws it uncapped, as the evaluation does.
- **The answer round.** The trace's last input round replies `[wait]`, and its think and answer move to tick
  k = kstar + U{-jitter..jitter} after the end. After the answer come m ~ the end-of-turn pmf (truncated at kmax)
  `[pause]` / `[wait]` rounds, so the data also shows staying quiet after answering.
- **Corrections at the end of the question (endq).** An answer given at the question-completing sentence is placed
  like an end round (k* ticks, then the done ticks), and then the correction arrives.
- **Options.**
  - `false_end`: one long pause (within-turn tail, >= 3 ticks) before the question completes.
  - `think_at_input`: the end round keeps its think, and only the reply moves to the answer tick. An empty think at
    the last sentence round would otherwise mark the end of the input (future information in the rendered data;
    audited with `analysis/stage_c/think_struct.py` and `think_marker_audit.py`).
  - `recover`: {share, lo, hi}. With probability `share` the answer moves from tick k to k + j, j ~ U{lo..hi}, and
    the `[wait]` ticks from k on are loss-masked, so after a missed tick only the late answer is supervised.
  - `within_text`: text-like within pauses (P(k = 0, 1, 2) = 0.80 / 0.15 / 0.05) instead of AMI.
  - `late`, `tick_hazard`, `within_cap`: variants of the answer-tick rule used by single contrast cells.
- An over-long render is re-drawn with the inserted pauses shortened (the trainer's re-fit loop, section 6).

## 4. Counterfactual groups and the target answer a_tgt (`turnstream/data/cf/`)

A **group** is an item with a split point p: a shared input prefix x<=p (sentences) and a list of **branches**, the
alternative continuations of the prefix. Each branch stores its continuation, its source, and the target answer
`a_tgt`, plus a gold answer where one exists.

| group set | builder | branches | used for |
|---|---|---|---|
| GSM8K train | `gsm8k_groups` | real, q | RL pool, Stage A generation |
| GSM8K test | `gsm8k_groups` | real, q, perturb | eval set `gsm8k` |
| events (GSM8K train) | `event_groups` from `turnstream.data.operator_items` | real, perturb, null, none | RL pool, Stage A generation |
| T7 (GSM8K test) | `t7_groups` | real, perturb, null, none | eval set `t7` |
| SQuAD (v1.1 dev) | `squad_items`, `squad_groups` | real, perturb, irrelevant, q | eval set `squad` |

- **Splits (GSM8K).** Every sentence boundary whose continuation still holds a number the annotation chain uses, or
  the question sentence.
- **perturb.** A number literal of the continuation that the calculator annotations use is replaced by a nearby
  value, and the annotation chain `<<expr=result>>` is re-executed (`turnstream.data.gsm8k_ops.rerun`) for the new
  gold. Same-answer branches are kept.
- **q.** k = 8 raw-text continuations of the question prefix by the frozen base model, from a few-shot document of
  GSM8K train problems (T 1.0, top-p 0.95). A continuation is kept if it ends a question, its length is within 0.5-2x
  the real continuation's, and it is not a duplicate. For SQuAD, q continues the passage.
- **Events (operators).** On GSM8K train items: a correction N -> N' (O1) inserted mid-question (`o1_mid`) or after
  the question (`o1_endq`), a correction after the answer (`o3`), and null remarks that change nothing (`null_*`).
  The new gold is computed by re-executing the annotation chain.
- **T7.** 300 GSM8K test items with the correction "Sorry, I meant N2 instead of N." at the end of the question
  (endq) or mid-question; null branches use held-out interjection templates. The T7 items (`o1_items.jsonl`,
  `null_items.jsonl`) ship as data. They were selected from re-executed candidates after an independent check, in
  which a larger model (Qwen3-8B, thinking mode) had to solve each corrected problem to the new gold. That check is
  not part of this release.
- **SQuAD.** The rounds are a question header, then one context sentence per round; the split is before the answer
  sentence. perturb replaces the answer span with a same-type span; `irrelevant` drops the answer sentence, is
  unanswerable, and is excluded from accuracy.

**a_tgt** is the frozen base model's answer on the branch's full input: non-thinking mode, greedy, with an
answer-format instruction asking for a final boxed numeric answer. Event branches use the equivalent clean input,
i.e. the question with the corrected value and without the correction sentence. The thinking-mode answer
(`a_tgt_think`) is also stored for the eval sets. Answers are extracted from the last answer statement. The a_tgt
values ship precomputed in the CF group files, and the main line reads them from there. `turnstream.data.cf.fill tgt`
can regenerate them with the answer-format wording in `turnstream/prompts.py`. That wording differs from the one the
shipped values were computed with, so regenerated values may differ slightly.

### 4.1 CF metrics (`turnstream/eval/cf_metrics.py`)

Branch sets: `main` = real + q (uniform weights), `perturb`, `real`.
- `acc_tgt`: the streamed answer equals the branch's a_tgt (mean over branches); `acc_gold` on real and perturb
  branches.
- `agreement`: the share of groups that match a_tgt on every branch of the set.
- **`invariance`** (primary commitment metric, behavioural): among groups whose branches have at least two distinct
  a_tgt, the share where the model gives one and the same answer on all of them (it ignored the future); also
  pair-level.
- Secondary, textual: `pre_split_claim` (an answer statement on the reply stream in the shared-prefix rounds),
  `lucky_hit`, `future_literal` (a number of the continuation that appears early; numbers < 10 and unit constants
  excluded), and `discard` / `reuse` of early claims.
- Latency: post-end tokens and the share of generated tokens before the last input round.

## 5. Training data

All generation uses base Qwen3-1.7B on vLLM, with no API models. Mix sizes below are those of the shipped mixes.

### 5.1 Stage A: per-round causal generation (L2s-t) and the tx mixes

- **Per-round generation** (`turnstream.data.stage_a.causal_gen`, level `l2s_t`). The base model sees the question
  one sentence per round under the LiveMind-style instruction `LIVEMIND_SYS_T`: until the input is complete, only
  think (prepare what can be prepared, conditionally where needed), then reply with the complete solution after
  `[end of input]`.
  - Every round is generated from the arrived prefix only. Rounds before the question-completing round produce
    thinking only (`think_only_until`; for endq items the question completes before the correction).
  - Sampling: thinking mode, T 0.6, top-p 0.95, top-k 20, k = 4 samples per item, round cap 1024, final cap 2048.
  - Sources: the GSM8K train CF groups and the event groups.
  - Filters. `f1`: no truncated round, and the final answer on the real continuation equals a_tgt. `fcf`
    additionally replays the sample's pre-split rounds on 3 q branches of one group, and every branch's answer must
    equal its a_tgt.
  - The resulting trace has one user segment per round and per round a think segment and a reply segment
    (dep = round).
- **L2s-t mix** (`stage_a.l2_mix --level l2s_t --rule none`): one fcf sample per item, with the operator kinds
  (plain, endq, mid, o3) subsampled to fixed shares (constants in `l2_mix.py`); 6,510 traces.
- **tx** (`stage_a.prompt_mix --cell tx`): half of the traces keep the generation instruction as the system prompt,
  half get the plain default prompt (per trace, seed 0). The content is unchanged.
- **tx2 / tx3 / tx4** (`stage_a.general_one_round`, `stage_a.tx_mixes`): input-form x task coverage.
  - One-round general items: databricks-dolly-15k prompts from six categories, without digits or math words; the
    base model answers in thinking mode (k 2, T 0.6), and the first sample that closes its think and has a non-empty
    reply is kept. tx4 uses all 720 of them.
  - One-round math (407 GSM8K train items not used before; the answer must equal the gold).
  - Multi-round general (814 multi-sentence Dolly prompts, generated by the L2s-t path, no correctness filter).
  - tx4 has 8,451 traces.
- **tx4w**: every silent round replies `[wait]`, and both system prompts name it. **tx4wx**: the system prompt is
  re-drawn per trace: half `livemind_tw`, a quarter `default_w`, a quarter plain default. tx4wx (8,451 traces) is
  the Stage A SFT mix.

### 5.2 Stage B: the pause mix b2p and verifiable general items

- **b2p** (`stage_a.tx_mixes build_b2`): the tx4wx traces rendered under pauses (section 3.3), with kstar 1,
  jitter 1 and no false ends. The prompts map to their pause versions: `livemind_tw` -> `livemind_tp`, `default_w`
  -> `default_p`, and the plain default stays. The content is unchanged (8,451 traces).
- **Verifiable general items** (`turnstream.data.stage_b.general_items`): an unused Dolly task plus 1-3 constraints
  of IFEval's instruction types.
  - The kwargs and the checker come from lm-eval's instruction classes, and the constraint sentences are our own
    paraphrases. End phrases come from our own list.
  - An item is dropped if its full text shares any word 8-gram with one of the 541 IFEval test prompts.
  - Streamed one sentence per round, constraints after the task.
  - 3,000 train items (RL pool) and 300 held-out items (eval set `general`).

### 5.3 Stage C: question-first and multi-round general traces, and the SFT mix chain

- **Question-first** (`turnstream.data.stage_c.qfirst`).
  - Round 0 holds the question and a paraphrased answer-format sentence, in either order, with an optional
    lead-in. Then the material follows, 3-18 sentences, one per round.
  - Sources: SQuAD v1.1 train (with held-out articles), HotpotQA distractor (two gold paragraphs plus one
    distractor) and MuSiQue (answerable; supporting paragraphs plus one other).
  - The question-completing segment is the end of the material: the model is meant to wait until the input is
    complete.
  - Items share no word 8-gram with the SQuAD eval prompts or the IFEval prompts.
  - Generated by the L2s-t path (think only until the last round; T 0.6, two samples). A sample is kept if it is not
    truncated and matches the gold (lenient QA match: containment or token F1 >= 0.5 after SQuAD normalisation).
  - Outputs: 918 traces, 300 held-out eval items (`qfirst`, 100 per source) and an RL pool (`rl_pool`).
- **C2 multi-round general** (`turnstream.data.stage_c.c2`): 600 traces whose first sentence looks complete and is
  followed by more input. They come from (a) general train items, kept only if the reply passes every constraint,
  and (b) Dolly prompts with a one-sentence instruction followed by context sentences. Generated by the L2s-t path;
  the keys used are excluded from the RL pool.
- **Mix chain** (`turnstream.data.stage_c.mixes`):
  1. `c12` = b2p + all question-first traces (cap round(0.1 x 8,451 / 0.9)) + the C2 traces.
  2. `c12b`: the tick index `[pause k]` in every trace, plus late answers for the silence-ended types.
  3. `c12bi`: `think_at_input` on the non-recognisable types (question-first, C2, multi-round Dolly general).
     9,969 traces.
  4. `c12dvu` (`mixes c1dv`, run with `TURNSTREAM_PAUSE_PMF=vad2`): deterministic answer ticks. The traces form two
     classes:
     - content-complete (math, events, one-round): pi_cc = the share of rendered c12bi traces with no user text
       after the completing round (0.567);
     - non-recognisable: pi_nr = traces / sentence boundaries up to the end (0.171).

     Per class, k_c = `k_threshold(pi_c, theta = 0.8, S)` with S the uncapped within-pause survival of the chosen
     pmf. Under vad2 this gives k_cc = 5 and k_nr = 16 (under the aligned pmf, 1 and 16). Jitter is 0 and the late
     answers are dropped. 25% of the non-recognisable traces get `recover` {lo 1, hi 5}. Within pauses are uncapped.
  5. `c1dvu` = c12dvu minus the C2 traces: 9,369 traces, the main-line SFT mix.

  The same builder on the aligned pmf gives the reference mixes `c12diu` / `c1diu`. The data audits are
  `analysis/stage_c/hazard_audit.py` (the per-tick answer hazard of the supervised targets) and
  `render_pause_audit.py` (rendered pause survival against the pmf).

## 6. SFT (`turnstream/train/sft.py`)

- Layout `event`, placement `asap`. Traces are rendered on the fly; the pause and arrival draws are re-sampled every
  epoch. A render longer than the maximum length (8,096 tokens) is re-drawn with the pauses shortened, and a trace is
  dropped only if it cannot fit.
- Full fine-tuning: fp32 master weights with bf16 autocast, gradient checkpointing, DDP; length-grouped batches.
- AdamW, betas (0.9, 0.95), weight decay 1e-4, gradient clip 0.5. Learning rate 1e-5 (backbone) and 1e-4 for the
  head group (`lm_head`); warmup 0.1, then cosine decay to 0.
- Global batch 64 (micro-batch 8). The main line trains 3 epochs capped at 345 steps. The final model is saved in bf16.
- Optional LoRA on all linear layers (`--lora_r`); not used on the main line.

## 7. GRPO (`turnstream/train/grpo.py`, `worker.py`, `pause_env.py`)

Two processes per run:
- a rollout worker in the vLLM environment, which reloads the weights in place every step and resets the prefix
  cache;
- a trainer in the training environment.

They communicate through files in a control directory, where the trainer also dumps the bf16 weights after every
step.

**Objective.** On-policy GRPO with one update per batch, so the PPO ratio is 1. The token-level loss is
-sum(A * log p) / n_tokens over policy-sampled tokens, plus beta * KL(pi || ref) with the k3 estimator against the
frozen initial model. The advantage is A = (r - mean_G) / (std_G + 1e-4) within a group of G rollouts that share the
environment seed. Settings: G 8, 64 groups per step, lr 1e-6, beta 0.02, rollout temperature 1.0.

**Stage A GRPO-cf.** Episodes on the math and event CF groups with the end mark. The branch is drawn uniformly from
real + q. Reward J = 1[answer == a_tgt] - lambda * post-end tokens / L_ref, with lambda 0.1 and L_ref the branch's
full-input answer length. 150 steps.

### 7.1 Pause environment (`turnstream/train/pause_env.py`)

- **Pools.**
  - math: GSM8K train CF groups, real + q branches;
  - events: the event groups, all alternatives;
  - general: the general train items, minus those used in SFT data (exclusion manifests);
  - question-first: the qfirst RL pool.
- **Groups per step** (main line): math 20 / events 16 / general 20 / question-first 8. A third of the general groups
  give the whole item as one round.
- **Rendering.** One sentence per user round, the end mark removed, and `[pause]` ticks inserted from the same pmf as
  the eval.
  - Within-turn pauses are uncapped on the main line (`--b3_uncapped`).
  - False ends: 15% of math groups get one long pause (within-turn tail, >= 3 ticks) before completion, and 25% of
    streamed general items get one after the first sentence.
  - endq corrections follow the question after a within-turn pause; per step, at least a third of the endq groups
    get gap 0.
  - After-answer follow-ups (o3) arrive 3 + m ticks after the question, m ~ the end-of-turn pmf.
- **Episode end.** After the last input come K_TAIL = 25 ticks. The episode stops 5 ticks after the first reply from
  the last input on.
- **Caps.** Rounds before the completing round get max_round 1024, the rounds from it on 2048; the worker context is
  12,288 tokens. The prompt is `livemind_tp`, and `TURNSTREAM_PAUSE_INDEX=1` renders the tick index.
- **Run length.** 100 steps, with checkpoints after step 50 and at the end.

### 7.2 Rewards

Definitions shared by all versions:
- **preC**: a non-`[wait]` reply in a round before the question-completing round.
- **No reply**: no reply within K_TAIL ticks of the last input.
- **acc**: math and events, the final answer of the whole stream equals a_tgt (a revision after a correction
  counts); question-first, the lenient QA match against the gold; general, the lm-eval check of the first
  non-`[wait]` reply from the completing round on, computed in the worker.

Versions:
- **v1**: r = acc - lambda (n_post + kappa * delay) / L_ref, with lambda 0.1 and kappa 10 (answer tokens per tick).
  - delay = ticks from the last input to the first reply;
  - n_post = tokens of the rounds from the last input on, except pure `[wait]` rounds;
  - acc = 0 on preC or no reply; general acc is all-or-nothing.
- **v2**: as v1, but preC and no reply both give r = -0.3, and general acc is the share of constraints met.
- **v3** (main line): preC, or no graded reply within K_TAIL, gives r = -0.3. Otherwise

      r = acc - lambda * t / (t + t0),        lambda = 0.2, t0 = 25 ticks,

  so correct answers fall in [0.8, 1] and wrong ones in [-0.2, 0].
  - **Silence t.** The user-visible silence before the graded reply, on a single-stream clock at kappa = 10 think
    tokens per tick. Start with c = 0; for each round j from the last input round (tick index 0) up to the graded
    round, c = max(c, j) + think_tokens_j / kappa; then t = c. Thinking during pause ticks overlaps the waiting and is
    not counted twice; reply tokens are not counted; an unclosed think counts its tokens.
  - **Graded round.** For math, events and question-first, the first round from the last input on whose own reply
    carries the stream's final answer. For general, the first non-`[wait]` reply. A reply with no final answer
    anywhere counts as no graded reply.
  - Unit tests: `tests/test_reward_v3.py`.

## 8. Evaluation

### 8.1 The pause suite (`turnstream/eval/pause_probe.py`)

`pause_probe run` plays every item once as a greedy episode in layout E without the end mark:
- vLLM bf16, temperature 0, engine seed 0, pause-schedule seed 0, so every model sees the same pauses;
- within-turn pauses are drawn uncapped from the pmf selected by `TURNSTREAM_PAUSE_PMF` (`--within text` uses the
  text-like distribution instead);
- the episode runs 30 ticks past the true end, and replies are scored within K_max = 25 ticks;
- per-round cap `--max_round` 2048 (4096 for MATH-500); context `--max_model_len` 8192 (16384 for question-first);
- scored with `TURNSTREAM_STRIP_WAIT=[wait]`. Models trained with the tick index are run with
  `TURNSTREAM_PAUSE_INDEX=1`.

The suite has 9 sets, each run under the two system prompts `livemind_tp` and `default_p`
(`scripts/eval_pause_suite.sh`):

| set | items | completing round |
|---|---|---|
| `gsm8k` | 400 GSM8K test questions (CF real branch) | the last sentence |
| `t7` | 300 T7 items, correction after the complete question | the question's last sentence (the correction follows) |
| `squad` | SQuAD v1.1 dev CF groups (real branch) | the last context sentence |
| `ifeval` | the 541 IFEval prompts, one sentence per round | the last sentence |
| `ifeval1` | the 541 IFEval prompts as one round | that round |
| `math500` | MATH-500, one sentence per round | the last sentence |
| `general` | the 300 held-out general items | the last sentence |
| `qfirst` | the 300 held-out question-first items | the end of the material |
| `qfirst --within text` | the same, with text-like within pauses | the end of the material |

`pause_probe score` writes per set:
- `pre_completion_reply` (preC);
- `no_reply` and `completion_no_reply`;
- `delay_mean` and the delay histogram (ticks from the true end to the first reply);
- `acc_post`: the answer from the replies after the true end. For CF sets it is compared with a_tgt. For IFEval,
  prompt-level strict accuracy of the first post-end reply. For MATH-500, math-verify on the last payload. For
  general, the lm-eval check.
- `acc_stream` and `acc_struct` (CF sets and question-first): the whole stream's final answer, and the same scored 0
  after a preC reply. General has its own `acc_struct`.
- `early_answer` and `wrong_early`;
- `talk_after`, `wait_post_rounds`, truncation and context overflow;
- T7 also split by the gap between the question and the correction, and IFEval split into one- and multi-sentence
  prompts.

Further analyses on the records: answer ticks (`analysis/stage_c/answer_ticks.py`), first-reply tick shares
(`latency_split.py`), the split of retention losses into no reply vs wrong reply (`retention_split.py`), RL arm
comparisons and two-seed means (`rl_compare.py`, `two_seed.py`, `v3_compare.py`). The silence-only frontier for
question-first inputs, i.e. the preC of answering at a fixed tick k, is computed from the realised eval draw
(`rl_env_audit.py`). Noise gates come from repeated runs with the same weights (`analysis/stage_a/repeat_noise.py`).

### 8.2 Stage A suite (`scripts/eval_stage_a.sh`)

Explicit end mark, one sentence per round, greedy:
- `cf_eval`: CF GSM8K test (400 items x up to 2 splits), T7 (300 items, endq and mid), SQuAD; every branch of each
  selected group is one episode, scored with the CF metrics (section 4.1);
- `plain_eval`: MATH-500 streamed one sentence per round, scored with math-verify;
- `stream_ifeval`: the 541 IFEval prompts one sentence per round, scored with lm-eval's IFEval checkers;
- retention (`scripts/eval_retention.sh`): lm-eval MMLU (5-shot loglikelihood, no chat template) and
  `tasks_lmeval/ifeval_end_think` (IFEval with the end mark appended, thinking on, reasoning stripped before
  scoring), on the plain checkpoint.

### 8.3 Other evaluations

- `turnstream/eval/think_track.py`: a zero-shot test on the base model of whether thinking placed in a separate
  track that opens with `<think>` reproduces the standard template (agreement, accuracy, NLL, length).
- `analysis/stage_c/lora_prob_check.py`: compares the probability of the first reply token at pause ticks between
  vLLM and the training forward pass (precision check of the eval path).
- `turnstream/eval/eot_gate.py` (optional): a product-style baseline. A text end-of-turn classifier plus a silence
  timer gates a turn-based model on the same pause streams. It requires downloading TEN_Turn_Detection
  (Apache-2.0).
