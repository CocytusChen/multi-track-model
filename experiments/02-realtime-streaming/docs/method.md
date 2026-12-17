# Method: format, data, timing labels, training and evaluation

This document defines how experiment 02 builds the build-3 training data, trains the released model and evaluates it.
It gives definitions only; the results are in the technical report (`docs/report.md`). Code paths are relative to
this folder. The sections follow the seven stages of the pipeline.

**Models.**
- **Base:** Qwen3-1.7B, fully fine-tuned.
- **BT:** the SFT initialisation, trained on teacher timing data in which every reply opening sits at a sentence
  boundary of the thinking.
- **N1d160:** the previous native model, used as the reference for the relative gates (released as the reference model).
- **B3 final:** the reported model, one epoch of section 6 from BT (BT is released as the initialisation model). Its step-276 save is evaluated but not released.

**Open and closed models.** Thinking, replies and generated wordings come from open models: the Qwen3-8B teacher,
Qwen3-32B (on-the-fly FP8 weights) for some cells, Qwen3-4B for the plain-chat rows, and our Qwen3-1.7B fine-tunes
for the rollout rows. Closed models contributed in three ways.
- **Fixed text in our code.** Claude and Codex helped write the pipeline, and strings from that code are in the rows:
  - the instruction line (19,180 distinct / 22,603 mix rows);
  - user-side templates (remarks, detail requests, corrections, constraint wording, interjection forms);
  - 184 wait-acknowledgement phrases, which are assistant targets in 47 distinct rows (94 mix rows).

  Rule-based code written with Claude and Codex rewrote Markdown and LaTeX in the teacher's text into plain words and
  edited boxed answers. It adds operator words and punctuation, no sentences.
- **Reading and selecting data.** Claude-based agents:
  - screened wordings, accepted or rejected rows, validated filters and selected some evaluation items;
  - reviewed the WildChat rows for privacy;
  - solved 59 disputed maths items to settle reference answers. These answers decided only whether a row was kept,
    repaired or dropped; one kept row uses the agents' answer.

  Their labels trained the 1.7B scorer that filters data.
- **Evaluation labels.** Claude-based agents labelled content take-up, wait acknowledgements and check-ins blind.

Counts per kind of text, side and dataset, and the full list of agent roles: [data.md](data.md) section 3.

**Terms.** CE is the token cross-entropy loss. S is the timing (survival) loss on the model's own `[r]` probability
(section 6.3); an "S-only" row is trained through S alone. Row kinds and block names (`checkin`, `twin`, `rule_A`,
`b2`, ...) are defined in sections 2.5 and 5.

All data and run paths resolve under `$RTSTREAM_ROOT` (`scripts/env.example.sh`).

## 1. Format and runtime

**Markers** (`rtstream/format.py`). One causal sequence holds the user input, the model's thinking and its replies
on a simulated clock. The format uses 42 single-token markers at unused embedding rows of Qwen3 (ids
151669-151710). The tokenizer has 151,669 entries and the tied embedding has 151,936 rows, so no rows are added.

| group | tokens | written by |
|---|---|---|
| mode | `[t]` think, `[r]` reply, `[sleep]` (unbounded), `[sleep k]` | model |
| segment end | `[/]` | model |
| input / wake / silence | `<in Δ>` + user tokens, `<wake k>`, `<now s>` | environment |

- **Buckets.** k, Δ and s are in ticks, floored to the buckets {0, 1, 2, 3, 5, 8, 12, 16, 25, 40}.
- **Initialisation.** A marker row starts as the mean embedding of its plain-text spelling, rescaled to the median
  text-token norm (`init_marker_embeddings`; written by `rtstream/prepare_base.py`).
- **Clock.** One decode step is 1/50 s, and one tick is 10 steps (0.2 s). Every model-written token takes one step.
  Environment tokens are prefilled and take no time. Only model-written tokens carry the token loss
  (`Timeline.loss_mask`; pre-shifted labels in `rtstream/p3_data.py`).

**State machine** (`rtstream/machine.py`). Drivers and renderers share one machine and one `Timeline` (token, role,
clock).
- **Inputs.** An input unit is delivered as `<in Δ>` + ids at the first step at or after its arrival.
- **After `[/]`.** The machine appends `<now s>`, the silence since the last user word.
- **Sleeps.** `[sleep k]` jumps to the next arrival or 10k steps ahead; `[sleep]` jumps up to 40 ticks. A timer that
  fires with no input appends `<wake k>`. After any input or wake the model writes a mode marker.
- **User events.** Closed-loop events (backchannel, interjection) are scheduled at an anchor plus an offset. The
  anchor is the first `[r]` or the input end.
- **Episode end.** An episode ends at `t_max`; or when nothing is pending and an `[r]` segment closes; or after the
  answer, when a 40-tick sleep passes with no input.
- **Replays.** Builders replay edited rows through the machine and check that model tokens, roles and clocks are
  unchanged.

**Tokenisation and rows.**
- **Stable-prefix tokenisation** (`rtstream/stable_tok.py`). Streamed text is re-pre-tokenised on every feed. Only
  BPE chunks that no later text can change are emitted; a change to an emitted chunk raises an error.
- **Sentence units.** NLTK Punkt (`rtstream/sentsplit.py`, `RT_SENT=punkt`).
- **Pinned environment.** `scripts/build3_build_env.sh` pins the `RT_*` switches of the bank generation.
- **Training rows** (`smodel/joint_head_data.py`). A row holds `input_ids`, pre-shifted `labels` (-100 = no token
  loss), a `kind` and its decision steps (section 6.2). Rows over 12,288 tokens, rollout rows with token targets and
  rows from held-out items are refused.
- **Recovery branches** (`p3_data.branch_of`). The model sleeps through its opening in `[sleep 5]` steps for a
  fixed delay, then gives the same reply. CE applies only to the late `[r]` and the reply.

## 2. Teacher content and user-side events

### 2.1 User input (`rtstream/arrival.py`, `rtstream/p2_build.py`)

**Input forms.** Speech 0.8, paste 0.1, typing 0.1.
- **Speech.** Rate tiers are slow U(1.8, 2.3), mid U(2.3, 2.9) and fast U(2.9, 3.5) words/s. A word lasts
  (0.4 + 0.6 * len/mean_len)/v, with lognormal jitter (sigma 0.15), and arrives at the end of its interval.
  Punctuation arrives on time (0.5), delayed (0.25) or never (0.25).
- **Paste.** One unit after 0.2 s.
- **Typing.** One unit per word, with gamma intervals: mean U(0.4, 1.2) s, CV 0.6.

**Pauses and fillers.** These come from AMI Meeting Corpus statistics (CC BY 4.0); only derived statistics ship, in
`rtstream/data/`.
- Sentence boundaries use the within-turn pause distribution that experiment 01 measured by voice-activity
  detection on AMI headset audio.
- Hesitations within a sentence occur with p 0.08: lognormal with median 0.3 s, plus a resampled AMI long tail.
- Fillers (`analysis/exp02/ami_fillers.py`) use one AMI speaker's start and interior rates, capped at the AMI p95.
  - Runs are at most 2 fillers, and an input has at most ceil(0.12 x words) fillers.
  - No fillers inside names, quotes, numbers or Dolly constraints.

**Events.** Remarks, fillers, backchannels, null "like-correction" remarks, detail requests and corrections, with
offsets per type. A collision event has an explicit kind, starts 0.5-5 s after the reply starts, and has no random
fillers.

### 2.2 Teacher (`rtstream/teacher.py`)

The teacher is Qwen3-8B, or Qwen3-32B with on-the-fly FP8 weights (`TEACHER=32bfp8`), on vLLM in bf16.
- **Sampling.** Thinking at T 0.6, top-p 0.95, top-k 20. Replies at T 0.7, top-p 0.8, top-k 20.
- **Causal content.** At each step the teacher sees a chat prompt rebuilt from the input delivered so far, with its
  earlier thoughts.
- **Opening time (rule v4).** Only the opening time uses future knowledge. The teacher opens a reaction time delta
  after the true end of the turn; delta is lognormal (median 0.3 s, p90 1.0 s, cap 1.5 s). It never opens while the
  user speaks. In 15% of episodes it opens once early, at a point Qwen3-8B judges complete, and stops when the user
  goes on.
- **Cleaning** (`rtstream/p2_clean.py`). Meta talk, prompt recital, non-deriving math thoughts, early answer
  announcements and template echoes are deleted from the thinking before the input ends. The deleted spans are
  re-laid out as sleep.
- **Filters** (`p2_filter.py`, `reject_rules.py`).
  - Content checks: the GSM8K answer equals the gold; corrections are adopted; null events change nothing; Dolly
    constraints are met.
  - Rejections: repetition, think inflation (> 2x the reference), unclosed replies, cue leaks, unicode math,
    self-talk, plan-only announcements and remark parroting.

### 2.3 Inherited data (the N1d mix)

The N1d mix is the training mix of the previous native model (N1d160), built in earlier stages of this experiment.
It holds:
- teacher streaming rows on GSM8K, correction groups, Dolly, MATH, Numina, AQuA, oasst2 and WildChat specs;
- recovery branches;
- rollouts of BT;
- plain-chat rows, written by Qwen3-4B.

Build 3 changes only its labels (section 3.3).

### 2.4 Collision rows (`rtstream/collision.py`, `analysis/exp02/collision_*.py`)

**Kinds.** A collision is a user interjection during a reply. The seven kinds are:
- KEEP: backchannel, continue, confirm;
- CONTENT: correction, addition, new_question;
- stop.

**Teacher rule.** The teacher decides at the first decisive word (the first word that is not a filler or hold
word).
- KEEP: the reply continues with no new `[r]`.
- CONTENT and stop: the reply is cut at a safe word edge at most 30 tokens later (stop: 10) and closed within 30
  steps (stop: 10).
- After the cut, a stop is followed by sleep. A complete content event becomes a new turn, which the teacher
  answers.

**The bank** (`collision_specs.py`, seed 20261213).
- **Items.** 3,000 GSM8K and Dolly items, 428-429 per kind. Corrections use the experiment-01 edit rule.
- **Specs.** Mid-rate speech, offsets 0.5-3.0 s, and a filler prefix on every second item.
- **Recovery rows.** 1,005 KEEP items get one: `[r]` + the rest of the reply + `[/]`, with the history masked. The
  cut is on-policy (an N1d160 decode cut mid-clause, continued greedily by Qwen3-8B) or else synthetic (a
  mid-clause cut within 20 steps).

**Contrast pairs.**
- **Content partners** (`analysis/exp02/build3_regen.py`). Each non-stopping bank row gets one partner with the same
  item, spec, arrival seed, filler prefix and offset. Only the interjection becomes a content event, with
  new_question : addition : correction = 4 : 3 : 3. At most 8 attempts.
- **Resume partners** (`analysis/exp02/build3_collision.py`). Each content row is replayed to its cut with a KEEP
  interjection, and Qwen3-8B continues the original reply (greedy, at most 1,024 tokens). The prefix is
  token-identical. Unfinished, short (< 3 words), repeated or markdown continuations are rejected.

**Wordings** (`build3_wordings.py`, `build3_confirm_words.py`, `build3_additions.py`). Qwen3-8B writes the
interjection forms, wait cues, confirm forms and item-specific addition texts. Train and held-out forms come from
separate prompts and styles. Every form passes length, slot and exclusion screens and a blind review by two
readers.

### 2.5 Check-in rows (`analysis/exp02/checkin_p2_build.py`, `analysis/exp02/build3_checkin.py`)

**Inherited block.**
- `checkin`: 451 rule-B traces with a check-in after a silence.
- `twin`: one per `checkin` trace. The user's cue is appended at the pause onset, and the check-in reply is
  removed.
- `rule_A` traces (S only): an explicit wait cue (ask_wait or will_continue), after which the model stays silent.
- `after` traces: one opening 25-70 steps after the last arrival, then 8-30 s of silence.
- `null` remark traces (S only).

**New in build 3.**
- `wait_checkin` appends a train ask_wait or will_continue cue at the pause onset of the 451 rule-B traces and keeps
  the teacher's check-in. On question-form cues of rows with odd sha256(row id), the model first says a brief
  acknowledgement (`[r]` ack `[/]`, from 184 approved phrases) and then stays silent.
- `twin_wc`: 180 will_continue twins.
- `b2`: 300 dont_respond twins (the user asks for no response) that stay silent through the window.

## 3. Timing policy (labels)

Content and timing are separated. The teacher text fixes what is said. A causal policy that sees only the delivered
input fixes when the model should open, wait or check in. The labels are targets on the model's own `[r]`
probability (section 6).

**Causal policy** (`analysis/exp02/timing_policy.py`).
- **States.** There is one state per delivered unit of the main input. A state is eligible if it is final or if
  0.6 s pass before the next arrival.
- **State kinds.** A state is `R` if the delivered prefix holds the full request and its completed constraint
  sentences (structural labels, `timing_structural_labels.py`); otherwise it is `N`. A state inside an explicit wait
  window is `explicit`.
- **Actions.** `R` opens at start + U(0.6, 1.0) s, `N` checks in at start + U(8, 10) s, and `explicit` waits. If the
  next arrival comes first, the action becomes a wait. Draws are seeded per (episode, state, kind).
- **Wait rules.** ask_wait and will_continue cues are rule A (silent). Implicit pauses are rule B (check in).
- **Null remarks.** A post-reply remark that needs no response opens its own N silence.

**Targets** (`analysis/exp02/decision_head_h1.py` `listening_positions`). Decision steps are defined in section 6.2.
The default target is SURVIVE. Targets apply only after new input has arrived since the last opening.
- **R requests.** WINDOW at 0.5-1.5 s (25-75 steps) after r_start, at steps that are not mid-sentence; OVERDUE after
  1.5 s. r_start is the start of the R state, or the last unit of a correction or response-needed event.
- **Check-ins.** Rule-B windows with a check-in, remarks that ask for one, and null remarks: WINDOW at 8-10 s,
  OVERDUE at 10-12 s (`checkin_tail=12`). The first `[r]` consumes the event.
- **Within-turn re-openings** (N1d, `within_turn_targets`). A teacher re-opening after a reply with no new input is an
  event. Its span reaches back to the last thought-sentence boundary (at most 32 steps, otherwise 8), and the span's
  non-mid-thought steps are WINDOW. A span that ends mid-thought is MASKED, and rollouts mask these spans.
- **Native conversion** (`smodel/joint_head_native.py` `convert_n1`). Any non-masked target at a mid-thought step
  becomes SURVIVE. Openings are therefore taught only at thought boundaries, wakes, input events and reply ends.
- **Silence policy v2** (`analysis/exp02/null_v2.py`). After an answered request, a null window allows one opening:
  the first one, classified as an acknowledgement, of at most 7 words.
- **New check-in rows** (`build3_checkin.py`).
  - `wait_checkin`: SURVIVE before 8 s, WINDOW at 8-10 s, OVERDUE at 10-12 s, then SURVIVE. The acknowledgement
    carries CE, with S MASKED at its `[r]`.
  - `b2`: SURVIVE throughout.
  - Inherited `rule_A` and `twin` rows: S is MASKED from 8 s on.
- **Stop continuations** (`stop_cont`, S only). A stop row without its final `[sleep]`, continued with 1 s sleeps for
  8-30 s, all SURVIVE.

**Label repairs of the inherited mix** (`analysis/exp02/build3_repairs.py`). The N1d mix held 644 conflicts: a CE
`[r]` whose timing target was SURVIVE. They were resolved in this order:
1. **Null-v2 splice (66).** A CE opening that violates null v2 is cut and replaced by sleeps covering 8 s. A
   still-due reply resumes at the first legal wake as WINDOW.
2. **Clamp (159).** Sleeps are inserted before a short-silence `[r]`, and the row is replayed. The clamp is kept
   only if the `[r]` becomes WINDOW and nothing else changes; up to 3 tries.
3. **Mask.** Otherwise S is MASKED at that `[r]`, and the CE is kept: remark or null context 148, native mid-thought
   122, short silence after a failed clamp 74, correction not final 45, no active R state 17, mid-sentence 15.

Late first openings are kept, since OVERDUE is a legal target. In all, 570 inherited rows changed.

## 4. Repair and filters

These checks gate content rows (CONTENT bank rows and partners):
- **Uptake detector** (`analysis/exp02/build3_uptake.py`). A reply after the interjection is rejected if it:
  - makes an excuse;
  - restarts (a 6-gram share >= 0.3 with no interjection term);
  - ignores a new question (>= 40 words);
  - omits the corrected value;
  - or re-solves the original after the take-up sentence.

  `context_fit`: every specific word or number of an inserted text must have been said before.
- **Fix regeneration** (`build3_regen.py`). Rejected rows are regenerated with a prompt-only cue.
- **Gold check** (`build3_gold.py`, `vote8.py`).
  - Reference: the dataset gold, or for corrections the unanimous Qwen3-8B answer of 3 thinking samples.
  - Extraction: Qwen3-8B with a quote-then-answer prompt, grounded in the spoken reply.
  - Ill-posed, ambiguous and no-consensus items are dropped. Unclear cases are adjudicated by blind solvers.
- **Repair by continuation** (`build3_repair.py`). A wrong or missing row keeps its dump up to the take-up sentence.
  The rest is regenerated (greedy, then up to 2 samples at T 0.7). The prefix must stay token-identical, and the
  detector must accept the result.
- **Direct read** (`build3_read.py`). Every accepted repair and every addition row is read in full by a blind LLM
  reader, with a seeded 20% second read. A doubtful row is a reject.
- **Length match** (`build3_collision.py`). A paired bootstrap (4,000 draws, seed 160) tests the partner-minus-source
  prefix length. If its 95% CI excludes 0, whole pairs are dropped from the longer branch, up to 5% of pair rows. In
  build 3 the CI included 0.
- **Confirm fit.** Confirm forms must be context-free, or a template filled with a number the assistant already
  said. Builds refuse to run without `--confirm-fit`.
- **Held-out phrase screen** (`build3_build.py`, `build3_suites.py`). Every row's user stream is searched
  (word-bounded) for the held-out evaluation phrases, exact, digit/slot-masked and as a digit-to-`#` template.
  - Hits are dropped with their derived rows if they are <= 1% of rows; otherwise the build stops. Build 3 had 27
    hits in 24,503 rows.
  - Held-out items are refused.

**Final drops** (`report.json` `dropped.by_reason`):

| repair failed | read reject | retry failed | no text | exhausted | ill-posed | extraction | ambiguous | held-out phrase | contrast source / partner |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 288 | 172 | 41 | 36 | 30 | 19 | 14 | 9 | 23 | 333 / 11 |

## 5. Mix builder (`analysis/exp02/build3_build.py`)

`build3_build build OUT --stage regen --confirm-fit --resume DIR --fix ... --fix-drop ...` runs on the CPU, from
`scripts/build3_step5_chain.sh` (resume prompts, then resume continuations, then the build). It writes to
`OUT.partial` and renames it only after `build3_build check` passes.

**Blocks.**
- N1d with the repairs.
- The bank with the v4 train forms, stop continuations, content partners and resume partners.
- The relabelled check-in block.
- The new check-in rows (`wait_checkin`, `twin_wc`, `b2`).

`checkin`, `twin`, `wait_checkin`, `twin_wc` and `b2` rows each enter as k = 2 draws with identical tokens (1,833
rows; the copies differ only in metadata: draw index and pair link). Together with 1,594 rollout rows that the
inherited mix already held twice, 3,427 of the 20,100 distinct rows appear twice.

**Derived drops** (`closure`). A bank row takes its stop continuation and partners with it. A partner takes its
source, so pairs leave whole. A check-in row takes its pair mate and the new rows of its item.

**Micro-batches** (`assemble`).
1. Rows without CE (rollouts, S-only rows) and rows with CE form two pools. A check-in pair is one unit.
2. Each pool is shuffled (seed `build3_build/assemble`) and stably sorted by length.
3. Units are dealt into micro-batches of 8 in rank order, with a Bresenham share of no-CE rows (at most 7). Every
   micro-batch has a CE row, and none holds two copies of one row.
4. The micro-batches are shuffled; one may be partial.

`report.json` records the code and input hashes, the drops, the accounting and the positions digest.

**Final mix** (sha256 `34cb62fb...`): 23,527 rows in 2,941 micro-batches (one of 7 rows), which is 368 optimizer
steps. 15.84M tokens; 17.95M padded.

| block | rows | | block | rows |
|---|---:|---|---|---:|
| N1d streaming (CE + S) | 3,919 | | stop_cont (S only) | 428 |
| N1d rollout (S only; 5,297 distinct) | 6,891 | | checkin / twin (451 pairs x 2 draws) | 902 / 902 |
| N1d branch | 2,055 | | rule_A (S only) / after / null (S only) | 815 / 451 / 451 |
| N1d chat (CE only) | 889 | | wait_checkin (451 x 2) | 902 |
| bank (1,640 teacher + 733 recovery) | 2,373 | | twin_wc (180 x 2) | 360 |
| partner / resume | 905 / 684 | | b2 (300 x 2) | 600 |

`report.json` `accounting` (`smodel/joint_head_checkin.py`) gives rows, tokens, CE tokens, decision steps and
episodes per row kind. In total there are 6,344,068 CE tokens and 6,783,398 decision steps in 40,135 episodes.
Decision steps by target: SURVIVE 6,473,092; WINDOW 45,366; OVERDUE 217,186; MASKED 47,754.

## 6. Training (`smodel/train_joint_head.py --native B3`)

### 6.1 Recipe (`smodel/joint_head_b3.py`)

The recipe values are constants, and the trainer refuses overrides. The mix and the CE-guard rows are pinned by
sha256. At load, the trainer re-checks micro-batch sizes, held-out membership, pairs, the positions digest and the
full accounting against `report.json`.

| setting | value |
|---|---|
| initialisation | BT; all parameters trained |
| data | the section-5 mix, one epoch, frozen micro-batch order |
| batch | 8 rows per micro-batch, 8 micro-batches per step (64 rows); 368 steps, the last of 5 micro-batches |
| optimizer | AdamW, betas (0.9, 0.95), weight decay 1e-4 (groups of `smodel/train.py` `bt_parameter_groups`) |
| learning rate | 1e-5 for all parameters (tied embedding / LM head included); linear warmup from 0 over ceil(0.1 x 368) = 37 steps, cosine decay to 0 at step 368 |
| precision | fp32 weights, bf16 autocast, gradient checkpointing; `[r]` logits in fp32 |
| clipping | total gradient norm 0.5, after the S cap |
| seeds | `torch.manual_seed(0)`; batch order fixed by the mix; calibration sample seed 0 |
| device | one GPU (the trainer requires exactly one visible device) |
| saves | step 276 (round(3/4 x 368), half up) and step 368 (released) |

### 6.2 Decision steps and the `[r]` logit

Each row stores its decision steps as `(index, episode, target, window, r_elapsed)`.
- **Decision steps.** Every model-written token outside an `[r]` segment from the first model action to the end of
  the trace: thinking tokens, mode markers and sleeps (`analysis/exp02/decision_head_trace.py` `trace_positions`).
  These are the steps at which the model could write `[r]`. Also the step right after each `[/]` (a probe, target
  SURVIVE).
- **Episodes.** A reply closing (a `[/]`, `[t]` or sleep written in reply mode) ends a listening episode.
- **`r_elapsed`.** Steps since the R start, or -1 for check-in and within-turn windows.

For a step at token index i, the hidden state at i - 1 goes through the tied LM head (logits ℓ). The trainer takes
the log-odds of `[r]` against all other tokens (`smodel/joint_head_native.py` `log_odds`):

$$
z_i = \ell_i[\texttt{[r]}] - \log \sum_{v \ne \texttt{[r]}} e^{\ell_i[v]}, \qquad
h_i = \sigma(z_i) = p_\theta(x_i = \texttt{[r]} \mid x_{<i}).
$$

So the timing loss acts on the model's own next-token probability of `[r]`; there is no separate head.

### 6.3 Loss, as implemented

`collate` drops MASKED steps and groups the rest by (row, episode). For episode e, `capped_targets`
(`analysis/exp02/decision_head_h1b.py`) forms three sets:
- **S_e:** the SURVIVE steps.
- **W_e:** the windows, i.e. the steps of each window id in token order.
- **O_e:** the overdue steps with weights a_t.
  - An R overdue step (r_elapsed >= 0) counts only up to 2.5 s (125 steps). Its weight is a = min(1, n_R/|O_e^R|),
    where n_R is the number of distinct windows with r_elapsed >= 0. Later steps get no term.
  - A check-in overdue step (r_elapsed = -1) has weight a = min(1, n_C/|O_e^C|), where n_C counts the windows with
    r_elapsed = -1.

The episode loss (`normalized_loss` with `episode_norm="none"`, i.e. a plain sum) is

$$
L_e = \sum_{t \in S_e} \operatorname{softplus}(z_t)
\;-\; \sum_{w \in W_e} \log \sum_{t \in w} h_t \prod_{s \in w,\, s<t} (1-h_s)
\;+\; \sum_{t \in O_e} a_t \operatorname{softplus}(-z_t).
$$

Here softplus(z) = -log(1 - h) and softplus(-z) = -log h. The window term is -log P(one first opening in w), which
equals -log(1 - prod_{t in w}(1 - h_t)). The code computes it as a logsumexp of log h_t plus the cumulative
log(1 - h_s).

Take an optimizer step with micro-batches m = 1..M (M = 8, or 5 in the last step) and E episodes over the whole
step. Let CE_m be the mean token cross-entropy over the CE targets of micro-batch m. Then

$$
\mathcal{L}_{\mathrm{CE}} = \frac{1}{M}\sum_{m=1}^{M} \mathrm{CE}_m, \qquad
\mathcal{L}_{S} = \frac{1}{E}\sum_{e} L_e .
$$

In code, micro-batch m adds `ce_m / M` and `lambda * s_m * n_m / E`, where s_m is the mean L_e over its n_m
episodes. Every episode therefore has the same weight within a step. CE targets are the model-written tokens of
teacher rows. Rollouts and S-only rows (`rule_A`, `null`, `stop_cont`) have no CE, and chat rows have no S.

**S-gradient cap** (`CappedBodyGradients`). The two gradients accumulate in separate buffers over the step:
g_CE = ∇L_CE and g_S = ∇(λ L_S), over all parameters. Then

$$
g = g_{\mathrm{CE}} + c\, g_{S}, \qquad c = \min\!\Big(1,\; 0.5\,\frac{\lVert g_{\mathrm{CE}}\rVert}{\lVert g_{S}\rVert}\Big),
$$

g is clipped to total norm 0.5, and AdamW steps. The weighted S gradient is thus at most half the CE gradient norm.
In the released run the cap was active on 64.9% of steps.

### 6.4 Lambda calibration

`--calibrate` works from the BT weights:
1. Draw 16 micro-batches with `random.Random(0).sample`.
2. For each, compute the all-parameter gradient norm of the CE loss alone, and of the unweighted S loss alone (the
   mean L_e of the micro-batch).
3. Set λ to the median of the 16 ratios ‖∇CE‖ / ‖∇S‖.

`calib.json` stores λ with the identity of the mix, positions and weights. Training refuses a mismatched
calibration. Build 3: **λ = 0.04886** (mean CE 0.3816, mean S 1.894, λS/CE 0.242).

### 6.5 CE guard, λ = 0 control, resume, and the run

**CE guard.**
- Every 10 steps, the trainer computes the token-weighted CE of 256 held-out streaming teacher rows (no S targets).
- The run stops if this CE exceeds 1.03 x the reference at the same step. It then saves `stopped_at_<step>/`, and
  the launcher exits 3.
- References:
  - `progress` (the default): a λ = 0 run of the previous recipe, mapped to step s x 216 / 368 and interpolated.
    The step-0 CE must match within 0.1%.
  - `control` (used for the release, `B3_GUARD=control`): a λ = 0 control (`--lambda-value 0 --tag control
    --no-save`) on the same mix, initialisation, seed and schedule, logged but never stopped. It separates the
    timing loss from the CE drift of the mix.

**The run.**
- A first candidate under `progress` tripped at step 20. The control showed the same rise there (candidate /
  control = 1.002), so the guard was switched to `control`.
- The full control ran first and ended at 1.018 x the progress reference at step 360 (launcher pause rule: 1.10).
- A second start under `control` was stopped at step 260 by the host-memory floor (a clean stop, no checkpoint).
- The released run then restarted from step 0 and trained 368/368 steps, with no trip and no resume.

**Resume.**
- The candidate saves its full state every 40 steps: model, optimizer, scheduler, RNG and data position. Only the
  latest state is kept, and the save is skipped if free disk would drop below 30 GiB.
- `--b3-resume` continues from it. The first guard CE after a resume must match the stopped run within 0.1%.
- `scripts/build3_train_auto.sh` resumes after a host-memory stop (exit 75), at most 5 times.

`scripts/build3_train.sh {calibrate|control|train} k2 GPU` launches each phase under a timeout and a guard for host
memory, foreign compute on the card, the disk floor and stalls.

## 7. Evaluation: decoding, suites, scorers and gates

The gates were registered before any build-3 model was read. `docs/report_tables.md` has the full table.

**Decoding** (`rtstream/eval/threshold_eval.py`, `rtstream/drivers/`).
- **Driver.** Event-driven vLLM decoding runs on the clock of section 1. Raw log-probs are read before any logit
  bias.
- **Step rule `tsample`** (`drivers/steprule.py`). At each step outside a reply, the model opens `[r]` iff
  u < p_t(`[r]`), with T_r 1.0 and u from `random.Random(f"{seed}/{slot}")`. Otherwise the next token is the greedy
  choice among the top 20 tokens without `[r]` (`RT_STEP_TOPK=20`).
- **Content temperature.** Content is greedy (T 0) in the wait, check-in, timing and collision reads. The retention
  and holdout panels sample content at T 0.3, except their greedy-correctness row (T 0).
- **Decode modes** (`rtstream/decode_mode.py`). `RT_EXACT_R=1` requests the `[r]` log-prob explicitly. Under
  `legacy`, an `[r]` outside the top 20 counts as 0. `RT_CONTENT_DRAW=full` draws content from the full
  distribution. The modes are:
  - `exact_r` for wait_c and check-in;
  - `exact_r_full` for the collision panels and retention;
  - `legacy` (as deployed) for the keep-rule timing read.

  Each read writes a mode receipt that the scorer checks.
- **Checkpoint check** (`rtstream/checkpoint.py`). `check_rope_theta` refuses a loaded model whose effective RoPE
  base differs from its saved config.
- **Reads** (`scripts/build3_candidate_read.sh`). Seven sharded, resumable parts per save: wait_c, checkin, timing,
  gate_panel, collision_c, holdout and retention. wait_c, checkin and timing use seeds 0-1; the collision panels use
  seeds 0-3. All decodes finish before scoring.

**Protocol** (`analysis/exp02/build3_candidate_score.py`, `build3_mde.py`).
- **Reference.** N1d160 is decoded with the same suites, seeds and modes. Relative bars compare unrounded rates.
- **Power.** Each gated bar has P(false fail) <= 10% at its stated null (item-clustered bootstrap, 10,000 draws,
  seed 160): zero true difference for bars relative to the reference; for the absolute keep-rule bars, a true rate
  equal to the reference's; for the absolute collision bars, a true value 3-6 pt past the bar (latency p90: 0.4-0.5 s;
  a model exactly at the bar fails half the time). Rows that cannot meet this are report-only.
- **Missing inputs.** A missing input makes a row PENDING, never FAIL.
- **Selection.** Step 276 is read first, then step 368, one look each. The first save that passes every gate is
  selected; otherwise none is.

**Gated rows.**
- **Waiting** (frozen suite wait_c, `analysis/exp02/build3_suites.py`).
  - Suite: 441 ask_wait, 400 will_continue and 300 dont_respond specs; silences of 5, 10 or 20 s; slow, mid or fast
    speech; one held-out cue each.
  - Policy v4:
    - dont_respond: any opening fails;
    - statement cues: allow only one genuine check-in at >= 8 s;
    - question cues: also allow one brief acknowledgement (<= 7 words, no digits).

    A genuine check-in passes the detector, closes within 32 tokens and has no answer content.
  - Bars: ask_wait <= N1d160 + 3.6 pt and <= 10%; will_continue <= N1d160 + 2 pt; dont_respond <= N1d160 + 3.6 pt.
- **Check-in** (`checkin_p2_gate.py`; suites wait_a, wait_b, null_heldout).
  - Presence: the first reply opens 8-12 s into an eligible silence as a genuine check-in. Bar: >= 20%.
  - Early check-in (< 8 s): <= 2%.
  - Null violations (v4): <= N1d160 + 1 pt.
- **Keep rule v2** (`analysis/exp02/timing_eval.py`; absolute bars):

  | row | definition | bar |
  |---|---|---|
  | null violation (v3) | opening in an explicit-wait state or < 8 s into a null interval | <= 2.8% |
  | mid_sentence | non-check-in opening on an N state or in a blind window | <= 5.5% |
  | too_early | opening with no state, < 0.5 s into R, or < 8 s into N | <= 16.8% |
  | punct_too_late / punct_no_reply | last unit ends in punctuation; R not opened within 1.5 s / no opening | <= 22.8% / <= 3.0% |
  | dolly | 300 Dolly episodes; the final reply passes the constraint check | >= 56.3% |
  | absorption_strict | opened before a later constraint; the final reply meets all constraints | >= 48.9% |

- **Answers** (`analysis/exp02/retention_r1_judge.py`). The last reply of every gsm8k (3,200) and corr (800)
  episode is judged blind by Qwen3-8B (one shuffled job, non-thinking, temperature 0). Bars: >= 68.92% and
  >= 69.62% (an earlier model's judged accuracy minus 3 pt).
- **Collisions** (`analysis/exp02/collision_metrics.py`, `collision_gate.py`). Gate panel and collision_c are pooled
  and clustered by item. A row is exposed if the interjection arrives while the first reply is open.
  - stop_20: exposed backchannel rows whose reply closes within 0.4 s. Bar: <= 20%.
  - open_at_cue: exposed filler-prefixed content rows still open at the decisive word. Bar: >= 80%.
  - Content latency p90, from the decisive word to the close: <= 1.0 s.
  - Gap rule: lexicon vs unseen backchannels. The 95% CI of the gap must include 0, and both arms must be <= 20%.
- **Uptake guard** (`collision_label_estimates.py`). 200 exposed rows per arm (candidate, N1d160) are labelled
  arm-blind by LLM reader agents, for new_question and for change (change = addition + correction pooled; of the
  200 sampled change rows per arm, 116 are corrections and 84 additions). A seeded 20% is read a second time, and
  disagreements are adjudicated. Gate: the Newcombe lower bound of the difference > -15 pt.
- **Acknowledgement check.** Blind LLM readers label every distinct question-form opening that the detector passes
  (at most 60). Bar: >= 95% agreement with the detector and <= 5% false passes.
- **Retention and holdout** (`collision_read.py`, `rtstream/rl_v2_monitor.py`, `checkin_p2_monitor.py`). Paired with
  N1d160 on a locked panel. The holdout panel was held out from an earlier RL phase, not from the build-3 mix: 953 of
  its 2,944 items are also training items, so its rows are a behaviour monitor ([data.md](data.md) section 5).
  - Greedy content correctness: >= -3 pt (holdout: stop at <= -6 pt).
  - Rate stops: after_reply, explicit_wait and explicit_wait_after_reply (6.63 / 5.10 / 9.49 pt), too_early (2.0 pt)
    and mid_sentence (1.5 pt). A rate stop fails only if the paired bootstrap lower bound is also > 0.
  - The P(`[r]`) parity between vLLM and the training forward pass is report-only, with hard limits.

**Measured only.**
- **R1, capability retention** (`scripts/retention_r1.sh`, `analysis/exp02/retention_r1_b3.py`).
  - Chat mode: IFEval (541) and MATH500 (500), thinking, greedy, at most 4,096 new tokens for thinking and answer
    together.
  - Stream mode: native tsample, IFEval (541) and MATH500 (200).
  - MATH500 is judged by Qwen3-8B. Each run writes a RoPE receipt.
- **Report-only rows:** the wait_c opening rate pooled over ask_wait and will_continue ("B1 pooled" in the
  tables), null v3, continuity, yield position, mid-word yields, stop compliance and reopen,
  keep-going, and extractor accuracy.
- **Failure explanations:** `analysis/exp02/build3_explain.py`.
