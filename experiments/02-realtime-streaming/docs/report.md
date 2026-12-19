# Experiment 02: real-time streaming — technical report

Status: finished, December 2026. This is an exploratory study. Method details are in [method.md](method.md), data and
licences in [data.md](data.md), and the commands behind each table in [reproduce.md](reproduce.md). Run names used in
the tables are mapped in the appendix.

## Summary

Experiment 01 assumed free compute: the user waited while the model thought. Replayed against a real clock, its final
model answered GSM8K at 76.2% a median 11.2 s after the user stopped. The base model, reading the full input and then
answering with brief visible working, reached 80.5% at 4.9 s. This experiment removes that assumption.

A pretrained decoder (Qwen3-1.7B) runs on a fixed clock of 50 tokens/s. User text arrives at its real arrival time and
is inserted into the same token sequence between the model's decoding steps. The model alone decides, token by token,
whether to think, speak, sleep, keep talking through a backchannel, or yield to an interjection. There is no external
end-of-turn detector, no voice-activity rule and no decoding threshold. The architecture, vocabulary size and inference
engine are unchanged; 42 marker tokens reuse unused embedding rows.

Key observations:

1. **The cold-start data decides the timing behaviour; RL kept no model that changed it.** We ran five RL lines on
   timing: sequence-level GRPO, a penalty on early content, end-of-turn RL with three credit variants, turn-state RL,
   and RL from the native model. Where measured, RL removed or reduced no-reply episodes (end-of-turn RL 16% → 0–0.7%) and
   improved unseen remark wordings. Timing itself moved only by trading one error for another. This repeats the first
   observation of Experiment 01 under a real clock.
2. **Timing targets must be a function of what the model can observe.** Labels of the form "true end of turn + δ" gave
   identical states contradictory targets. A causal policy that decides only from content so far and elapsed silence cut
   too-early openings from 55% to 13%; the late side then overshot (too late 23 → 46%), which the boundary teacher and the
   native loss addressed (sections 2.3, 3).
3. **The model's state carries end-of-turn information, but ordinary training does not make the opening decision use
   it.** A linear probe on the state plus elapsed time reads the end of turn at AUC 0.92 (time alone 0.90; within the
   last second the state adds most: 0.86 vs 0.64). Data mixes, DAgger rounds and an explicit turn-state token did not
   transfer this to the opening decision. A survival loss placed directly on the model's own reply-opening token did, with
   no extra head (section 3).
4. **Artefacts of the data pipeline become behaviour.** Our teacher cut its own reply on any non-backchannel user
   speech, mostly mid-clause. The model learned this hard cut, the same behaviour we criticise in VAD-driven systems
   (section 6.6). We now log every distribution the pipeline imposes and whether it can be fixed for general use.
5. **Measurements fail silently.** An LLM judge for overlap metrics was at chance level, because it read the rubric with
   flipped polarity. A lenient answer extractor had 7.3% false positives. Several of our early stop rules for RL fired by
   chance on 45–48% of looks. All final numbers come from deterministic metrics, blind labels with reported agreement,
   or a validated open-model judge, under pre-registered, power-checked gates.
6. **Diversity of forms matters more than volume.** An intermediate overlap top-up already transferred to held-out
   wordings (difference-in-differences +36 points vs the previous model). In the final model, about 161 of 270 wrong stops follow
   wordings absent from training and 40 follow wordings seen only inside longer interjections; one-word cues do not stop
   more often than longer ones (an observational split), and 152 of 270 occur mid-clause.

The final model (section 5) against the previous native model trained with the same recipe on older data:

| behaviour | previous | final | gate |
|---|---|---|---|
| stops within 0.4 s on a backchannel ("uh-huh", "right") | 69.1% | **29.0%** | ≤ 20% — fail |
| speaks although the user asked it to wait (held-out wait cues; a brief ack is allowed after a question-form cue) | 32.4% | **2.7%** | ≤ 10% — pass |
| checks in after 8–12 s of silence | 0% | **64.9%** | ≥ 20% — pass |
| takes up a new question raised mid-reply | 60.5% | **78.0%** | non-inferiority — pass |
| takes up a change mid-reply (correction or added condition) | 61.0% | 53.5% | non-inferiority — fail (lower bound −17.0 < −15) |
| yield latency p90 from the decisive word of a real interjection | 1.9 s | 1.52 s | ≤ 1.0 s — fail |
| streaming MATH500 (judge; ±6.5 at n = 200) | 64.5% | 67.5% | measured only |

It fails 7 of the pre-registered gates. Four failures are real: backchannel stops, yield latency, and the seen-vs-unseen
wording rule on two panels (on the held-out panel the gap is not significant, but both arms stop on about 27% of
backchannels). One may be real: take-up of changes (corrections and added conditions; point estimate −7.5, CI [−17.0, +2.2]). Two are
measurement artefacts: the registered detector counts a check-in that the silence policy allows as a violation. We report
them as registered.

## 1. Setting

### 1.1 Clock and sequence

- **One clock.** The model writes at a fixed rate r = 50 tokens/s, one token per 20 ms step. The rate is a design
  constant: hardware that keeps up runs the same model. In a latency harness this held only with the engine in process
  (insertion p99 16.8 ms); a multiprocess engine and a streaming AsyncLLM engine missed the 20 ms budget. All results here
  come from the event driver on the simulated clock; a wall-clock interactive driver is not part of this release.
- **One sequence, event-driven.** All streams share one ordinary causal token sequence with standard positions:
  - `<in Δ>` followed by new user tokens, inserted when they arrive (Δ = bucketed time since the last event);
  - `[t]` thinking, `[r]` reply, `[/]` end of a segment;
  - `[sleep k]` a timer, `<wake k>` its expiry with no new input;
  - `<now s>` elapsed silence, inserted by the environment when a model segment ends.
- **Inserted tokens cost no model time** and carry no loss. Only model tokens count against the rate.
- **Stable-prefix tokenisation.** User text is sent only up to the last token that no later input can change, so the
  training renderer and the live environment produce identical token ids.
- 42 marker tokens reuse unused rows of the Qwen3 embedding table; the vocabulary is not resized.

### 1.2 Runtime

- Decoding runs on vLLM, advanced event by event with prefix caching, so an insertion prefills only the new tokens. In
  process, an insertion takes p99 16.8 ms, within one decoding step (end to end p99 21.9 ms; 33 of 7,234 steps overran).
- Tests: tokenizer property tests (100k random splits), incremental vs one-shot log-probabilities, causality (no output
  depends on input that arrived later), and timing. The log-probability and causality tests pass exactly only in vLLM's
  batch-invariant mode; in default bf16 mode a few episodes differ through batch numerics, not leakage.
- The reply-opening token is sampled from the model's own probability; content is greedy in gate reads, except the retention and holdout panels, which sample content at T = 0.3. There is no threshold or
  hazard rule at decode time.

### 1.3 Scenarios

| group | cases (target behaviour) |
|---|---|
| input form | speech with fillers from AMI transcripts and pauses measured from AMI headset audio; typing; pasted text; ASR noise (1,033 TTS→ASR traces at 6.4 / 7.6 / 11.5% WER and 1,445 simulated at 2–5%, of 12,160) |
| tasks | short math (GSM8K, AQuA-RAT, NuminaMath); math at all MATH levels, long ones may give a status sentence first; general instructions (Dolly, incl. late constraints; oasst2); WildChat; format constraints; plain chat; some ask for detailed steps (13% of kept streaming rows) |
| before the reply | respondable and 0.6–1.0 s of silence (open); mid-sentence, fillers or hesitation (wait); an addition before the opening (keep listening) |
| waits and silence | "wait a second" (wait; a gentle check-in after 8–10 s is allowed); "I'm not done" (wait); a question-form wait request (an immediate brief ack is allowed); "don't respond" (stay silent); long user silence (check in at 8–12 s) |
| during the reply | backchannel, 1–5 words (keep talking); "go on" (continue, no restart); confirmations incl. values (continue); added condition (absorb); new question (address it); changed requirement or correction (follow it); explicit stop (stop at the next word boundary, no reopen); filler-prefixed interjections (decide at the decisive word; at most about one more word, never mid-word) |
| after the reply | unrelated remark (no reply); thanks (silence or a brief ack); a late addition (absorb) |

Not covered: interjections earlier than 0.5 s or later than 3.0 s into a reply, speech
addressed to someone else, sustained overlap, and thinking while speaking.

### 1.4 Models

The base model is Qwen3-1.7B. A 4B model was fine-tuned on the first full data release (section 2) and is not in the
final lineage. The final model is trained from the boundary-teacher SFT model (section 2.3).

## 2. Data

### 2.1 Content: a causal streaming teacher

- **Generation.** An open teacher (Qwen3-8B; Qwen3-32B with on-the-fly FP8 for format and WildChat cells) runs inside the simulated clock.
  It is re-prompted each time a user sentence completes, sees only the input that has arrived, and is told the transcript
  is live. Trigger words and changed values re-prompt it immediately.
- **Teacher choice.** Against the 1.7B base as its own teacher (same prompt and budget), Qwen3-8B's first answer on
  correction episodes was right in 80.0% vs 46.7%, and on GSM8K in 90.7% vs 80.0%.
- **Cleaning.** Sentence-level deletion of meta-dialogue and self-repair talk; math keeps only deriving thought
  segments; answer announcements made before the question ends are deleted whatever their outcome; templates, markdown
  and half sentences at re-prompt joins are removed. Under the same filter, the pass rate rose from 16.0% to 51.3% with
  unchanged accuracy of the survivors.
- **Causal re-layout.** After deletions, later tokens move earlier only over deleted reply spans. Fixing a tick-rounding
  overshoot in the re-layout cut the first-reply-token p90 from 1.48 to 1.14 s.
- **Correctness.** A streaming answer is kept if it equals one of two offline teacher answers on the final question;
  long math keeps the MATH gold. A later audit of inherited rows found 0.35–0.62% wrong references among unanimous
  teacher votes.
- **Spoken math.** Answers are verified on the raw `\boxed{}`, which is then stripped; replies must state the answer as
  spoken text (digits or words), not as LaTeX.
- **Filtering.** A 1.7B scorer with a placeholder head (Spearman ρ 0.811 with quality targets; placeholder AUC 0.938) and targeted reject
  rules. The scorer was trained on labels from Claude-based readers (section 4.4); it scores, it writes no text.

### 2.2 User side

- **Fillers and pauses** come from AMI meetings (fillers from transcripts, pauses from headset audio), split by
  meeting. Most open-model-generated remark types
  for the RL pool failed blind reads, so remark forms come from AMI and from templates.
- **ASR noise.** Kokoro TTS followed by a streaming FastConformer recogniser, three levels. Value changes are kept out of
  answer cells by a key-word guard.
- **Overlap rows.** A bank of interjections over the kinds in section 1.3, at offsets 0.5–3.0 s into the reply:
  - the yield is fast: at most about one more word, never mid-word;
  - contrast pairs: content interjections are addressed, backchannels and continue requests resume the reply. Content
    partners match the item, input, offset and seed (same distribution, not the same tokens); resume partners replay the
    same prefix token for token up to the cut;
  - additions are item-specific and confirmations must fit the context;
  - most wording pools come from an open model (some forms are fixed text in our code written by Claude or Codex,
    section 4.4); the generated pools pass five blind review rounds by Claude-based agents plus a probe round (κ mostly 0.4–1.0 on small subsets, lower on the last supplementary round) and keep a
    distance from held-out forms.
- **Check-ins.** 451 source episodes with a brief check-in 8–10 s into a silence, each with a matched twin in which the
  user explicitly asked to wait, plus after-answer and unrelated-remark controls. The final mix also uses them as
  wait-cue check-ins (902 rows), with 360 twins that teach silence before 8 s and 600 "don't respond" rows.

### 2.3 Timing policy

- **Causal policy.** Behaviour is a function of the content so far and the elapsed silence:
  - respondable and 0.6–1.0 s of silence → open;
  - an addition before the opening → keep listening; after the opening → absorb;
  - not yet respondable → wait, check in at 8–10 s;
  - mid-sentence or an unrelated remark → do not open.

  "Respondable" uses structural labels (the full request, each completed constraint sentence; for Dolly, the end of the
  base request). An 8B completeness
  labeller reached precision 0.25 and was not used.
- **Boundary teacher.** Openings are trimmed back to the last thought-sentence boundary (moved forward only where
  possible), with a sleep fill, and the first opening after the request ends is capped. First openings in mid-sentence
  fell from 93% to 14.3%. This SFT model reached mid-sentence 3.5% and post-remark openings 0.6%, still the lowest of all
  arms, and too-early 9.0%. It failed the timing rules on the late side (punctuated too-late 53.2%, no-reply 5.0%). It is
  the initialisation of the final model; the native loss fixed its late side.

### 2.4 Repair and acceptance

- **Causal repair.** New text is written only by resuming at time t with an open teacher that sees input up to t.
  Models that see the whole episode may only flag or delete. Forced replay reproduced 4,338 of 4,338 prefixes.
- **Blind direct reads** (Claude-based agents) of every accepted content row and repair: one read each, a second read on about 20%, and a
  third-round sample audit of 430 rows with decoys (decoy sensitivity 164/184 = 89%). Bad rows among kept rows: 2.8%
  [1.6, 4.8] (additions 3.9% [2.4, 6.5]), measured before the final gold and repair drops.
- **Reference audit.** Evaluation golds were clean. In the overlap bank, 8.2% of references were wrong and 3.8% of items
  ill-posed, so references are adjudicated. A reference stands when three teacher samples agree with it; when their vote
  disagrees with it or they reach no consensus, two blind solvers (Claude-based agents) decide, else the item is
  dropped (59 items; outcomes in data.md section 3).
- **Rule detectors only pre-filter.** Against blind labels their recall was 0.59 (either labeller) to 0.68 (both), so
  blind reads are the gate.
- **Plan conformance.** Every optional switch records how often it applied; a build refuses a mismatched spec. Three
  switches had once silently done nothing.

## 3. Training: a native survival loss

The opening decision is the model's own probability of the reply-opening token,

$$
p_t=\sigma(z_t),\qquad z_t=\ell_t([r])-\log\sum_{v\neq[r]}e^{\ell_t(v)},
$$

i.e. $p_\theta([r]\mid x_{<t})$, the same probability that decoding samples from. Every step outside a reply is a
decision step: mid-thought tokens, wakes, thought ends and after-reply positions. Each step is labelled
survive ($S$), inside an opening window ($W$), overdue ($O$) or masked. For a listening episode $e$, which ends when a
reply closes,

$$
L_e=-\sum_{t\in S_e}\log(1-p_t)\;-\sum_{W\in\mathcal W_e}\log\Big(1-\prod_{t\in W}(1-p_t)\Big)\;-\sum_{t\in O_e}a_t\log p_t ,
$$

and $L_{\text{surv}}$ is the mean of $L_e$ over the episodes in a batch. The window term rewards opening anywhere inside
the window, not at a single step.

- **Windows.** An episode may have several:
  - 0.5–1.5 s after the request becomes respondable (input complete, not mid-sentence);
  - 8–10 s into a silence, for a check-in;
  - a teacher re-opening inside a turn, spanning back to the last thought boundary.
- **Overdue.** For 1.5–2.5 s past a respondable request, steps get a capped "open now" term,
  $a=\min(1,\#\text{windows reached}/|O|)$. Check-in overdue (10–12 s) has its own weight. Later steps get no term.
- **Masked steps** are dropped: about 0.7% of positions, including teacher openings mid-thought and the label repairs
  of the final build.
- **Update.** $g=\nabla L_{\text{CE}}+\min\!\big(1,\;0.5\,\lVert\nabla L_{\text{CE}}\rVert/\lVert\lambda\nabla L_{\text{surv}}\rVert\big)\,\lambda\nabla L_{\text{surv}}$,
  then gradient clipping. λ is set by gradient-norm matching (0.0489 for the final model). The cap was active on 65% of
  steps. With a 1× cap, two earlier runs tripped the cross-entropy guard at step 30; at 0.5× the run completed.
- **No head and no decode-time mask.** The loss acts on the model's own `[r]` logit, and decoding samples it.
- **Guards.** A held-out teacher cross-entropy guard (3%) is compared against a λ = 0 control at the same step, so mix
  effects are not blamed on the loss. In the final run's first start, the guard tripped at step 20, but the control rose
  4.1% as well, so the rise came from the mix. The final run ended +0.8% above its control (maximum +0.9%).
- **Selection.** The registered rule reads the step-276 save first and the end save only if the first fails, one look
  each, and selects the first save that passes every gate. Both failed. We report the end save.

## 4. Measurement

### 4.1 Timing

A policy-consistent scorer counts too-early, too-late and mid-sentence openings, openings after unrelated remarks,
check-ins and absorption of additions. Bars for these core rows are absolute and unrounded. Most other bars are set
relative to the previous native model.

### 4.2 Content and retention

- GSM8K and correction tasks are judged by Qwen3-8B on every episode. The earlier lenient extractor had a 7.3% false
  positive rate on GSM8K [3.6, 14.4].
- Streaming MATH500 is judged by the same model; on two samples of 40 its agreement with a blind reader was κ 0.90 and
  0.95.
- Retention (R1, measured only): MATH500 and IFEval in streaming and in plain chat. Chat allows 4,096 new tokens
  (thinking and answer); streaming has a 90 s horizon.

### 4.3 Gates

- Every gate is pre-registered. Amendments are dated and committed before any candidate score, and each checkpoint is
  read once.
- Bars come from a power analysis. Each gated bar has a false-fail probability of at most 10% at its stated null: zero
  true difference for bars relative to the reference; for the absolute overlap bars, a true value 3–6 points past the
  bar (a model exactly at the bar fails half the time). An earlier audit of our RL stop rules found several that
  fired by chance on 45–48% of looks.
- Bars are mostly unpaired. The noise floor is set by between-item variance; extra decoding seeds alone cannot lower it
  enough.
- **Overlap with training items.** 953 of the 2,944 holdout items and 307 of the 803 greedy retention items are also
  training items (with different episodes). Both explicit-wait failures come from these panels.

### 4.4 Blind labels

Content take-up, wait acknowledgements and data acceptance are labelled by blind readers who see only the item and the reply,
with one fixed prompt per sheet type. A second reader independently labels a seeded 20% of each take-up sheet, and a
third reader adjudicates disagreements. Agreement: κ 0.907 and 1.0 for take-up; 16 of 16 for the wait-acknowledgement check (all positive, κ undefined); 80 of 80 (κ 1.0) on a report-only sheet classifying
openings in explicit-wait windows (wait-a-second and I'm-not-done cues) as check-ins or answers.
**The readers are Claude-based agents.** Their role went beyond evaluation labels: they also screened wordings, accepted or
rejected training rows, validated filters, selected some evaluation items, reviewed the WildChat rows for privacy, and solved 59 disputed maths items to settle
reference answers (these decided only whether a row was kept, repaired or dropped). Thinking, replies and generated
wordings come from open models, but some fixed strings in code written with Claude and Codex appear in the training rows:
the instruction line, part of the user-side templates, and 184 wait-acknowledgement phrases used as assistant targets in
47 distinct rows (94 rows of the mix). Rule-based code written with Claude and Codex rewrote Markdown and LaTeX in the
teacher's text into plain words and edited boxed answers, adding operator words and punctuation but no sentences. Counts
are in [data.md](data.md) section 3. An earlier episode-quality reader was calibrated against 41 human ratings (exact agreement 54–59%,
within one point 95%), tuned on the same episodes with no held-out set.

## 5. Results

### 5.1 Final model

The final model comes from one uninterrupted 368-step run from the boundary-teacher SFT model; two earlier starts were stopped by guards (a cross-entropy trip at step 20, a host-memory stop at step 260). The mix has 23,527 row slots: 20,100 distinct rows, 3,427 of them in two copies. The table lists the
gated rows that changed status or matter most. The full table is in [report_tables.md](report_tables.md).

| row | previous native model | step 276 | final (368) | bar | final |
|---|---|---|---|---|---|
| backchannel stop ≤ 0.4 s (offsets up to 4.0 s) | 69.1% | 30.4% | 29.0% | ≤ 20% | fail |
| yield latency p90 | 1.9 s | 1.06 s | 1.52 s | ≤ 1.0 s | fail |
| seen − unseen backchannel gap, panel A | −16.0 [−25.0, −7.4] | +4.7 | +10.9 [3.9, 18.0] | both arms ≤ 20%, gap n.s. | fail |
| same, panel B | −20.3 [−29.7, −10.9] | −3.9 | −0.8 [−9.8, 7.8] | same | fail (both arms ≈ 27%) |
| take-up, change (correction or addition) | 61.0% | — | 53.5%, −7.5 [−17.0, +2.2] | lower bound > −15 | fail |
| explicit wait, retention panel (registered detector) | — | +16.0 | +25.5 | ≤ +5.1 | fail (artefact) |
| explicit wait, holdout (registered detector) | — | +16.75 | +22.75 | ≤ +5.1 | fail (artefact) |
| speaks while asked to wait | 32.4% | (2.9%, not citable) | 2.7% | ≤ 10% | pass |
| "I'm not done" → speaks | 3.6% | 6.6% | 4.0% | ≤ 5.6% | pass |
| "don't respond" → responds | 18.8% | 11.5% | 18.7% | ≤ 22.4% | pass |
| check-in in 8–12 s | 0% | 61.2% | 64.9% | ≥ 20% | pass |
| early check-in < 8 s | 0% | 1.06% | 0.59% | ≤ 2% | pass |
| absorption (strict) | 55.0% | 47.3% | 54.5% | ≥ 48.9% | pass |
| take-up, new question | 60.5% | — | 78.0%, +17.5 [+8.5, +26.1] | lower bound > −15 | pass |
| filler-prefixed: still open at the first content word | 21.7% | 80.0% | 80.2% | ≥ 80% | pass |
| GSM8K / corrections (judge) | 69.9 / 75.4 | 70.0 / 73.3 | 71.8 / 72.4 | ≥ 68.9 / 69.6 | pass |

Panel A is the reference panel (seen backchannel forms); panel B holds held-out forms. The step-276 wait value is not citable because its acknowledgement false-pass check was never run. We report the final checkpoint, the end of training, rather than the better-scoring step on any one row.

### 5.2 Reading the failures

- **Backchannel stops.** Of the 270 wrong stops, 112 follow held-out wordings, 49 follow wordings absent from the mix,
  40 follow wordings seen only inside longer interjections, and 69 follow trained wordings that occur as whole
  interjections ("yeah", "okay", "mm-hmm", "right"). Length is not the obvious cause: on one panel, one-word cues stop
  less often than two- or three-word cues (29.5% vs 45.2%, few wordings, observational). The clearest pattern is
  position: 152 of 270 occur mid-clause. The 4.0 s offset, outside the 0.5–3.0 s training range, accounts for 32 of the
  89 stops in the v2-forms arm of panel A.
- **Yield latency** improved over the previous model (1.9 → 1.52 s) but regressed from step 276 (1.06 s).
- **Changes (corrections and additions).** For corrections, the bank holds 368 rows, but only 6 contrast rows pair a correction with a
  backchannel-type partner (606 for new questions, 293 for additions). Only 14 of the 644 eligible GSM8K items admit an
  automatic correction with a verified answer.
- **Explicit wait.** The registered detector counts any opening in an explicit wait. The silence policy allows one
  gentle check-in there. Under the policy-consistent detector both rows improve by about 28 points. The registered
  failures stand.
- **Reported without a gate:** mid-word yields 1.03% on panel A and 2.0% on panel B (flag at 1%). After an explicit user "stop", the model reopens in 195 of 240 panel-B cases (81%; panel A 7.2%) and complies in only 5.

### 5.3 Retention

| | final | previous native | SFT models (three) | base |
|---|---|---|---|---|
| streaming MATH500 (judge) | 67.5% | 64.5% | 58.5–68.0% | — |
| — share opening within 1 s | 72.5% | 64.8% | 18.4% (boundary teacher) | — |
| streaming IFEval (strict) | 50.6% | 51.8% | 45.8–55.6% | — |
| chat IFEval | 55.6% | — | 55.3–61.4% | 68.8% |
| chat MATH500 (judge) | 44.4% | — | 41.6% (one model judged) | 54.4% |

The previous native model was measured in streaming only. Early openings no longer cost streaming math. Chat IFEval sits
at the low end of the SFT range: thinking often does not close within the budget, leaving 21.1% of chat IFEval replies
and 52% of chat MATH500 replies empty (the SFT models show similar MATH500 empties).

## 6. What did not work

Each entry: what we tried, what happened, and why we think it failed.

### 6.1 Opening rules and labels

- **Hard opening rules.** A rule from punctuation categories and pause statistics interrupted 50.5% of Dolly episodes
  (GSM8K 8.9%); a semantic rule based on an 8B completeness judgement interrupted 92–99.5% of input turns. Neither can
  carry task-dependent completeness.
- **"True end + δ" labels.** Usable at first, later found to give identical states opposite targets. Replaced by the
  causal policy.
- **Model-labelled completeness** (8B, 32B). Precision reached 0.9 only at recall 0.27 (32B). Replaced by structural
  labels.
- **Reweighting the opening prior.** Both arms failed. A prior moves the operating point, not discrimination.

### 6.2 Reinforcement learning

- **Sequence-level GRPO on timing** (several reward versions, a dual-ascent price on interruptions). Thinking during
  input collapsed (total thinking per correction episode −79%; math mid-input thinking p90 181 → 0 tokens); priced
  interruptions stayed at about 7% against a 5% target. The policy avoided exposure instead of learning when to open.
- **RL with a penalty on early content.** Early content on Dolly rose by 8–10 points. Side gains: no-reply fell from 12%
  to 1.5–2.5%, unseen remark wordings +9.5 to +12.8.
- **End-of-turn line:** RL with token-level credit, then SFT with a weighted opening loss, then a dense pre-end cost.
  RL removed no-reply (16% → 0–0.7%), but none of the four changes (including rollout-level RL first) made `[r]` use the
  end information that a probe on state
  plus elapsed time reads at AUC 0.92.
- **RL from the native model**, two arms. Nothing regressed, but nothing moved in 10 updates across two continuations;
  long math episodes grew (5.0 → 6.7%), a "start sooner, talk longer" effect of the time reward. Paused.

### 6.3 Explicit state and decision heads

- **A turn-state token** (`<cont>`/`<end>`) written by the model. Early content fell 14–18 points, but the model copied
  its own previous judgement (after an "end", the next was "end" 99% of the time), and 19% of episodes stuck at
  "continue". Training moved the operating point, not discrimination.
- **A head on a frozen model.** AUC 0.969 on teacher traces, miscalibrated, failed on the model's own rollouts.
- **A jointly trained head** passed the timing rules first, but needed an extra component and carried a label bug
  (within-turn re-openings labelled "don't open": streaming MATH500 37% vs 68%). Superseded by the native loss.

### 6.4 SFT mixes and DAgger

- **Timing-policy SFT with wait and check-in rows** produced a learned waiting regime (too late 23 → 46%).
- **DAgger, four rounds.** One round fixed lateness (9.5%) but opened too early (24.1%) and mid-sentence (13.4%). Wake-point
  discrimination swung with the mix (AUC 0.64 → 0.51 → 0.68 → 0.50) while thought-end discrimination stayed at 0.96. Mixes
  do not teach discrimination.

### 6.5 Data generation

- Model judges of coherence (recall 0–20%); a format-constraint planner (75.8 vs 77.9 for the base, p = 0.47); passing
  newly arrived words into the teacher prompt (the teacher wrote "(the user just added …)", leaking the future);
  open-model remark generation (failed blind reads).
- **Qwen3.8-27B-FP8 as teacher.** 31.6% empty replies with our default prompt; a merged prompt cut this to 1 of 30 (still
  above our 2% limit) but cost far more, and in 35–45% of episodes its thinking referred to its own speaking state. Not
  used.
- **Scale.** More data beat more steps: 25% of the data for 12 epochs overfit.

### 6.6 Overlap and check-ins

- **The teacher's hard cut.** On any non-backchannel speech the teacher stopped its reply within about 7 tokens, mostly
  mid-clause. The previous native model learned it: on "go on" requests 2.5 s into a reply it stopped within 0.4 s in
  58 of 85 cases and left 49 of 85 replies without any follow-up. The yield rule and contrast pairs reduced the fast
  stops (69 → 29%), but the final model still fails the stop and latency gates. Abandonment after non-stopping
  interjections did not move between the previous model and an intermediate top-up (29.5% vs 32.8%); it was not measured
  on the final model, and we found no lever for it.
- **An LLM judge for overlap metrics** was at chance level (flipped polarity) and was retired; all overlap numbers were
  rescored with deterministic metrics and blind labels.
- **Check-ins by RL.** The RL start model never checked in (0 of 858 eligible silences), so RL had nothing to reinforce;
  a demonstration cold start was needed.

### 6.7 Measurement mistakes we made

A top-20 truncation of `[r]` probabilities in reads (negligible); a lenient extractor; single-seed and zero-margin stop
rules; rounded bars; explicit-wait gates registered under a detector that contradicts the silence policy.

## 7. Limitations

- Text only: no audio, prosody or screen. Telling a backchannel from an interjection mid-clause, and "is this speech for me", may need prosody.
- One base model size in the final lineage (1.7B).
- Interjection offsets, wording pools and silence statistics are synthetic or meeting-derived; every such distribution
  is listed in [data.md](data.md) with whether it can be fixed for general use.
- Thinking and speaking never overlap in the data; the format supports finer interleaving, but we did not train it.
- Blind labels come from a single model family.
- For 3,845 of the 20,055 distinct training rows, we cannot show from stored records or code that the teacher saw only
  the input that had arrived. We found no sign that it used later input ([data.md](data.md), section 4).
- The final model was trained before a privacy review removed 45 WildChat rows (49 rows of the mix) from the released data.
  The released mix therefore differs slightly from the training mix, and the reported run cannot be repeated exactly.

## 8. Next

- Data: backchannels landing mid-clause, wider interjection offsets, a correction generator with verified answers, a stronger
  teacher for additions.
- Base models: compare newer small open models, including hybrid ones; the single-sequence format needs no attention
  mask and suits linear-attention layers.
- Format: thinking while speaking through token-level interleaving of tracks, with per-track budgets.

## Appendix: run names

| name in tables | run |
|---|---|
| boundary teacher SFT | BT |
| previous native model | N1d160 |
| final model (end save) | B3 final |
| step 276 (mid save) | B3 step 276 |
| jointly trained head | A_rqb |
| 4B model trained on the first full data release | P2v2 4B |
| SFT models in §5.3 | S, BT, W2 |
| native-loss sibling of the previous model | N1c |
| panel A / panel B | gate_n1d160 / collision_c |
