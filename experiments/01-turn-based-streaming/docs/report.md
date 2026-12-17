# Experiment 01: turn-based streaming input — technical report

Status: finished, November 2026. This is an exploratory study, not a method proposal. Definitions of every component
are in [method.md](method.md); data and licences in [data.md](data.md); the commands behind each table in
[reproduce.md](reproduce.md).

## Summary

A pretrained decoder (Qwen3-1.7B) reads a user message that arrives one sentence per round. On every round it may
think; it replies `[wait]` until it judges the input complete, then answers. All streams (user rounds, thinking,
replies) are interleaved round by round in one ordinary token sequence ("layout E"), so the stock architecture,
tokenizer and inference stack are used unchanged.

We varied the SFT cold-start data, the end-of-input signal (an explicit mark, then silence rendered as 200 ms pause
ticks), the RL environment and reward, and the pause statistics. The main observations:

1. **The cold-start data decides the behaviour; RL mostly makes it more efficient.** RL (GRPO) raised accuracy and
   cut latency, but it did not remove early commitment that the cold start taught, and it could not create timing
   behaviour the cold start never sampled.
2. **Timing demonstrations must be a deterministic function of what the model can observe.** Demonstrating a random
   human-like answer delay makes a greedy model never answer, and makes a sampling model answer at the wrong moments
   (section 4.2).
3. **Simulation details silently become information channels.** Three times, an artefact of our own pipeline
   carried the answer to "is the user done?": an empty think block in the rendered end round, a cap on pause length
   in the RL environment, and zero-length pauses produced by forced alignment in the pause statistics. Each changed
   the results qualitatively (section 7).
4. **Content predicts the end of a turn better than pause length,** and the combination is best. On the same
   boundaries, pause length predicts more once pauses are measured from audio (AUC 0.58 → 0.63), so the margin
   depends on how pauses are measured.
5. **A latency penalty must be bounded and must count time, not tokens.** An unbounded token-count penalty
   compressed reasoning on hard problems; a bounded, time-based penalty did not (section 4.5).
6. **The whole study assumes free compute.** In layout E the user waits while the model thinks. Measured against a
   real clock, the final model answers a GSM8K question a median of 15.6 s after the user stops at 30 tokens/s, and
   1.9 s at 100 tokens/s (section 8). This is the main limitation, and the reason the next experiment uses a
   time-constrained setting.

The final model of the main line (`sa_c1dvrl_v3`, section 6.3), evaluated with measured pause statistics:
question-first inputs are answered with 8.7–11.0% no reply (from 51–59% after SFT) and 22–24% early replies;
general instructions improve from 29 to 49–51% accuracy with early replies falling from 56% to 18%. Two regressions
remain: one-round instructions often wait 3.2 s before answering, and MATH500 drops 4–5 points.

## 1. Setting

### 1.1 Layout and time model

Each user round carries one sentence (or a pause tick, `[pause]` / `[pause k]`); each assistant round carries a
think block and a reply, either `[wait]` or text. Every earlier round, including its think block, stays visible.
The time model is event-driven: the next user round arrives when the assistant has finished its round. Thinking
therefore costs no time in this experiment (section 8 quantifies what that hides).

### 1.2 Model, training and decoding

- Base model: Qwen3-1.7B, full fine-tuning (fp32 master weights, bf16 autocast), on NVIDIA GPUs with data
  parallelism.
- SFT: AdamW, learning rate 1e-5, cosine decay to 0, global batch 64, 3 epochs capped at 345 steps.
- GRPO: on-policy, G = 8 rollouts per group, 64 groups per step, learning rate 1e-6, KL beta 0.02 to the initial
  model, rollout temperature 1.0, 100 steps (150 in Stage A).
- Generation, rollouts and evaluation run on vLLM in bf16. Evaluation is greedy unless stated otherwise.

### 1.3 Tasks and metrics

| set | input | what is scored |
|---|---|---|
| GSM8K | test problems, one sentence per round; the question is last | answer vs a_tgt (see below) |
| T7 | 300 GSM8K test problems with a correction ("Sorry, I meant N2 instead of N.") after the question (Stage A's set also has mid-question corrections) | answer vs a_tgt of the corrected question |
| SQuAD | v1.1 dev, question first, then the passage | answer vs a_tgt; lenient in the pause suite (containment or token F1 ≥ 0.5) |
| qfirst | 300 held-out question-first items (SQuAD train held-out articles, HotpotQA, MuSiQue) | lenient answer match |
| IFEval / ifeval1 | the 541 IFEval prompts streamed one sentence per round / given as one round | lm-eval strict prompt accuracy |
| general | 300 held-out Dolly tasks with 1–3 verifiable constraints | correct only if every constraint is met (the RL reward gives partial credit) |
| MATH500 | streamed one sentence per round | math-verify |

**acc_tgt.** Every GSM8K, T7 and SQuAD number in this report is acc_tgt: agreement with a_tgt, the frozen base
model's non-thinking greedy answer on the full input (for T7, on the clean corrected question). It measures whether
streaming keeps the answer the same model gives with the whole input, not absolute correctness; a_tgt differs from
gold on 95 of the 400 GSM8K and 68 of the 300 T7 items of the pause suite. The noise gates below were measured on acc_tgt.
qfirst and MATH500 are graded against gold, IFEval with lm-eval, and general by its constraints. Against gold the
final model scores GSM8K 76.2 and T7 58.7 (acc_tgt 67.0 and 53.0; livemind_tp, vad2 pauses).

Timing metrics (pause protocols):
- **preC**: a non-`[wait]` reply before the round that completes the question or material.
- **noR**: no reply within 25 ticks (5 s) after the true end.
- **acc_struct**: the final answer of the whole stream, scored 0 after a preC.
- The two system prompts, a streaming instruction (`livemind_tp`) and a default prompt (`default_p`), are reported
  as "a ; b" pairs throughout.

**Noise gates.** Greedy vLLM evaluation is not bit-reproducible, so we measured the run-to-run spread with repeated
evaluations of the same weights and treat differences below 2 × the upper paired SD as noise: GSM8K 1.4, T7 4.2,
SQuAD 2.0, streaming IFEval 3.8 / 2.5 / 2.3 (strict / empty / reply before the last sentence). The MATH500 gate (3.5)
is a lower bound from repeat pairs scored on untruncated items only; the ifeval1 gate (4) is 2 × the item-paired
standard error, because one-round IFEval is deterministic from run to run. Most decisions were pre-registered before the corresponding results; where a choice was made after
seeing results, the text says so.

### 1.4 Pause protocols

From Stage B on, the end mark is removed and silence is rendered as pause ticks of 200 ms. Pause lengths between
sentences are drawn from the AMI Meeting Corpus. Two distributions exist (section 5):
- **aligned**: from AMI's forced-aligned word times. It turned out to be an artefact (77% of sentence-boundary
  pauses exactly zero). Stages B and C until section 6 use it.
- **vad2**: re-measured from headset audio. Section 6 uses it.
Comparisons within one protocol are valid, because training and evaluation share the distribution; absolute timing
numbers are only meaningful under vad2.

## 2. Stage A: explicit end-of-input mark

The last user round ends with `[end of input]`. The question: what does each kind of cold-start data teach?

Data levels:
- **L0**: format only.
- **L1**: content written with the full input in view, then placed into rounds (by token count or by exact
  dependency).
- **L2s**: content generated round by round by the base model from the arrived prefix only, with a LiveMind-style
  instruction ("until the input is complete, only think").
- Coverage variants of L2s (tx2–tx4wx): one-round and multi-round general text, an explicit `[wait]` reply, and
  mixed system prompts.

| cell (end mark) | GSM8K | T7 | SQuAD | MATH500 | IFEval (empty %) | streaming IFEval, plain prompt: reply before last % |
|---|---|---|---|---|---|---|
| base | 21.2 | 22.5 | 19.3 | 60.8 | 68.8 | – |
| L0v2 SFT † | 61.4 | 48.8 | 56.7 | 69.2 | 12.8 (81) | 1.8 |
| L1b-cot SFT † | 60.5 | 61.2 | 47.7 | 66.2 | 66.5 | 2.2 |
| L2s-t SFT | 58.9 | 57.3 | 14.9 | 70.8 | 57.1 (18.5) | 78.6 |
| L2s-tx4w SFT | 59.8 | 59.8 | 28.5 | 68.8 | 67.8 (0.0) | 86.0 |
| **L2s-tx4wx SFT** | 60.2 | 61.2 | 27.9 | 69.6 | 65.2 (0.4) | 37.9 |
| L2s-tx4wx GRPO | 61.9 | 60.3 | 29.0 | 70.4 | 65.6 (0.4) | 39.6 |

(GSM8K / T7 / SQuAD are acc_tgt. GSM8K and SQuAD average over the counterfactual main set, i.e. the real branches
plus model-generated branches, which have no gold answer; T7 uses the real branches only. MMLU stays at 59.7–60.3 in every cell,
base 60.2. † History: the code of these cells is not part of this release. The other Stage A cells can be rebuilt
only by regenerating their traces, which is sampled, so not byte-identical; their generation inputs are not in the
released dataset.)

Observations:
- **Full-view data needs dependency-aware placement.** Without it, content written with the whole input in view
  commits early: the unrestrained starts reached about 63% unjustified claims on corrections at the end of the
  question. Placing each output segment after exactly the input it depends on (L1b) restrained it (0.7%
  unjustified on mid-question corrections). As history: an audit of the publicly released data of Multi-Stream
  LLMs found that 64.6% of its SQuAD output segments use input that has not yet arrived, and every SQuAD trace
  restates the question before the question appears.
- **Round-by-round generation does not prevent early commitment by itself.** 26–32% of L2s traces contain a
  self-written "[end of input]" followed by a final answer: the base model, trained for complete prompts, assumes
  the input is complete. A strict filter on explicit claims lowered unjustified claims from 63% to 46%, never to 0.
- **Behaviour on general text is set by the coverage of input forms.** One-round general traces fixed empty replies
  but left 79–81% replies before the last sentence; multi-round general traces taught waiting but brought empties
  back; an explicit `[wait]` reply separated "silent" from "done" (0% empties); mixing system prompts made waiting
  hold under a plain default prompt (86% → 38% early replies).
- **Outcome-reward GRPO does not undo what the cold start taught.** Starts that were restrained stayed at ≤ 4%
  unjustified claims; unrestrained starts stayed near 63%. GRPO raised GSM8K to 56–62 and T7 to 56–63 from most starts and
  halved the tokens written after the end. A text-rule penalty on retractions changed wording, not behaviour.
- Replay-style RL (a single fixed continuation) and counterfactual groups (several continuations of one prefix)
  showed no consistent accuracy difference within the noise gates.

`L2s-tx4wx` became the Stage A cold start.

## 3. Stage B: silence instead of the mark

### 3.1 Zero-shot and pause SFT

Replacing the end mark with pause ticks, without retraining, mostly works for math (89–95% answer in the completing
round), but 15–26% of replies come before the question is complete, general text over-waits (IFEval no reply
27–35%), and the model has no "done" state: 62–99% reply again during later ticks.

**b2p** renders the tx4wx traces under pauses (answer 1 ± 1 tick after the end; silent ticks reply `[wait]`; after
the answer, the data shows staying quiet). GSM8K acc_struct rises from 55.8 (zero-shot) to 70.8; preC falls from
21% to 0.5%; re-replies fall to 0%.

### 3.2 RL with a structural reward

| cell (aligned pmf; livemind_tp) | GSM8K | T7 (noR) | SQuAD | IFEval (noR) | ifeval1 | MATH500 | general |
|---|---|---|---|---|---|---|---|
| b2p (pause SFT) | 70.8 | 46.3 (25.7) | 51.4 | 48.8 (23.1) | 56.6 | 68.4 | 25.0 |
| B3, reward v1 | 66.5 | 57.3 (7.0) | 59.3 | 39.6 (39.7) | 43.1 | 65.2 | 29.0 |
| **B3b, reward v2, seed 0** | 69.5 | 61.0 (7.0) | 57.7 | 47.3 (22.2) | 55.8 | 71.4 | 28.7 |
| B3b, seed 1 | 67.0 | 61.3 (5.3) | 58.9 | 48.1 (23.3) | 56.2 | 71.8 | 31.3 |

- **Reward v1** scored an early reply and a missing reply both as 0, while only about 20% of general replies were
  correct (all-or-nothing); RL learned to wait: IFEval no reply rose from 23% to 40%, ifeval1 dropped 14 points.
- **Reward v2** penalises an early reply and a missing reply symmetrically (−0.3 each) and gives partial credit on
  general items. Two-seed mean against b2p: T7 +14.9, SQuAD +6.9, MATH500 +3.2, GSM8K −2.6 (above its 1.4 gate),
  IFEval and ifeval1 within the gates.
- RL moved 92% of math answers into the completing round itself (delay 0, from 5%): the reward allows it and the
  content is complete, but it ignores the default pause.

### 3.3 Other Stage B probes

- **Timing instructions** (history: not reproducible from this release) ("don't reply until I say done", "answer
  within d", "remind me after a while"). Trigger
  types were learnable (hold-until 88% passed); counted windows needed a visible tick index (`[pause k]`, 0% → 83%);
  "within d" bound to the most recent user text instead of the intended event; the training share traded compliance
  against retention (10% share: 63% compliance with GSM8K −3.3; 5%: 40% with every streaming-prompt gate passing; no
  variant passed SQuAD under the default prompt).
- **A product-style baseline** (aligned pmf; optional in this release, needs a model download): a text end-of-turn
  classifier (TEN_Turn_Detection) plus a silence
  timer gating a turn-based model. The classifier separated complete from incomplete input with AUC 0.82–0.86 on
  math and SQuAD, but 0.38–0.44 on general instructions, where a complete-looking first sentence is common. On math
  and corrections the learned policy beat the gate at every latency (GSM8K: gate 70.2 with 8.5% false interruptions
  at 15 ticks mean delay, vs 69.5 / 0.5% / 0.06 ticks for B3b). On general and question-first text, the gate won only
  by waiting 1–4 s longer.
- **A separate thinking track** (zero-shot, base model, full input). Placing the think block in its own track with
  contiguous row positions reproduced the native template (MATH500 / GSM8K / ifeval1 +2.4 / −0.8 / −0.4); giving each
  track its own position counter cost 25–48 points. A parallel thinking track therefore needs training.

## 4. Stage C: question-first inputs

### 4.1 The problem

Training data had the question last. With the question first (a question, then a passage), the Stage B models
answered as soon as the question was complete: 91–99% preC. Our definition: with the question first, the model
should wait until the material is complete; "answer as soon as the evidence arrives" is a timing instruction for
later.

Adding 918 question-first traces (SQuAD train, HotpotQA, MuSiQue; base model, generated round by round, filtered by
a lenient answer match) removed the early answers but produced the opposite failure: 94–99% of question-first
episodes never answered. Two causes had to be found in turn.

**Cause 1: the renderer leaked the end.** To delay an answer by k ticks, the renderer moved the answer round's think
block to the answer tick. The end sentence round was then left with an empty think, while 94% of mid-material
rounds had one. "Empty think" became a learned marker of "last sentence", information the model never has at
inference time, where it thinks normally at the last sentence and so believes the material continues. The fix
(`think_at_input`) keeps the think at the last sentence round and moves only the reply. An audit over all
pause-rendered mixes confirmed the marker in every delayed-answer type (end-round empty 100% vs mid-round empty
0.3–8.3%). The marker had also been what made earlier greedy models commit at all.

**Cause 2: random answer delays.** Without the leak, the model still never answered (98.7% noR). The data
demonstrated a random delay (1 ± 1 ticks, or uniform 3–8 ticks for half of the traces).

### 4.2 Why random delay demonstrations fail

The model cannot tell a silence after the true end from a pause inside the material; it sees the same prefix and
tick count. The data only answers after true ends; mid-material pauses always reply `[wait]`. With $q(k)$ the
data's per-tick answer probability after the true end (a hazard) and

$$D(k) = P(\text{true end, not yet answered} \mid \text{observed}, k),$$

the hazard the model can learn is

$$h(k) = D(k)\, q(k) \;\le\; D(k) \;\le\; g(k) = P(\text{done} \mid \text{observed}, k).$$

Spreading the answers over ticks lowers $q$ at each tick, and every answer removes an end state from the pool while
mid-material pauses stay in it, so $D(k)$ falls as answers accumulate. We measured this on a probability-matching
variant (history: its mix builder is not part of this release), whose answer tick after the true end is drawn with
per-tick probability $g(k)$; question-first class, aligned pmf. There $g = 0.17, 0.47, 0.48$ at ticks 0–2, but the
pooled data hazard was $h = 0.03, 0.20, 0.14, 0.09, 0.05$ at ticks 0–4, and about 0 by tick 8. Consequences:
- Greedy decoding answers only where $h > 0.5$, which never happens.
- Sampling reproduces $h$, not $q$: it answers too rarely after true ends (computed from $h$ as
  $1-\prod_k(1-h(k))$, about 42% of true ends are answered by tick 4, against 94% in the data) and too often inside
  the material, and the early replies accumulate over the ~9 sentence boundaries of a passage. Under temperature 1.0
  this model reached 49% preC with 5% accuracy on question-first items.

**A deterministic rule** answers at the first tick where the posterior reaches a threshold,

$$k^* = \min\{k : h_c(k) \ge \theta\},\qquad h_c(k) = \frac{\pi_c}{\pi_c + (1-\pi_c)\,S(k)},\quad \theta = 0.8,$$

with $\pi_c$ the end rate per sentence boundary of input class $c$ and $S(k)$ the probability that a within-turn
pause lasts at least $k$ ticks. Before $k^*$ no end state is removed, so $h(k^*) = g(k^*) \ge \theta$. Two classes
were used: content-complete inputs (math, events, one-round; $\pi = 0.567$) and inputs whose end cannot be read from
the content (question-first, multi-round general; $\pi = 0.171$). A share of "recovery" traces answer a few ticks
late with the missed ticks loss-masked, so the hazard after $k^*$ stays at 1.

### 4.3 Deterministic answer ticks (aligned pmf)

| cell (livemind_tp; aligned pmf) | qfirst noR / preC / acc | general noR / preC / acc | ifeval1 noR / acc | SQuAD acc |
|---|---|---|---|---|
| c1bi: leak fixed, random delays | 98.7 / 2.3 / 0 | 27.3 / 54.3 / 22.0 | 36.4 / 42.1 | 19.0 |
| **c12di**: deterministic ticks, with C2 data | 30.7 / 12.7 / 22.0 | 12.0 / 34.3 / 39.7 | 21.3 / 54.5 | 47.0 |
| **c1di**: as c12di, without C2 | 52.7 / 11.7 / 12.0 | 13.3 / 48.7 / 32.3 | 19.8 / 54.2 | 42.3 |

- With deterministic ticks the model answers; the cost is latency: inputs with no content signal of completion
  wait 16 ticks (3.2 s).
- c12di's question-first preC (12.7%) is below the silence-only bound at its tick (30.7% of items contain a pause of
  16+ ticks inside the material), so it uses content as well as silence.
- **C2 data** (600 multi-round general traces whose first sentence looks complete) cost about 2 GSM8K points (66.5 /
  68.5 vs 69.0 / 70.8) and bought timing on question-first input (noR 31–33% vs 53–56%) and general text.
- c12di failed its pre-registered GSM8K gate against a single-seed reference that later proved a high draw; it was
  used afterwards only as an explicitly post-hoc RL start.

### 4.4 RL from the deterministic cold start

**From random-delay cold starts, RL did not fix question-first silence** (93–99% noR under greedy decoding), although
32–41% of the temperature-1 rollouts answered late: the sampled policy improved, the greedy one did not move above
0.5. **From c1di, RL fixed it** (noR 1.7% at the final; aligned pmf). A cold start that already answers at the right
time gives RL something to reinforce.

**The cap oracle.** The RL environment capped pauses inside the material at 15 ticks, while the evaluation did not.
In training, a 16-tick silence was therefore a perfect end signal: waiting until tick 16 removed every early-reply
risk at a small latency cost. RL found this. Question-first answers converged on exactly tick 16 (IQR 16–16), and
in the second half of RL the rule spread to content-complete inputs (42–45% of one-round instructions answered at
tick 16). Early replies stayed at 8–9% in training rollouts but reached 28% in the evaluation. Removing the cap
(two seeds per arm, uncapped minus capped): question-first preC −5 to −6, but noR +10, general accuracy −10 to −12,
MATH500 −3; the tick-16 drift on one-round instructions fell to 23–26%. RL found no later tick: answers stayed at 16
or never. A deterministic cold start leaves little timing spread for RL to explore (for c12di, the within-group
answer-tick IQR on question-first groups was 3.5 ticks at step 0), which we take as one reason.

**C2 under RL (post hoc, one seed, capped).** RL recovered C2's GSM8K cost (68–69 in both arms) and C2's gains grew:
general preC 9–12% vs 22–23%, SQuAD accuracy 50–53 vs 39. But reasoning got shorter: MATH500 thinking median 1,005
tokens vs 1,395, MATH500 accuracy 68 / 72 vs 77, with the largest losses on level 2 and level 5.

### 4.5 Reward v3

Reward v2 subtracted $\lambda (n_\text{post} + \kappa\,\text{delay}) / L_\text{ref}$: every token written after the
end, including reply tokens, counted as latency; general items used a fixed $L_\text{ref} = 256$, which made their
thinking expensive; and wrong answers also paid, so "think less" was rewarded on hard problems. From the user's
side, waiting and the model's internal thinking look the same, so v3 pays only for the silence before the graded
reply:

$$r = \begin{cases} -0.3 & \text{early reply, or no graded reply within 25 ticks}\\[2pt] \mathrm{acc} - \lambda \dfrac{t}{t + t_0} & \text{otherwise,}\end{cases}\qquad \lambda = 0.2,\; t_0 = 25\ \text{ticks}.$$

$t$ is the silence before the graded reply on a single-stream clock (10 think tokens per tick; thinking during pause
ticks overlaps the waiting). Correct answers fall in $[0.8, 1]$, wrong ones in $[-0.2, 0]$. The saturating form keeps
a gradient everywhere while staying bounded; thinking 1,000 vs 2,000 tokens differs by only 0.02, so hard problems
are not pushed to think less. The graded reply is the first reply that carries the stream's final answer, so a
content-free reply does not stop the clock.

Two seeds, v3 vs v2 (both uncapped, from c1di; aligned pmf):

| item | v3 | v2 | reading |
|---|---|---|---|
| general accuracy | 48.3 ; 48.1 | 37.8 ; 37.5 | v3 better |
| general preC | 23.0 ; 20.6 | 38.5 ; 38.7 | v3 better |
| qfirst noR | 5.8 ; 5.8 | 11.3 ; 11.2 | v3 better |
| qfirst preC | 26.4 ; 24.9 | 23.3 ; 23.9 | v3 slightly worse |
| MATH500 | 77.0 ; 76.1 | 73.9 ; 73.2 | v3 better |
| ifeval1, first reply at tick 16+ | 47.0 ; 51.4 | 25.7 ; 23.2 | v3 worse |

MATH500 thinking length was unchanged; replies got longer. The one-round tick-16 drift returned without the cap: in
the reward, waiting to tick 16 costs $0.2 \cdot 16/41 \approx 0.08$, while an early reply forfeits about 1.2 (a
correct reply at tick 16 scores about 0.92, an early reply −0.3), so any
residual doubt that the input continues makes waiting the better bet. One-round instructions split into answers at
tick 0 (38%) or exactly tick 16 (47%).

## 5. Pause statistics

### 5.1 The alignment artefact

AMI word times are forced-aligned inside manually segmented speech. The aligner tiles the timeline: 76.7% of
within-turn sentence-boundary gaps are exactly 0.000 s (41,048 boundaries, 171 meetings), and the sentence-final
word at a zero gap lasts 2.46 times its usual duration, so the silence sits inside the word. Transcribers split
segments at pauses of about 1 s or more; shorter pauses stayed inside a segment with zero length. Everything derived
from the short-pause region (the "one tick of silence filters out most continuations" result, the content-complete
tick $k^* = 1$) was an artefact. The long tail, set by the manual segmentation, was real.

### 5.2 Re-measurement from headset audio (vad2)

We re-measured the within-turn pauses on the individual headset audio of 40 meetings, sampled across meeting types
and sites. A smoothed energy detector (own channel, relative to the speaker's level, with a check against crosstalk)
and Silero VAD were run on the same windows, and the adopted distribution is their per-boundary mean. The
pre-registered validation passed at the margin: median |difference| against aligned word gaps at reliable
boundaries exactly 100 ms (criterion ≤ 100 ms), 62% within 150 ms (criterion ≥ 60%). Short-pause values carry that
uncertainty.

| within-turn pause ≥ k ticks | 1 | 2 | 3 | 5 | 8 | 16 | answer tick, content-complete | answer tick, not recognisable |
|---|---|---|---|---|---|---|---|---|
| aligned | 0.232 | 0.224 | 0.214 | 0.196 | 0.132 | 0.048 | 1 | 16 |
| vad2 | 0.789 | 0.653 | 0.518 | 0.317 | 0.161 | 0.049 | 5 | 16 |

Real sentence-boundary pauses are usually 200–800 ms (median about 340–400 ms). The content-complete answer tick
moves from 1 to 5 (1 s); the question-first tick and its silence-only bound (about 36% of items have a 16+ tick
pause inside the material) are unchanged.

### 5.3 Content vs pause, re-checked

Predicting turn ends at AMI dialogue-act boundaries (32 meetings with dialogue acts and audio): content beats pause
in every measure, but the margin depends on the measurement (AUC pause / content / both: 0.581 / 0.703 / 0.779 with
the aligned gaps on the same boundaries; 0.634 / 0.703 / 0.739 with both sides measured by VAD). The "content" model
here uses AMI's manual dialogue-act labels, end punctuation and length, not the words; it is a coarse proxy. In
meetings, a longer silence more often means the same speaker continues, because the next speaker usually takes the
floor quickly; that is the opposite of the assistant's situation, where the user's silence after the end continues
until the assistant replies. The quantity our models face is $P(\text{done} \mid \text{class}, \text{silent} \ge k)$,
which under vad2 reaches 0.8 at 5–8 ticks for question-like ends instead of 1 tick.

## 6. The main line under measured pauses (vad2)

### 6.1 Transfer of the earlier models

Models trained under the aligned distribution, evaluated under vad2 without retraining (livemind_tp, aligned →
vad2):

| model | general acc / preC | SQuAD acc / preC | qfirst acc / noR |
|---|---|---|---|
| c1di (SFT, answers at tick 1) | 32.3 / 48.7 → 12.3 / 78.0 | 42.3 / 35.6 → 32.0 / 51.8 | 12.0 / 52.7 → 14.7 / 52.3 |
| v3 RL, seed 0 | 48.3 / 23.7 → 46.3 / 27.7 | 39.9 / 41.9 → 27.7 / 61.3 | 23.7 / 5.7 → 22.7 / 7.0 |
| c12di RL (with C2) | 55.0 / 8.7 → 52.3 / 8.7 | 49.8 / 31.2 → 39.9 / 43.9 | 24.3 / 4.0 → 26.7 / 1.7 |

The SFT model, trained to answer one tick after a complete-looking sentence, collapses where real pauses inside
the input last longer than that. The RL models, which rely more on content, are much more robust, except on SQuAD.
Answered accuracy is unchanged; the losses are early replies and missed replies.

### 6.2 SFT under vad2

`sa_e_c1dv`: the c1di recipe with only the pause distribution changed (answer ticks 5 and 16). Against c1di, both
evaluated under vad2: GSM8K, MATH500, IFEval and ifeval1 within the gates; general accuracy 29 vs 12. T7 failed its
gate (−6 ; −13) through missed replies (noR 19% vs 9%).

The T7 miss had a specific cause. With a 5-tick wait, 213 of the 300 corrections arrive at or before the answer
tick, a case the training data almost never shows (in 99.6% of the correction traces the correction came after the
first answer).
The data also contained a deterministic shortcut: 197 traces think at the event round and never reply again. They
come from generator runs that produced a closed think and an empty reply, which the converter kept as "think, then
stay silent". A correction inside the wait triggered that pattern: the model thought through to the corrected
answer and then waited out the episode (74 ; 61% no reply when it thought at the correction round, 13 ; 13%
otherwise).

### 6.3 RL under vad2: the final model

`sa_c1dvrl_v3`: GRPO from `sa_e_c1dv` with reward v3, uncapped pauses from the same vad2 distribution as the
evaluation, one seed. Pre-registered expectations against its SFT start (livemind_tp ; default_p):

| item | SFT start | step 50 | final | expectation | result |
|---|---|---|---|---|---|
| qfirst noR | 50.7 ; 58.7 | 13.0 ; 15.7 | 8.7 ; 11.0 | ≤ 10 | met ; missed by 1.0 |
| qfirst acc_struct | 13.3 ; 13.0 | 23.0 ; 24.0 | 28.7 ; 22.7 | above SFT | met |
| qfirst preC | 12.7 ; 8.0 | 22.3 ; 20.7 | 24.0 ; 22.3 | ≤ 36.7 | met |
| GSM8K | 67.8 ; 68.2 | 67.5 ; 68.2 | 67.0 ; 66.8 | gate 1.4 | pass |
| T7 | 49.0 ; 45.3 | 54.7 ; 52.3 | 53.0 ; 52.3 | gate 4.2 | pass |
| MATH500 | 69.8 ; 69.6 | 72.4 ; 71.8 | 65.8 ; 64.8 | gate 3.5 | **fail** |
| IFEval | 53.2 ; 53.6 | 56.4 ; 56.7 | 56.9 ; 57.3 | gate 3.8 | pass |
| ifeval1 | 54.7 ; 54.2 | 55.8 ; 54.3 | 59.1 ; 53.4 | gate 4 | pass |
| ifeval1, first reply at 16+ | 10.4 ; 12.6 | 28.7 ; 30.3 | 43.6 ; 39.9 | reported | drift returns |
| general acc / preC | 29.3 / 57.0 ; 29.0 / 55.3 | 39.0 / 37.0 ; 38.7 / 40.3 | 49.0 / 18.7 ; 51.3 / 17.7 | – | – |
| SQuAD acc / preC | 41.1 / 40.3 ; 37.2 / 39.1 | 39.1 / 49.4 ; 39.5 / 47.4 | 35.2 / 47.4 ; 36.8 / 47.8 | – | worse |
| T7 noR, correction ≤ 5 ticks | 23.9 ; 24.4 | 8.9 ; 9.4 | 9.4 ; 10.3 | – | – |

- RL removed most of the in-wait T7 silence on its own: the environment contains early corrections, the SFT model
  already replied in 76% of them, and the reward separates replying from silence. RL can learn behaviour the SFT
  data lacked when all three conditions hold; it did not find a later answer tick for question-first input because
  the cold start almost never sampled one and the reward difference was small.
- The tick-16 drift spread to math in the second half of RL (replies at 16+ ticks 24–26%, MATH500 no reply 17–18%),
  and answered MATH500 accuracy also fell (81.6 ; 80.4 vs 86.4 ; 83.8).

## 7. Pitfalls we hit

Each of these changed results qualitatively before it was found.

| pitfall | where | symptom | detection | fix |
|---|---|---|---|---|
| empty think marks the last sentence | SFT renderer | question-first inputs never answered | a control cell that should have succeeded failed; per-round think statistics | keep the think at the input round |
| capped pauses in RL | RL environment | tick-16 rule; early replies 8% in training, 28% in evaluation | rollout vs evaluation split of preC by pause length | render RL pauses exactly as in evaluation; audit RL vs evaluation episodes |
| zero-length pauses from forced alignment | pause statistics | 77% of sentence boundaries without any pause | raw gap histogram; word durations at zero gaps | re-measure from audio |
| random answer delays | SFT data | greedy never answers; sampling answers at wrong times | per-tick hazard of the training targets | deterministic answer ticks (section 4.2) |
| empty generator replies | data conversion | "think, then stay silent" as a learned rule | event-type split of missed replies | reject think-only tails after an event |
| LoRA merged into bf16 | evaluation | LoRA looked like it under-learned timing | equivalence check: merged vs unmerged evaluation | evaluate adapters unmerged (26–44% of the update was lost in rounding) |
| unbounded token-count latency | reward | shorter reasoning, MATH500 −5 to −9 | think-length and per-level accuracy split | bounded, time-based penalty (v3) |
| 2,048-token round cap on MATH500 | evaluation | −14 on MATH500 | truncation counts | 4,096 cap |

Two general lessons. First, any timing quantity that the simulator controls but the deployment does not
(segmentation, pause caps, where thinking appears) can become a shortcut; audit the per-tick target distribution
of the training data and compare training rollouts with evaluation episodes, split by the quantity in question.
Second, greedy decoding makes a calibrated but uncertain policy look broken (it never answers); check the sampled
policy and the per-tick probabilities before concluding that a model cannot learn a behaviour.

**LoRA.** With LoRA on all linear layers (rank 16 or 64), learning rate 1e-4 under-learned the timing (question-first
noR 42–53% vs 31–33% for full fine-tuning) while answered accuracy stayed at full-fine-tuning level; at 3e-4 rank 64
came close (noR 33–34%, three single-prompt misses against the pre-registered tolerance). The learning rate mattered
more than the rank. The vLLM bf16 path and the training forward pass differ by about 0.02–0.03 in mean probability at
the decision boundary for every model, a shared shift that does not favour any cell.

## 8. Limitations

- **Untimed compute.** The user waits while the model thinks, so latency is measured only after the user stops, and
  thinking during the input is free. Replaying the final model's evaluation against a clock (2.5 words/s speech,
  serial generation, prefill ignored):

  | time from the user's end to the answer, median / p90 (s) | 30 tok/s | 50 tok/s | 100 tok/s |
  |---|---|---|---|
  | GSM8K | 15.6 / 41 | 5.5 / 21 | 1.9 / 6.5 |
  | MATH500 | 40.6 / 138 | 22.8 / 83 | 10.2 / 41 |
  | general | 16.1 / 37 | 7.0 / 20 | 2.2 / 7.4 |
  | question-first | 7.4 / 54 | 3.9 / 9.5 | 1.9 / 3.0 |

  At 30 tokens/s, 52–93% of rounds (by set) cannot finish their thinking, including the backlog of earlier rounds,
  before the next sentence arrives. The results here
  are an upper bound for a model that thinks infinitely fast, and the input segmentation (one sentence per round)
  decides where thinking can happen.
- **Seeds.** Most cells are single-seed; the RL arm comparisons in sections 4.4 and 4.5 have two seeds per arm, the
  final model one.
- **Pause statistics.** vad2 passed its validation at the margin; it comes from English meeting speech, which may
  not match dictation or typing.
- **Tasks.** Most data is derived from GSM8K, Dolly and three QA datasets; one model size (1.7B); evaluation is
  greedy.
- **Unresolved behaviour.** One-round instructions answered 3.2 s late in 40–44% of cases; SQuAD early replies
  47%; MATH500 −4 to −5 after RL under vad2.
- **Superseded cells.** Some Stage A–B cells (format-only and full-view data levels, timing instructions) are
  reported from our records; their code, weights and some of their inputs are not part of this release.

## 9. Next

The next experiment moves to a time-constrained setting: user input arrives on its own clock and does not wait; the
model writes at most a fixed number of tokens per tick (a deployment speed, mixed during training); new input can
arrive in the middle of a thought. The cold-start data will be generated by running the base model inside the
simulated clock rather than placed offline.

## Appendix: run names

| name in this report | run id in reproduce.md | what |
|---|---|---|
| `L2s-tx4wx` | `sa_e_l2stx4wx` | Stage A cold start (end mark) |
| `b2p` | `sa_e_b2p` | Stage B pause SFT (tx4wx traces rendered with pauses) |
| `B3b` | `sa_b3b`, `sa_b3b_s1` | Stage B GRPO from b2p, reward v2 |
| `c1bi` | `sa_e_c1bi` | Stage C SFT with the renderer leak fixed, random answer delays |
| `c12bi` | (mix only) | the same data with C2; the input of the c12di build |
| `c1di`, `c12di` | `sa_e_c1di`, `sa_e_c12di` | Stage C SFT with deterministic answer ticks, without / with C2 data (aligned pmf) |
| capped / uncapped v2 RL | `sa_c1dirl`, `sa_c1dirlu` (+ `_s1`) | GRPO from c1di, reward v2, capped / uncapped RL pauses |
| C2 RL | `sa_c12dirl` | GRPO from c12di, reward v2, capped (post hoc) |
| v3 RL | `sa_c1dirlu_v3` (+ `_s1`) | GRPO from c1di, reward v3, uncapped |
| SFT under vad2 | `sa_e_c1dv` | Stage C SFT under vad2 |
| final model | `sa_c1dvrl_v3` | GRPO from sa_e_c1dv, reward v3, vad2 |
