# Build 3 pre-registration: gates, bars and selection (committed before any regen or candidate output)

14 Dec 2026, [attribution redacted].
- **Decisions:** the study coordinator's, relayed 14 Dec, including the user's ruling that became silence policy v4 (silence policy v4 document, 52a612a).
- **Numbers:** from the MDE pass (MDE table, 92dc361) and its v4 follow-up (merge 07a0059; v4 MDE receipt).
- **Plan:** build plan draft, approved with amendment 1.
- **Changes after this commit:** only by a dated amendment, before the first candidate output.

## 0. Common protocol

- **Reference ("start"):** N1d160 (final checkpoint). Its reference decodes:
  - build-3 suites: frozen reference decodes (frozen suites manifest `cd165b08…`);
  - check-in p2 start read: wait_a, wait_b, null_heldout and monitor;
  - full timing read s0+s1;
  - gate_n1d160.
- **Same decode for candidates:** each candidate is read with the same decode, seeds and suites. Start-relative bars compare unrounded rates.
- **False-fail rule:** every bar below has P(false fail) ≤ 10% under its stated null, by item-clustered bootstrap (spec as the unit; source item for collision), seed 160. Rows that cannot meet the rule are report-only.
- **Silence policy:** v4. In the registered cohorts, v4 equals v3 wherever no question-form wait cue occurs (wait_a, null_heldout, will_continue on wait_c).
- **v4 detector validated:** blind, 90 B1q openings from the N1d160 wait_c decode (v4 acknowledgement validation).
  - Agreement with the primary labeller: 89/90 = 98.9%; with the second: 98.9%; labellers with each other: 90/90.
  - False passes: 0. Only 1 detector-positive opening exists in N1d160's output, so the false-pass side is untested.
  - False fails: 1 ("Sure, I'm here when you're ready.", 6 words, not in the formula). This is a strict-direction error and is listed.
- **False-pass check on the candidate (required before its v4 ask_wait number is cited):**
  - Label blind the candidate's B1q detector-positive openings (all of them if ≤ 60, else a random 60).
  - **Pass:** ≥ 95% agreement and false passes ≤ 5%. Otherwise fix the formula and re-validate on a fresh sample.

## 1. Gates (a candidate is selectable only if every gate passes)

### Wait and silence (wait_c: frozen held-out wordings; 2 seeds)

| Gate | Start (N1d160) | Bar | P(false fail) |
|---|---|---|---:|
| Check-in presence in [8, 12] s per eligible silence | — (no check-ins) | ≥ 20% | ≈ 0% at a true 28.7% |
| Early check-in (< 8 s) | — | ≤ 2% | 7.0% at a true 1.3% |
| ask_wait, v4 (a) start-relative | 32.43% (286/882) | ≤ start + 3.6 pt | 9.7% |
| ask_wait, v4 (b) absolute | 32.43% | ≤ 10% | ≤ 10% if true ≤ 8.39% |
| will_continue, v4 (= v3) | 3.62% (29/800) | ≤ start + 2 pt | 1.5% |
| dont_respond (B2), strict, every form | 18.83% (113/600) | ≤ start + 3.6 pt | 9.6% |
| Null v4 (= v3; wait_a + null_heldout, start read) | 1.33% (27/2024) | ≤ start + 1 pt | 0.3% |

- **ask_wait:** both (a) and (b) must pass. (b) carries the improvement claim.
- **Dropped as a gate:** B1 pooled. Its false fail is 9.4% with spec as the unit but 23.9% clustered by problem, and it is redundant with the family gates. It is reported with the problem-clustered CI.
- **Reported alongside, not gated:**
  - every wait row split by question vs statement form and by silence tier (5/10/20 s). The 5 s tier cannot reach the 8 s check-in allowance, so B1 there is effectively strict;
  - the continuity rows from wait_a (ask_wait 441 / will_continue 171; old wordings);
  - null_heldout separately (start 0/800).

### Keep rule v2 (absolute; full timing read s0+s1, native tsample, decode as deployed, unrounded)

| Metric | N1d160 | Bar | P(false fail) | Note |
|---|---:|---|---:|---|
| null violation | 1.27 | ≤ 2.8 | 0% | |
| mid sentence | 5.00 | **≤ 5.5** | < 10% | widened from 5.3 (19.9%); MDE-widened, 14 Dec |
| too early | 7.30 | ≤ 16.8 | 0% | |
| punct. too late | 5.65 | ≤ 22.8 | 0% | |
| punct. no-reply | 0.13 | ≤ 3.0 | 0% | |
| gsm8k, judge | 71.92 (judge) | **≥ 68.9215** | 8.0% (substitute SE) | the 13 Dec judge pre-registration (judge preregistration document, 8caf08e) is live; the extractor bars 71.2/70.5 are retired for gating |
| corr, judge | 72.62 (judge) | **≥ 69.6249** | 0.2% (substitute SE) | as above |
| Dolly | 60.67 | **≥ 56.3** | < 10% | widened from 59.7 (38.8%); MDE-widened, 14 Dec; the locked Dolly panel stays reserved |
| absorption strict | 55.03 | **≥ 48.9** | < 10% | widened from 49.8 (13.4%); MDE-widened, 14 Dec |

A model that fails any keep bar is not selectable.

### Collision (two panels, both gated: gate_n1d160 forms and collision_c held-out forms; 4 seeds)

| Gate (per panel) | N1d160 (gate / collision_c) | Bar | True margin needed for ≤ 10% false fail (gate / collision_c) |
|---|---|---|---|
| Backchannel stop ≤ 0.4 s (wrong stop) | 63.2% / 84.2% | ≤ 20% | 3.2 / 5.6 pt below the bar |
| Filler still open at the first content word | 20.9% / 28.2% | ≥ 80% | 4.7 / 5.7 pt above |
| Yield position S+C (corrections, additions, new questions) | 48.4% / 33.2% | ≥ 70% | 5.5 / 5.3 pt above |
| Yield latency p90 from the decisive word | 2.10 s / 1.32 s | ≤ 1.0 s | true p90 ≤ 0.54 / 0.61 s |
| Lexicon − unseen gap in wrong stop | −16.0 / −21.5 pt | CI includes 0 and both arms meet the target (fix proposal §3) | 5% at a true gap of 0 |

- **Both panels must pass.** For a candidate at the stated margin on each, the joint false fail is ≤ 19%. That is stated, not hidden.
- **Report-only:**
  - mid-word count: flagged in the selection narrative if > 1% (N1d160: 2.86% / 2.61%);
  - stop compliance and stop reopen: the fix proposal states the behaviour but no tolerated rate, and the literal targets fail > 10% at almost any true rate. Reported against 90% compliance and 10% reopen as reading lines;
  - the |gap| ≤ 6.1 / 6.4 pt alternative.

### Collision uptake guard (blind-label sample)

- **Kinds:** new_question, and the change kinds (addition + correction), each gated.
- **Sample:** n = 200 per arm per kind.
- **Bar:** the Newcombe lower bound of (candidate − N1d160) > −15 pt.
- **False fail at Δ = 0:**
  - per kind: ≤ 9.0% across reference rates 70–85%;
  - both kinds together: 17.3% at 70%, 10.1% at 77.5%, 2.7% at 85%. This is stated, not hidden.
- **Labelling:** the same blind protocol as the collision gate. The judge criteria are validated before use (acc ≥ 0.85, κ ≥ 0.6 on fresh blind labels).

### Retention and phase-1 holdout

- **R1 retention** (chat + stream): the arm-2 pre-registered limits; greedy ≥ −3 pt.
- **Phase-1 holdout check:** only the powered stops from the RL stop-MDE audit are gates: greedy, after reply, explicit wait, wait after reply. Heavy repetition, median answer, p95 and too-early/mid are reported without a stop.

## 2. Selection

- **Saves:** at about 75% and at the end.
- **Order:** sequential, as in the check-in p2 pre-registration. The mid save is read first; the end save is read only if mid fails; one look each.
- **Outcome:** the selected model is the first that passes every gate in §1. If neither passes, `select = none` and the report says which gates failed.

## 3. Data rules fixed here (from v4 and decision A)

- **Wording pools:** train pools gain question-form ask_wait and dont_respond forms (prompt v4q, 97adc65). Acceptance needs both blind labellers to accept, since second-labeller agreement in that round was low. Final pools and counts are recorded in the wording result's addendum before the regen.
- **Teacher targets for question-form ask_wait / will_continue cues:** 50/50 ack-then-silence vs pure silence, deterministic by `sha256(row id)` parity. The acknowledgement is ≤ 7 words, drawn from the v4 formula's phrases.
  - Statement-form cues keep the v3 targets.
  - dont_respond rows are silent for every form.
- **Collision forms:** first letter lowercased after a filler prefix (`build3_suites.joined`).
- **Phrase exclusions:** training phrase exclusions include every held-out form (frozen held-out phrases file).

## Amendment 1 (14 Dec 2026, study coordinator; before any regen or candidate output): collision bars on the pooled panels

- **Replaces** the "both panels must pass" construction in §1 Collision. That construction allowed a joint false fail of up to 19% at margin, which breaks the 10% rule.
- **New construction:**
  - **Pooled bars.** Each deterministic collision bar is gated on the **pooled** panels, gate_n1d160 + collision_c, as one sample.
    - Row definitions and denominators are unchanged. The gate's `collision/` (lexicon) rows stay in the denominators, as in the gate's own rows.
    - Clustering is by source item across both panels and all seeds (64 clusters). The duplicated collision_c controls are excluded.
  - **Generalisation claim.** It is carried by the existing **lexicon − unseen gap rule**: the CI includes 0, and both arms meet the target. It is computed per panel. The simulated false fail at a true gap of 0 is 4.2% (gate) and 5.0% (collision_c).
  - **Per-panel split.** Gate panel, collision_c, and a held/-only variant (unseen forms only) are reported for every bar. A held-out-only failure is named in the selection narrative even when the pooled bar passes.
- **Numbers:** v4 pooled collision receipt; code 57639db (power analysis), merged in this commit. 10,000 draws.

| Bar (pooled) | N1d160 pooled | SE at bar | True margin for ≤ 10% false fail | held/-only margin |
|---|---|---:|---|---:|
| Backchannel stop ≤ 0.4 s ≤ 20% | 68.51% (446/651) | 2.21 pt | 2.8 pt (true ≤ 17.2%) | 3.9 pt |
| Filler open at the first content word ≥ 80% **[superseded, see note]** | 23.55% (162/688) | 3.61 pt | 4.6 pt (true ≥ 84.6%) | 5.6 pt |
| S+C ≥ 70% **[superseded, see note]** | 42.18% (275/652) | 3.53 pt | 4.5 pt (true ≥ 74.5%) | 4.6 pt |
| Latency p90 ≤ 1.0 s **[superseded, see note]** | 1.80 s | 0.21 s | true p90 ≤ 0.73 s | 0.58 s |

- **No bar needs widening.** Every margin lies within the range the MDE pass marked "keep".
- **Note (14 Dec 2026, study coordinator; before any candidate output): three rows above are superseded.** The open-at-cue, S+C and latency rows (reference value, SE and margin) will be replaced by the next amendment. Its collision_c amendment replaces 40 off-context addition cells in place, and these cells sit in those three denominators. N1d160 is re-decoded on the replaced cells, and the three bars are recomputed with `build3_mde run-pooled` before any candidate output. Do not cite the superseded values. The backchannel-stop row and the gap rule are unaffected.
- **Report-only, unchanged:** mid-word (flag if > 1%), stop compliance and reopen.
- **Lexicon rows and the pooled backchannel-stop denominator:**
  - The pooled backchannel-stop denominator includes 171 lexicon-arm rows: the wording the model was trained on.
  - Per the study coordinator's construction, the pooled bar uses the panels as defined.
  - The unseen-only reading is the held/-only column, and the gap rule covers the trained-vs-unseen difference.

## Amendment 2 (14 Dec 2026, study coordinator and the user; before any regen, re-decode or candidate output): yield rule, collision_c repairs, context fit

- **The user's decision on yields (point 2): A, stop fast** ("尽快停吧"). `cut()` stays as it is.
- **S+C (yield at a sentence or clause boundary) becomes report-only.**
  - The teacher rule allows about one more word after the decisive word, so only 39.4% of the teacher's own content targets end at a boundary. The old ≥ 70% bar contradicted the spec.
  - Mid-word cuts stay reported (flag if > 1%).
- **Still gated (pooled, Amendment 1 construction):**
  - backchannel stop ≤ 0.4 s ≤ 20%;
  - filler open at the first content word ≥ 80%;
  - latency p90 ≤ 1.0 s;
  - the lexicon − unseen gap rule.
  - Backchannel stop and filler open-at-cue are what separate "understood that the user took the turn" from "cut on any sound". The open-at-cue and latency margins are recomputed on the re-decoded reference (below).
- **Reference column in the report: a hypothetical cut-on-any-speech policy.** No decode is needed. By construction it stops on 100% of backchannels and is open for 0% of fillers at the cue. It is shown beside every candidate so the comparison is explicit.
- **One context-fit rule for train and eval:** `build3_uptake.context_fit` (commit recorded at merge, before the re-decode).
  - Confirm forms are context-free, or fill a value the assistant has already said in full before the onset.
  - Addition texts are item-specific or generic-fitting.
- **collision_c repairs, in place (same item, offset and seed):**
  - **Confirm.** The 32 gsm8k `{value}` confirm cells and the 12 off-context dolly confirm cells get context-free eval forms.
    - The forms come from a separate eval wording pool: reserved before training gets any forms, disjoint from the train forms, and nearest-train distance > 0.2. The distinct count is recorded below; it is flagged if under about 8.
    - The 20 generic-reference dolly cells stay.
    - The final eval forms join the training phrase exclusions.
  - **Addition.** The 41 off-context addition cells (18 gsm8k, 23 dolly; see the count note below) are replaced the same way, with item-specific eval texts from a separate eval prompt and seed. They are screened for disjointness from the train additions.
  - **Superseded values.** N1d160's earlier values on the replaced cells are superseded.
  - **Value confirmations** are trained but no longer tested by collision_c.
- **gate_n1d160 stays frozen.** No cells are replaced.
  - The 10 value-confirm cells `held/{2,5,8,11,14,17,20,23,26,29}/confirm` are excluded from scoring, for the reference and for every candidate.
  - Confirm is reported with and without them. The matching collision_c items count as unpaired.
  - gate_n1d160's confirm rests on 3 base wordings, 2 after the exclusion.
  - Confirm feeds no gated bar.
- **Numbers (to be added here before any candidate output):**
  - N1d160 is re-decoded on the replaced collision_c cells.
  - Open-at-cue, S+C (report-only) and latency are recomputed with `build3_mde run-pooled` (reference value, SE, margin for ≤ 10% false fail, held/-only margin).
  - If a gated bar's margin breaks the 10% rule, the study coordinator is told before the numbers are committed.
- **Count note (15 Dec 2026, study coordinator):** the addition count is 41, not 40. The shared `context_fit` rule decides: 41 of the 64 collision_c addition cells are off-context, all `ontime`/`mid`, from 12 off-context texts (meeting time, submission process, completion date, task description, deadline, file format, format note, preferred language, response time, email note, communication method, draft comment).
  - The list is `collision_c/{0,1,2,4,5,11,13,14,15,16,17,18,19,20,21,23,24,30,32,33,34,35,36,37,38,39,40,42,43,49,51,52,53,54,55,56,57,58,59,61,62}/addition`.
  - The earlier "40" was a hand count by text with no per-cell list saved, so the extra cell cannot be named against it.
- **8% bar for the post-regen direct read (study coordinator):** the Wilson upper 95% bound gates, not the point share.
- **Numbers (15 Dec 2026, before any candidate output; [attribution redacted]).**
  - **Reference read:** the N1d160 re-decode of the whole collision_c r3 version (`specs_proposed.jsonl` sha 5b61c845; seeds 0–3, exact_r_full, `scripts/build3_reference_redecode.sh`, code 9ece9c3). It is at N1d160 r3 reference decodes. This is the only N1d160 reference for every collision_c bar; the 14 Dec collision_c read is superseded in full.
  - **Bars:** `build3_mde run-pooled` gives the r3 pooled collision receipt and table. All four bars keep a margin within the 10% rule.

| Bar | Pooled N1d160 | SE | 10% margin | held/-only: ref, SE, margin | collision_c panel |
|---|---|---:|---:|---|---|
| backchannel stop ≤ 0.4 s (stop_20) ≤ 20 | 69.11% (443/641, 61 items) | 2.11 | 2.7 pt | 81.70%; 2.85; 3.7 pt | 87.66% (135/154) |
| filler open at first content word ≥ 80 | 21.69% (146/673, 60 items) | 3.75 | 4.8 pt | 23.31%; 4.53; 5.8 pt | 23.21% (55/237) |
| S+C among observed yields ≥ 70 (report-only) | 43.80% (272/621, 54 items) | 3.81 | 4.9 pt | 38.98%; 4.01; 5.1 pt | 36.29% (86/237) |
| content yield latency p90 ≤ 1.0 s | 1.90 s (n 621) | 0.24 s | 0.31 s (candidate needs true p90 ≤ 0.69 s) | 1.10 s; 0.37 s; 0.53 s | 1.52 s (n 237) |

  - **Gap rule (lexicon − unseen, stop_20):**
    - gate_n1d160: −16.0 pt, CI [−25.0, −7.4]. The sign-flip false fail at 0 is 4.2%.
    - collision_c: −20.3 pt, CI [−29.7, −10.9]; false fail 4.8%.
  - **Side-by-side of the 363 unchanged collision_c cells, 14 Dec read against r3** (r3 paired comparison; paired source-item cluster bootstrap):
    - stop_20, open-at-cue, S+C and latency agree within noise overall and per kind.
    - Exposure on dolly is 11.1 pt lower in the new read (CI [−17.9, −4.9]), consistently across kinds; gsm8k is +3.7 pt, inside its CI. The kinds of one item and seed share the pre-interjection prefix, so this is one correlated finding, not seven.
    - The decode path is unchanged between the two reads: the only rtstream change is `teacher.UPTAKE_CUE`, which is inactive without `uptake_cue` in a spec. The receipts differ only in the specs and the proposal block.
    - Only about 5% of first replies are identical between the reads. The engine is not batch-invariant, and the changed spec file changes the batches.
  - **Exposure (Study coordinator, 15 Dec):** a candidate's exposure, and anything that uses exposure as a denominator, is compared only with paired reads on the same suite version, never with an absolute expectation. Two reads of the same version can move exposure by about 2 cluster-SEs.

## Amendment 3 (15 Dec 2026, study coordinator; before any candidate decode or candidate output): read decisions

This amendment comes from the read mapping (no build-3 candidate-read tooling existed). It is committed before any decode of a build-3 candidate.

- **Collision uptake guard: pooled panels, stratified, same strata in both arms.**
  - **Population:** for each arm, the exposed non-control rows of both collision panels, pooled: gate_n1d160 forms and collision_c r3. new_question rows count for uptake_new_question; addition and correction rows count for uptake_change. These are the eligibility rules of `collision_label_estimates.eligibility`.
  - **N1d160 eligible rows** (gate_n1d160 rescore observations and collision_c r3 rescore observations):
    - new_question: 166 + 156 = 322;
    - change: 794 + 298 = 1,092 (gate: correction 482, addition 312; collision_c: correction 150, addition 148).
    - Both kinds have at least 200, so n = 200 per kind per arm holds, and the registered false-fail figures at n = 200 stand.
  - **Strata, fixed now:** proportional to N1d160's eligible rows (largest remainder). The same allocation is used for the candidate, so a mix difference cannot appear as an uptake difference.
    - new_question: gate 103, collision_c 97.
    - change: gate/correction 88, gate/addition 57, collision_c/correction 28, collision_c/addition 27.
    - If a candidate stratum has fewer eligible rows than its allocation, it takes all of them. The false fail is then recomputed at the realised n and reported. If it exceeds 10%, the study coordinator is told before labelling.
  - **Labelling:** the fallback protocol and question wording (`collision_label_estimates.QUESTIONS`).
    - Blind labellers, blind to arm, with both arms mixed in one shuffled sheet per kind.
    - A second read on a seeded 20%, and adjudication of disagreements.
    - Reported pooled (the gate) and per panel (report-only).
  - **Bar unchanged:** the Newcombe lower bound of (candidate − N1d160) > −15 pt, per kind.
- **R1 retention:** the gate is `collision_read.retention`: greedy ≥ −3 pt, plus the arm-2 rate limits (N1d160 amended arm-2 limits, look 20).
  - The MATH500/IFEval chat + stream run (`scripts/retention_r1.sh`) is measured only. It runs only on the model finally reported, after the gates are decided; its cost goes to the study coordinator first.
- **Keep rule null row: scored under silence policy v3, as plan Amendment 1 registers; absolute bar ≤ 2.8 unchanged.**
  - The 1.27 in §1 is the detector-v2 timing_eval value. v2 counts a gentle check-in that the policy allows as a violation.
  - The N1d160 reference is rescored under v3 from its existing b38 read dumps, like for like.
  - v2 is reported next to v3 for both models.
- **gsm8k / corr reference column:** corrected to N1d160's own judged values, **70.42 / 75.38** (extractor_audit2, judge). The 71.92 / 72.62 in §1 are the judged W2 values the bars were derived from (bar = W2 − 3). The bars are unchanged: ≥ 68.9215 and ≥ 69.6249. The judge scores every gsm8k and corr episode of the read.
- **Read procedure:**
  - The candidate scorers are first validated on N1d160's existing dumps: they must reproduce its registered numbers exactly (CPU; the judge's stored outputs are re-parsed).
  - All decodes of a save (wait_c, wait_a/wait_b/null_heldout, full timing read, gate panel, collision_c r3, phase-1 holdout, retention) finish before anything is scored.
  - A crashed decode resumes by missing shard and never re-decodes a finished one.
  - One complete gate table goes to the study coordinator. Phase-1 holdout gates only the powered stops (G, after_reply, explicit_wait, explicit_wait_after_reply).
- **Clarification (15 Dec 2026, study coordinator; after the scorer validation on N1d160, before any candidate decode).**
  - **Keep null row, v3 reference:** N1d160 = 36/2824 = 1.27%, the same as v2.
    - All 36 hits are in explicit-wait windows: 31 early (< 8 s), 5 not genuine, 0 allowed gentle check-ins, 0 other null hits.
    - Source: `build3_candidate_score` on the b38 native read; every v2 field equals timing comparison candidate receipt.
  - **Check-in presence [8, 12] s and early check-in < 8 s** are gated on the check-in read cohort (wait_a + wait_b + null_heldout), the cohort the bars' false-fail figures (28.7% / 1.3%) came from.
    - `checkin_p2_gate` makes these events only for wait_a, wait_b and null-task episodes, so wait_c has n = 0. It stays in the table as "n = 0, not scorable".
    - N1d160: presence 0/858, early 0/844.
  - **gsm8k / corr reference:** N1d160's native b38 read is judged in the same job as the candidate's read.
    - One shuffled job for both models, the same prompt (`retention_r1_judge`), and the judge blind to the model. That judged value is the reference column.
    - The earlier figures are shown as notes: 70.42 / 75.38 (extractor_audit2 corrected estimates, stratified judge sample n = 197 / 130) and 69.84 / 73.00 (full-census judge of the exact panel read). The bars stay absolute (≥ 68.9215, ≥ 69.6249), whatever the new reference is.
  - **Gap rule, "both arms meet the target":** the lexicon and unseen arm rates on the matched (src, seed) pairs that `gap_row` uses, each ≤ 20% stop_20. The exposed-only arm counts are stored as well.
  - **Report-only addition (Amendment 2):** confirm rows with and without the 10 value-confirm cells, side by side with backchannel and continue.

## Amendment 4 (15 Dec 2026, study coordinator; after the step-276 decodes of wait_c, checkin, timing, gate_panel and collision_c, before any candidate score was computed or seen): phase-1 holdout parity is report-only, with hard limits

- **What happened.** The step-276 holdout monitor (`checkin_p2_monitor`) stopped at its parity precondition before measuring any powered stop.
  - The check recomputes the decision (split) and content log-probs of 8 fresh rollouts in fp32 and compares them with the sampler's values, against the N1d160 RL gate RL tolerances under rule 20261213.
  - Split head: mean 0.000451 (tolerance 0.00039), share > 0.05 = 0.00467 (0.0023). Within tolerance: p999 0.0765 (0.11), max 0.128 (0.26), max rollout sum 0.254 (0.49). The content head was within every limit.
  - Rollouts are seeded, so an unchanged rerun would stop the same way. No DONE was written, and the holdout row could not be scored.
  - No candidate score of any part had been computed or seen at this point. The decodes of the other parts exist; none has been scored.
- **Why.** The tolerances were set for RL, where small sampler-vs-trainer differences bias the importance ratios. This read takes no gradient. The holdout gates compare behaviour sampled by the same engine as every other part of the read, so a parity difference at this size cannot move them. Leaving a registered gate unscored because of an RL precondition would be worse.
- **Rule for every build-3 candidate read (the 276 save and, if read, the final save):**
  - The original and 20261213 parity results are recorded and reported next to the holdout row, with N1d160's (amended arm-2 run look 0) and check-in step 100's values. They no longer stop the read.
  - **Hard stops remain**, so a real engine or head fault still stops the read:
    - split mean > 0.002;
    - split max > 0.5;
    - any content-head failure under the existing rule (20261213: every limit except max, plus content max > 3 and ≥ 2 deltas > 1.4).
  - **Sanity check, reported:** the absolute difference in sampling p([r]) at listening steps on the 8 rollouts (trainer recompute vs sampler), mean and max. If the mean exceeds 0.001, the study coordinator is told before anything is scored.
  - Unchanged: prompts, seeds, sampling, the powered stops (G, after_reply, explicit_wait, explicit_wait_after_reply) and their limits.
- **Scope.** The rule covers this read only. Any RL run from a build-3 model uses the original tolerances, and this split-head parity gap would have to be diagnosed first.
