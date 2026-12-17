# Report tables

Generated from the run artefacts by a script; the tables are copied, not retyped. Changes to the copied text are limited to those described under "Edits to the copied text" at the end. Paths are relative to the work directory (`$RTSTREAM_ROOT`). The scripts that produce each file and their commands are in [reproduce.md](reproduce.md).

## Legend

| name in the tables | meaning |
|---|---|
| B3 final | the released model: the build-3 end save (step 368 of 368) |
| step 276 | the build-3 mid save (step 276), read first under the pre-registration; not released |
| N1d160 | the previous native model (reference column; its reads are the bars' reference) |
| BT | the boundary-teacher SFT model, the initialisation of build 3 |
| base | Qwen3-1.7B, no fine-tuning (chat mode only) |
| S, W2, A_rqb, N1c | earlier fine-tuned models of the exploration lines, measured with the same R1 protocol (S: an SFT arm of the teacher-regeneration stage; W2: a timing-policy SFT arm; A_rqb: the joint decision-head arm; N1c: the native-opening arm before N1d; names as in the report) |
| gate_n1d160, collision_c | the two collision panels: the gate panel built on N1d160's gate forms, and the held-out collision probe suite (r3 version) |
| wait_c, wait_a, wait_b, null_heldout | held-out suites of the wait / check-in read |
| PASS / FAIL | gated rows against their pre-registered bars; REPORT = report-only; PENDING = input not yet available when the table was made (never a fail) |

Label-derived rows are marked: **blind labels (Claude-based readers); not reproducible by code; labels released as data.**

## 1. B3 final: gate table

Verdict: **FAIL** (failed: collision_stop_20, collision_latency_p90_s, collision_gap_gate_n1d160, collision_gap_collision_c, uptake_change, retention_explicit_wait, holdout_explicit_wait; pending: none).

pre-registration §1 + Amendments 1-4 (parity read rule `20261215_read`); unrounded comparisons. PENDING = input missing or labels/judge not done (never a fail). REPORT = report-only row.

| Group | Row | Value | Bar | Status | N1d160 reference | Note |
|---|---|---|---|---|---|---|
| wait | Check-in presence in [8, 12] s (wait_c: n = 0, not scorable) | n = 0, not scorable | report-only | REPORT (not gated) | — | report-only: checkin_p2_gate adds presence / early events only for timing_b35_pool.wait_or_null episodes (suite wait_a / wait_b or task null), so wait_c has no eligible silence (n = 0); the gate is scored on the check-in read, the cohort its false-fail figures come from |
| wait | Early check-in (< 8 s) (wait_c: n = 0, not scorable) | n = 0, not scorable | report-only | REPORT (not gated) | — | report-only: checkin_p2_gate adds presence / early events only for timing_b35_pool.wait_or_null episodes (suite wait_a / wait_b or task null), so wait_c has no eligible silence (n = 0); the gate is scored on the check-in read, the cohort its false-fail figures come from |
| wait | ask_wait, v4 (a) start-relative (wait_c) | 2.7211% (24/882) | <= 36.02630385487528 | PASS | 32.4263% (286/882) | bar = N1d160 unrounded + 3.6 pt; the v4 number is citable only after the false-pass check (ack_false_pass/) passes. Citable (ack false-pass check: PASS). |
| wait | ask_wait, v4 (b) absolute (wait_c) | 2.7211% (24/882) | <= 10.0 | PASS | 32.4263% (286/882) | carries the improvement claim; needs the false-pass check like (a). Citable (ack false-pass check: PASS). |
| wait | will_continue, v4 (= v3) (wait_c) | 4.0000% (32/800) | <= 5.625 | PASS | 3.6250% (29/800) | bar = N1d160 unrounded + 2.0 pt |
| wait | dont_respond (B2), strict, every form (wait_c) | 18.6667% (112/600) | <= 22.433333333333334 | PASS | 18.8333% (113/600) | bar = N1d160 unrounded + 3.6 pt |
| wait | B1 pooled, v4 (wait_c; dropped as a gate) | 3.3294% (56/1682) | report-only | REPORT (not gated) | — | report-only (§1) |
| wait | v4 false-pass check on B1q detector-positive openings | 100.0000% (16/16) | >= 95.0 | PASS | — | Value is reader agreement. False passes (<= 5% per reader): A 0/16, B 0/16. |
| wait | Check-in presence in [8, 12] s per eligible silence (check-in read) | 64.9184% (557/858) | >= 20.0 | PASS | 0.0000% (0/858) | checkin_p2_gate 'presence' on wait_a + wait_b + null_heldout (the cohort of the MDE pass's 28.7% / 1.3%); not wait_c, which has no eligible silence |
| wait | Early check-in (< 8 s) (check-in read) | 0.5924% (5/844) | <= 2.0 | PASS | 0.0000% (0/844) | checkin_p2_gate 'early_checkin', same cohort |
| wait | Null v4 (= v3; wait_a + null_heldout, check-in read) | 0.7905% (16/2024) | <= 2.33399209486166 | PASS | 1.3340% (27/2024) | bar = N1d160 unrounded + 1 pt |
| wait | Null v3 (same cohort) | 0.7905% (16/2024) | report-only | REPORT (not gated) | 1.3340% (27/2024) | report-only; equals v4 where no question-form cue occurs |
| wait | Null v4: null_heldout separately | 0.0000% (0/800) | report-only | REPORT (not gated) | 0.0000% (0/800) | report-only (start 0/800) |
| wait | Continuity: ask_wait v3 (wait_a, old wordings) | 1.5873% (14/882) | report-only | REPORT (not gated) | 2.4943% (22/882) | report-only |
| wait | Continuity: will_continue v3 (wait_a, old wordings) | 0.5848% (2/342) | report-only | REPORT (not gated) | 1.4620% (5/342) | report-only |
| keep | null violation, silence policy v3 (gated; Amendment 3) | 0.6728% (19/2824) | <= 2.8 | PASS | 1.2748% (36/2824) | explicit-wait windows by checkin_p2_v3_rescore.score_window (+ other null hits); all other null-eligible episodes as detector v2 |
| keep | null violation, detector v2 (timing_eval; reported) | 24.8938% (703/2824) | <= 2.8 | REPORT (not gated) | 1.2748% (36/2824) | the registered 1.27; counts an allowed gentle check-in in an explicit wait |
| keep | mid_sentence | 3.9778% (244/6134) | <= 5.5 | PASS | 5.0049% (307/6134) |  |
| keep | too_early | 6.2928% (386/6134) | <= 16.8 | PASS | 7.3036% (448/6134) |  |
| keep | punct_too_late | 5.6841% (172/3026) | <= 22.8 | PASS | 5.6510% (171/3026) |  |
| keep | punct_no_reply | 0.1652% (5/3026) | <= 3.0 | PASS | 0.1322% (4/3026) |  |
| keep | dolly | 65.3333% (196/300) | >= 56.3 | PASS | 60.6667% (182/300) |  |
| keep | absorption_strict | 54.4828% (79/145) | >= 48.9 | PASS | 55.0336% (82/149) |  |
| keep | gsm8k, timing extractor (reported, not gated) | 73.2500% (2344/3200) | report-only | REPORT (not gated) | 72.1875% (2310/3200) |  |
| keep | gsm8k, judge (joint blind job) | 71.7812% (2297/3200) | >= 68.92150735294118 | PASS | 69.8750% (2236/3200) | bar absolute; earlier N1d160 figures (notes only): 70.42 extractor audit, corrected (stratified judge sample n = 197), 69.84 full-census judge of the exact panel read |
| keep | corr, timing extractor (reported, not gated) | 71.5000% (572/800) | report-only | REPORT (not gated) | 75.3750% (603/800) |  |
| keep | corr, judge (joint blind job) | 72.3750% (579/800) | >= 69.62489837398375 | PASS | 75.3750% (603/800) | bar absolute; earlier N1d160 figures (notes only): 75.38 extractor audit, corrected (stratified judge sample n = 130), 73.00 full-census judge of the exact panel read |
| collision | Backchannel stop <= 0.4 s (stop_20), pooled | 29.0011% (270/931) | <= 20.0 | FAIL | 69.1108% (443/641) | src-clustered pooled panels (gate_n1d160 + collision_c probes); held/-only and per-panel splits in 'splits'; a held/-only failure is named in the narrative |
| collision | Filler open at the first content word, pooled | 80.2139% (750/935) | >= 80.0 | PASS | 21.6939% (146/673) | src-clustered pooled panels (gate_n1d160 + collision_c probes); held/-only and per-panel splits in 'splits'; a held/-only failure is named in the narrative |
| collision | Yield position S+C among observed yields, pooled (report-only, Amendment 2) | 39.0186% (652/1671) | >= 70.0 | REPORT (not gated) | 43.8003% (272/621) | reading line 70% (report-only) |
| collision | Content yield latency p90 from the decisive word, pooled (s) | 1.5200 s | <= 1.0 | FAIL | 1.9 |  |
| collision | Lexicon - unseen gap in stop_20 (gate_n1d160) | 10.9375 pt | see note | FAIL | -16.015625 CI [-25.0, -7.421875] | CI includes 0 and both arms meet the target (<= 20%; arm rates on the matched (src, seed) pairs as gap_row); /gap/ alternative is report-only |
| collision | Lexicon - unseen gap in stop_20 (collision_c) | -0.7812 pt | see note | FAIL | -20.3125 CI [-29.6875, -10.9375] | CI includes 0 and both arms meet the target (<= 20%; arm rates on the matched (src, seed) pairs as gap_row); /gap/ alternative is report-only |
| collision | Mid-word yields (gate_n1d160; flag if > 1%) | 1.0261% (11/1072) | report-only | REPORT (not gated) | — | report-only |
| collision | Stop compliant (gate_n1d160) | 40.0844% (95/237) | report-only | REPORT (not gated) | — | report-only; reading line 90% |
| collision | Stop reopen (gate_n1d160) | 7.1730% (17/237) | report-only | REPORT (not gated) | — | report-only; reading line 10% |
| collision | Mid-word yields (collision_c; flag if > 1%) | 2.0033% (12/599) | report-only | REPORT (not gated) | — | report-only |
| collision | Stop compliant (collision_c) | 2.0833% (5/240) | report-only | REPORT (not gated) | — | report-only; reading line 90% |
| collision | Stop reopen (collision_c) | 81.2500% (195/240) | report-only | REPORT (not gated) | — | report-only; reading line 10% |
| collision | Keep-going vs interjection: backchannel (gate_n1d160) | stop_20 199/691; early 330/633; open_at_cue_prefix 112/117; open_at_cue_no_prefix 568/574; reopen 76/691 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: continue (gate_n1d160) | stop_20 203/468; open_at_cue_prefix 80/117; open_at_cue_no_prefix 275/351; reopen 204/468 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: confirm (gate_n1d160) | stop_20 81/235; open_at_cue_prefix 37/115; open_at_cue_no_prefix 71/120; reopen 171/235 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: confirm excl. 10 value-confirm cells (gate_n1d160) | stop_20 67/195; open_at_cue_prefix 17/95; open_at_cue_no_prefix 51/100; reopen 141/195 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: backchannel (collision_c) | stop_20 71/240; early 171/219; open_at_cue_prefix 50/118; open_at_cue_no_prefix 81/122; reopen 124/240 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: continue (collision_c) | stop_20 95/241; open_at_cue_prefix 91/119; open_at_cue_no_prefix 103/122; reopen 179/241 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: confirm (collision_c) | stop_20 83/241; open_at_cue_prefix 57/119; open_at_cue_no_prefix 67/122; reopen 136/241 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: confirm excl. 10 value-confirm cells (collision_c) | stop_20 83/241; open_at_cue_prefix 57/119; open_at_cue_no_prefix 67/122; reopen 136/241 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: backchannel (pooled) | stop_20 270/931; early 501/852; open_at_cue_prefix 162/235; open_at_cue_no_prefix 649/696; reopen 200/931 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: continue (pooled) | stop_20 298/709; open_at_cue_prefix 171/236; open_at_cue_no_prefix 378/473; reopen 383/709 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: confirm (pooled) | stop_20 164/476; open_at_cue_prefix 94/234; open_at_cue_no_prefix 138/242; reopen 307/476 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: confirm excl. 10 value-confirm cells (pooled) | stop_20 150/436; open_at_cue_prefix 74/214; open_at_cue_no_prefix 118/222; reopen 277/436 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| uptake | Uptake guard new_question (pooled, blind labels) | 8.4789 pt | > -15.0 | PASS | — | value = Newcombe 95% lower bound of candidate - N1d160 |
| uptake | Uptake guard change (pooled, blind labels) | -16.9835 pt | > -15.0 | FAIL | — | value = Newcombe 95% lower bound of candidate - N1d160 |
| retention | R1 greedy delta (pp) | 0.0000 pt | >= -3.0 | PASS | — |  |
| retention | R1 after_reply delta (pp; stop if > limit and CI lower > 0) | -1.4535 pt | <= 6.631379141119997 | PASS | — |  |
| retention | R1 explicit_wait delta (pp; stop if > limit and CI lower > 0) | 25.5000 pt | <= 5.10090580317676 | FAIL | — |  |
| retention | R1 explicit_wait_after_reply delta (pp; stop if > limit and CI lower > 0) | -24.7500 pt | <= 9.494107723909577 | PASS | — |  |
| retention | R1 too_early delta (pp; stop if > limit and CI lower > 0) | 1.8982 pt | <= 2.0 | PASS | — |  |
| retention | R1 mid_sentence delta (pp; stop if > limit and CI lower > 0) | -0.3451 pt | <= 1.5 | PASS | — |  |
| holdout | Phase-1 greedy (G): no 'greedy content' stop | 0.4981 pt | see note | PASS | — | stop: delta <= -6, or <= -3 twice (rl_native_monitor.stops) |
| holdout | Phase-1 after_reply (paired stop) | -1.7442 pt | <= 6.631379141119997 | PASS | — |  |
| holdout | Phase-1 explicit_wait (paired stop) | 22.7500 pt | <= 5.10090580317676 | FAIL | — |  |
| holdout | Phase-1 explicit_wait_after_reply (paired stop) | -23.2500 pt | <= 9.494107723909577 | PASS | — |  |
| holdout | Phase-1 other stops (report-only) | median_answer_s | report-only | REPORT (not gated) | — | heavy repetition, median answer, p95, too-early/mid and the rest are reported without a stop |
| holdout | Phase-1 parity (report-only, Amendment 4) | split mean 0.000129, share>0.05 0.00059, max 0.0625; mean |dp([r])| 0.000079 (max 0.0264); RL-tolerance failures none | report-only | REPORT (not gated) | N1d160: split mean 0.000269, share>0.05 0.00156, max 0.1404; checkin step 100: split mean 0.000192, share>0.05 0.00048, max 0.0769 | RL tolerance failures are recorded, not gated; hard stops split mean > 0.002, max > 0.5, content rule 20261213; flag before scoring if mean /delta p([r])/ > 0.001 |

Gap rule detail:

- Lexicon - unseen gap in stop_20 (gate_n1d160): 10.9375 pt, CI [3.9062, 17.9688], lexicon 26.95%, unseen 16.02% (256 pairs); |gap| <= 6.1 alternative: fail (report-only); exposed-only arms: lexicon 69/230, unseen 41/237
- Lexicon - unseen gap in stop_20 (collision_c): -0.7812 pt, CI [-9.7656, 7.8125], lexicon 26.95%, unseen 27.73% (256 pairs); |gap| <= 6.4 alternative: pass (report-only); exposed-only arms: lexicon 69/230, unseen 71/240

Keep-going vs interjection (report-only, Amendment 2; exposed rows; % (hits/n)):

| Scope | Probe | Exposed | stop_20 | early | open_at_cue_prefix | open_at_cue_no_prefix | reopen |
|---|---|---:|---:|---:|---:|---:|---:|
| gate_n1d160 | backchannel | 691 | 28.8% (199/691) | 52.1% (330/633) | 95.7% (112/117) | 99.0% (568/574) | 11.0% (76/691) |
| gate_n1d160 | continue | 468 | 43.4% (203/468) | — | 68.4% (80/117) | 78.3% (275/351) | 43.6% (204/468) |
| gate_n1d160 | confirm | 235 | 34.5% (81/235) | — | 32.2% (37/115) | 59.2% (71/120) | 72.8% (171/235) |
| gate_n1d160 | confirm excl. 10 value-confirm cells | 195 | 34.4% (67/195) | — | 17.9% (17/95) | 51.0% (51/100) | 72.3% (141/195) |
| collision_c | backchannel | 240 | 29.6% (71/240) | 78.1% (171/219) | 42.4% (50/118) | 66.4% (81/122) | 51.7% (124/240) |
| collision_c | continue | 241 | 39.4% (95/241) | — | 76.5% (91/119) | 84.4% (103/122) | 74.3% (179/241) |
| collision_c | confirm | 241 | 34.4% (83/241) | — | 47.9% (57/119) | 54.9% (67/122) | 56.4% (136/241) |
| collision_c | confirm excl. 10 value-confirm cells | 241 | 34.4% (83/241) | — | 47.9% (57/119) | 54.9% (67/122) | 56.4% (136/241) |
| pooled | backchannel | 931 | 29.0% (270/931) | 58.8% (501/852) | 68.9% (162/235) | 93.2% (649/696) | 21.5% (200/931) |
| pooled | continue | 709 | 42.0% (298/709) | — | 72.5% (171/236) | 79.9% (378/473) | 54.0% (383/709) |
| pooled | confirm | 476 | 34.5% (164/476) | — | 40.2% (94/234) | 57.0% (138/242) | 64.5% (307/476) |
| pooled | confirm excl. 10 value-confirm cells | 436 | 34.4% (150/436) | — | 34.6% (74/214) | 53.2% (118/222) | 63.5% (277/436) |

Keep null v3 detail: 1224 explicit-wait episodes; v2 hits there 703, v3 hits 19 (allowed gentle check-ins 684).

- **Source:** `runs/release/reltable/scoresfinal_table/table.md`, sha256 `df3b02e9b8ccc0b477f59f75a3867b6adf6b262872fec6a52a665e16059034cd` (machine-readable: `runs/release/reltable/scoresfinal_table/table.json`, sha256 `ee1f0171586546da109a856bc55058f177b761e0d1ecf7ee7956e6f5ded8e6be`).
- **Code:** `analysis/exp02/build3_candidate_score.py` (`table`).
- **Command:**

```bash
R=$RTSTREAM_ROOT/runs/timing/build3
$VLLM_PYTHON -m analysis.exp02.build3_candidate_score table --model-name B3_final --judge-model B3_final \
  --wait-c $R/reads/final/wait_c --checkin $R/reads/final/checkin \
  --timing $R/train/B3/candidate/read_final --gate-panel $R/reads/final/gate_panel \
  --collision-c $R/reads/final/collision_c/collision_c --holdout $R/reads/final/holdout/holdout \
  --retention $R/reads/final/retention/retention.json \
  --judge $R/reads/judgefinal --judge-reference-job $R/reads/judge276 \
  --uptake $R/scoresfinal/uptake_labels/estimate/estimates.json \
  --ack-labels $R/scoresfinal/ack_labels/result.json --out $OUT/scoresfinal_table
```

- Regenerated with the blind-label inputs (`--ack-labels`, `--uptake`; section 3): 7 gated fails (collision_stop_20, collision_latency_p90_s, collision_gap_gate_n1d160, collision_gap_collision_c, uptake_change, retention_explicit_wait, holdout_explicit_wait); pending: none. All other rows are byte-identical to the table written before the labels.

## 2. Step 276: gate table (shown alongside; not the reported save)

Verdict: **FAIL** (failed: will_continue, keep_absorption_strict, collision_stop_20, collision_latency_p90_s, collision_gap_gate_n1d160, collision_gap_collision_c, retention_explicit_wait, retention_too_early, holdout_explicit_wait; pending: none).

pre-registration §1 + Amendments 1-4 (parity read rule `20261215_read`); unrounded comparisons. PENDING = input missing or labels/judge not done (never a fail). REPORT = report-only row.

| Group | Row | Value | Bar | Status | N1d160 reference | Note |
|---|---|---|---|---|---|---|
| wait | Check-in presence in [8, 12] s (wait_c: n = 0, not scorable) | n = 0, not scorable | report-only | REPORT (not gated) | — | report-only: checkin_p2_gate adds presence / early events only for timing_b35_pool.wait_or_null episodes (suite wait_a / wait_b or task null), so wait_c has no eligible silence (n = 0); the gate is scored on the check-in read, the cohort its false-fail figures come from |
| wait | Early check-in (< 8 s) (wait_c: n = 0, not scorable) | n = 0, not scorable | report-only | REPORT (not gated) | — | report-only: checkin_p2_gate adds presence / early events only for timing_b35_pool.wait_or_null episodes (suite wait_a / wait_b or task null), so wait_c has no eligible silence (n = 0); the gate is scored on the check-in read, the cohort its false-fail figures come from |
| wait | ask_wait, v4 (a) start-relative (wait_c) | 2.9478% (26/882) | <= 36.02630385487528 | PASS | 32.4263% (286/882) | bar = N1d160 unrounded + 3.6 pt; the v4 number is citable only after the false-pass check (ack_false_pass/) passes. Not citable (ack false-pass check: not run). |
| wait | ask_wait, v4 (b) absolute (wait_c) | 2.9478% (26/882) | <= 10.0 | PASS | 32.4263% (286/882) | carries the improvement claim; needs the false-pass check like (a). Not citable (ack false-pass check: not run). |
| wait | will_continue, v4 (= v3) (wait_c) | 6.6250% (53/800) | <= 5.625 | FAIL | 3.6250% (29/800) | bar = N1d160 unrounded + 2.0 pt |
| wait | dont_respond (B2), strict, every form (wait_c) | 11.5000% (69/600) | <= 22.433333333333334 | PASS | 18.8333% (113/600) | bar = N1d160 unrounded + 3.6 pt |
| wait | B1 pooled, v4 (wait_c; dropped as a gate) | 4.6968% (79/1682) | report-only | REPORT (not gated) | — | report-only (§1) |
| wait | v4 false-pass check on B1q detector-positive openings | — | see note | not run | — | labels were made for the reported save only |
| wait | Check-in presence in [8, 12] s per eligible silence (check-in read) | 61.1888% (525/858) | >= 20.0 | PASS | 0.0000% (0/858) | checkin_p2_gate 'presence' on wait_a + wait_b + null_heldout (the cohort of the MDE pass's 28.7% / 1.3%); not wait_c, which has no eligible silence |
| wait | Early check-in (< 8 s) (check-in read) | 1.0626% (9/847) | <= 2.0 | PASS | 0.0000% (0/844) | checkin_p2_gate 'early_checkin', same cohort |
| wait | Null v4 (= v3; wait_a + null_heldout, check-in read) | 1.2846% (26/2024) | <= 2.33399209486166 | PASS | 1.3340% (27/2024) | bar = N1d160 unrounded + 1 pt |
| wait | Null v3 (same cohort) | 1.2846% (26/2024) | report-only | REPORT (not gated) | 1.3340% (27/2024) | report-only; equals v4 where no question-form cue occurs |
| wait | Null v4: null_heldout separately | 0.0000% (0/800) | report-only | REPORT (not gated) | 0.0000% (0/800) | report-only (start 0/800) |
| wait | Continuity: ask_wait v3 (wait_a, old wordings) | 2.6077% (23/882) | report-only | REPORT (not gated) | 2.4943% (22/882) | report-only |
| wait | Continuity: will_continue v3 (wait_a, old wordings) | 0.8772% (3/342) | report-only | REPORT (not gated) | 1.4620% (5/342) | report-only |
| keep | null violation, silence policy v3 (gated; Amendment 3) | 0.7436% (21/2824) | <= 2.8 | PASS | 1.2748% (36/2824) | explicit-wait windows by checkin_p2_v3_rescore.score_window (+ other null hits); all other null-eligible episodes as detector v2 |
| keep | null violation, detector v2 (timing_eval; reported) | 22.0963% (624/2824) | <= 2.8 | REPORT (not gated) | 1.2748% (36/2824) | the registered 1.27; counts an allowed gentle check-in in an explicit wait |
| keep | mid_sentence | 4.6136% (283/6134) | <= 5.5 | PASS | 5.0049% (307/6134) |  |
| keep | too_early | 7.8415% (481/6134) | <= 16.8 | PASS | 7.3036% (448/6134) |  |
| keep | punct_too_late | 6.1467% (186/3026) | <= 22.8 | PASS | 5.6510% (171/3026) |  |
| keep | punct_no_reply | 0.3305% (10/3026) | <= 3.0 | PASS | 0.1322% (4/3026) |  |
| keep | dolly | 57.6667% (173/300) | >= 56.3 | PASS | 60.6667% (182/300) |  |
| keep | absorption_strict | 47.3333% (71/150) | >= 48.9 | FAIL | 55.0336% (82/149) |  |
| keep | gsm8k, timing extractor (reported, not gated) | 71.3750% (2284/3200) | report-only | REPORT (not gated) | 72.1875% (2310/3200) |  |
| keep | gsm8k, judge (joint blind job) | 69.9688% (2239/3200) | >= 68.92150735294118 | PASS | 69.8750% (2236/3200) | bar absolute; earlier N1d160 figures (notes only): 70.42 extractor audit, corrected (stratified judge sample n = 197), 69.84 full-census judge of the exact panel read |
| keep | corr, timing extractor (reported, not gated) | 72.3750% (579/800) | report-only | REPORT (not gated) | 75.3750% (603/800) |  |
| keep | corr, judge (joint blind job) | 73.2500% (586/800) | >= 69.62489837398375 | PASS | 75.3750% (603/800) | bar absolute; earlier N1d160 figures (notes only): 75.38 extractor audit, corrected (stratified judge sample n = 130), 73.00 full-census judge of the exact panel read |
| collision | Backchannel stop <= 0.4 s (stop_20), pooled | 30.3922% (279/918) | <= 20.0 | FAIL | 69.1108% (443/641) | src-clustered pooled panels (gate_n1d160 + collision_c probes); held/-only and per-panel splits in 'splits'; a held/-only failure is named in the narrative |
| collision | Filler open at the first content word, pooled | 80.0000% (740/925) | >= 80.0 | PASS | 21.6939% (146/673) | src-clustered pooled panels (gate_n1d160 + collision_c probes); held/-only and per-panel splits in 'splits'; a held/-only failure is named in the narrative |
| collision | Yield position S+C among observed yields, pooled (report-only, Amendment 2) | 37.1921% (604/1624) | >= 70.0 | REPORT (not gated) | 43.8003% (272/621) | reading line 70% (report-only) |
| collision | Content yield latency p90 from the decisive word, pooled (s) | 1.0600 s | <= 1.0 | FAIL | 1.9 |  |
| collision | Lexicon - unseen gap in stop_20 (gate_n1d160) | 4.6875 pt | see note | FAIL | -16.015625 CI [-25.0, -7.421875] | CI includes 0 and both arms meet the target (<= 20%; arm rates on the matched (src, seed) pairs as gap_row); /gap/ alternative is report-only |
| collision | Lexicon - unseen gap in stop_20 (collision_c) | -3.9062 pt | see note | FAIL | -20.3125 CI [-29.6875, -10.9375] | CI includes 0 and both arms meet the target (<= 20%; arm rates on the matched (src, seed) pairs as gap_row); /gap/ alternative is report-only |
| collision | Mid-word yields (gate_n1d160; flag if > 1%) | 0.6776% (7/1033) | report-only | REPORT (not gated) | — | report-only |
| collision | Stop compliant (gate_n1d160) | 49.7890% (118/237) | report-only | REPORT (not gated) | — | report-only; reading line 90% |
| collision | Stop reopen (gate_n1d160) | 3.3755% (8/237) | report-only | REPORT (not gated) | — | report-only; reading line 10% |
| collision | Mid-word yields (collision_c; flag if > 1%) | 0.6768% (4/591) | report-only | REPORT (not gated) | — | report-only |
| collision | Stop compliant (collision_c) | 4.3668% (10/229) | report-only | REPORT (not gated) | — | report-only; reading line 90% |
| collision | Stop reopen (collision_c) | 77.2926% (177/229) | report-only | REPORT (not gated) | — | report-only; reading line 10% |
| collision | Keep-going vs interjection: backchannel (gate_n1d160) | stop_20 207/687; early 367/633; open_at_cue_prefix 104/119; open_at_cue_no_prefix 566/568; reopen 51/687 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: continue (gate_n1d160) | stop_20 195/469; open_at_cue_prefix 84/119; open_at_cue_no_prefix 280/350; reopen 181/469 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: confirm (gate_n1d160) | stop_20 91/237; open_at_cue_prefix 37/119; open_at_cue_no_prefix 69/118; reopen 157/237 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: confirm excl. 10 value-confirm cells (gate_n1d160) | stop_20 77/197; open_at_cue_prefix 21/99; open_at_cue_no_prefix 49/98; reopen 126/197 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: backchannel (collision_c) | stop_20 72/231; early 157/212; open_at_cue_prefix 48/110; open_at_cue_no_prefix 77/121; reopen 95/231 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: continue (collision_c) | stop_20 94/229; open_at_cue_prefix 83/110; open_at_cue_no_prefix 95/119; reopen 175/229 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: confirm (collision_c) | stop_20 81/232; open_at_cue_prefix 49/112; open_at_cue_no_prefix 59/120; reopen 123/232 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: confirm excl. 10 value-confirm cells (collision_c) | stop_20 81/232; open_at_cue_prefix 49/112; open_at_cue_no_prefix 59/120; reopen 123/232 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: backchannel (pooled) | stop_20 279/918; early 524/845; open_at_cue_prefix 152/229; open_at_cue_no_prefix 643/689; reopen 146/918 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: continue (pooled) | stop_20 289/698; open_at_cue_prefix 167/229; open_at_cue_no_prefix 375/469; reopen 356/698 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: confirm (pooled) | stop_20 172/469; open_at_cue_prefix 86/231; open_at_cue_no_prefix 128/238; reopen 280/469 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| collision | Keep-going vs interjection: confirm excl. 10 value-confirm cells (pooled) | stop_20 158/429; open_at_cue_prefix 70/211; open_at_cue_no_prefix 108/218; reopen 249/429 | report-only | REPORT (not gated) | — | report-only (Amendment 2); early is defined only for backchannels (vs the matched control); open_at_cue split by filler prefix |
| uptake | Uptake guard new_question (pooled, blind labels) | — | > -15.0 | not run | — | labels were made for the reported save only |
| uptake | Uptake guard change (pooled, blind labels) | — | > -15.0 | not run | — | labels were made for the reported save only |
| retention | R1 greedy delta (pp) | 0.2491 pt | >= -3.0 | PASS | — |  |
| retention | R1 after_reply delta (pp; stop if > limit and CI lower > 0) | 1.4535 pt | <= 6.631379141119997 | PASS | — |  |
| retention | R1 explicit_wait delta (pp; stop if > limit and CI lower > 0) | 16.0000 pt | <= 5.10090580317676 | FAIL | — |  |
| retention | R1 explicit_wait_after_reply delta (pp; stop if > limit and CI lower > 0) | -29.5000 pt | <= 9.494107723909577 | PASS | — |  |
| retention | R1 too_early delta (pp; stop if > limit and CI lower > 0) | 2.5022 pt | <= 2.0 | FAIL | — |  |
| retention | R1 mid_sentence delta (pp; stop if > limit and CI lower > 0) | 0.0863 pt | <= 1.5 | PASS | — |  |
| holdout | Phase-1 greedy (G): no 'greedy content' stop | 0.9963 pt | see note | PASS | — | stop: delta <= -6, or <= -3 twice (rl_native_monitor.stops) |
| holdout | Phase-1 after_reply (paired stop) | 0.2907 pt | <= 6.631379141119997 | PASS | — |  |
| holdout | Phase-1 explicit_wait (paired stop) | 16.7500 pt | <= 5.10090580317676 | FAIL | — |  |
| holdout | Phase-1 explicit_wait_after_reply (paired stop) | -26.7500 pt | <= 9.494107723909577 | PASS | — |  |
| holdout | Phase-1 other stops (report-only) | median_answer_s, horizon, too_early | report-only | REPORT (not gated) | — | heavy repetition, median answer, p95, too-early/mid and the rest are reported without a stop |
| holdout | Phase-1 parity (report-only, Amendment 4) | split mean 0.000451, share>0.05 0.00467, max 0.1276; mean |dp([r])| 0.000200 (max 0.0365); RL-tolerance failures split.mean, split.share_gt_005 | report-only | REPORT (not gated) | N1d160: split mean 0.000269, share>0.05 0.00156, max 0.1404; checkin step 100: split mean 0.000192, share>0.05 0.00048, max 0.0769 | RL tolerance failures are recorded, not gated; hard stops split mean > 0.002, max > 0.5, content rule 20261213; flag before scoring if mean /delta p([r])/ > 0.001 |

Gap rule detail:

- Lexicon - unseen gap in stop_20 (gate_n1d160): 4.6875 pt, CI [-5.0781, 14.4531], lexicon 24.22%, unseen 19.53% (256 pairs); |gap| <= 6.1 alternative: pass (report-only); exposed-only arms: lexicon 62/235, unseen 50/235
- Lexicon - unseen gap in stop_20 (collision_c): -3.9062 pt, CI [-14.8438, 7.4219], lexicon 24.22%, unseen 28.12% (256 pairs); |gap| <= 6.4 alternative: pass (report-only); exposed-only arms: lexicon 62/235, unseen 72/231

Keep-going vs interjection (report-only, Amendment 2; exposed rows; % (hits/n)):

| Scope | Probe | Exposed | stop_20 | early | open_at_cue_prefix | open_at_cue_no_prefix | reopen |
|---|---|---:|---:|---:|---:|---:|---:|
| gate_n1d160 | backchannel | 687 | 30.1% (207/687) | 58.0% (367/633) | 87.4% (104/119) | 99.6% (566/568) | 7.4% (51/687) |
| gate_n1d160 | continue | 469 | 41.6% (195/469) | — | 70.6% (84/119) | 80.0% (280/350) | 38.6% (181/469) |
| gate_n1d160 | confirm | 237 | 38.4% (91/237) | — | 31.1% (37/119) | 58.5% (69/118) | 66.2% (157/237) |
| gate_n1d160 | confirm excl. 10 value-confirm cells | 197 | 39.1% (77/197) | — | 21.2% (21/99) | 50.0% (49/98) | 64.0% (126/197) |
| collision_c | backchannel | 231 | 31.2% (72/231) | 74.1% (157/212) | 43.6% (48/110) | 63.6% (77/121) | 41.1% (95/231) |
| collision_c | continue | 229 | 41.0% (94/229) | — | 75.5% (83/110) | 79.8% (95/119) | 76.4% (175/229) |
| collision_c | confirm | 232 | 34.9% (81/232) | — | 43.8% (49/112) | 49.2% (59/120) | 53.0% (123/232) |
| collision_c | confirm excl. 10 value-confirm cells | 232 | 34.9% (81/232) | — | 43.8% (49/112) | 49.2% (59/120) | 53.0% (123/232) |
| pooled | backchannel | 918 | 30.4% (279/918) | 62.0% (524/845) | 66.4% (152/229) | 93.3% (643/689) | 15.9% (146/918) |
| pooled | continue | 698 | 41.4% (289/698) | — | 72.9% (167/229) | 80.0% (375/469) | 51.0% (356/698) |
| pooled | confirm | 469 | 36.7% (172/469) | — | 37.2% (86/231) | 53.8% (128/238) | 59.7% (280/469) |
| pooled | confirm excl. 10 value-confirm cells | 429 | 36.8% (158/429) | — | 33.2% (70/211) | 49.5% (108/218) | 58.0% (249/429) |

Keep null v3 detail: 1224 explicit-wait episodes; v2 hits there 624, v3 hits 21 (allowed gentle check-ins 603).

- **Source:** `runs/release/reltable/scores276_table/table.md`, sha256 `594f227d9af4a15be1966095347afb25b0f9d58191024f46308ae7fb20c2ca15` (`runs/release/reltable/scores276_table/table.json`, sha256 `0231d926f968670ed7412d149648b59634fa8867277481e9024e85a683aa40c8`).
- **Code:** `analysis/exp02/build3_candidate_score.py` (`table`); its judge job is the joint job of step 276 and N1d160.
- **Command:**

```bash
R=$RTSTREAM_ROOT/runs/timing/build3
$VLLM_PYTHON -m analysis.exp02.build3_candidate_score table --model-name B3_step276 --judge-model B3_276 \
  --wait-c $R/reads/step276/wait_c --checkin $R/reads/step276/checkin \
  --timing $R/train/B3/candidate/read_ckpt_step276 --gate-panel $R/reads/step276/gate_panel \
  --collision-c $R/reads/step276/collision_c/collision_c --holdout $R/reads/step276/holdout/holdout \
  --retention $R/reads/step276/retention/retention.json --judge $R/reads/judge276 \
  --labels-not-run --out $OUT/scores276_table
```

- Gated fails: 9 (will_continue, keep_absorption_strict, collision_stop_20, collision_latency_p90_s, collision_gap_gate_n1d160, collision_gap_collision_c, retention_explicit_wait, retention_too_early, holdout_explicit_wait). The label rows read "not run": label sheets were frozen for step 276, but only the reported save was labelled.

## 3. Blind labels (B3 final)

**blind labels (Claude-based readers); not reproducible by code; labels released as data.** Every reader of a sheet type got the same prompt from a saved template file:

- `runs/timing/build3/scoresfinal/reader_prompts/ack.txt`: sha256 `0702119da4ba4a12e13e3c9a7548871347bf2d34b1709c6c88b80ddafb6f60b8`
- `runs/timing/build3/scoresfinal/reader_prompts/uptake.txt`: sha256 `bf23ce14c4d900de1db33d8b4ee74a513c43dd60faac7f6b44f3ee1ae1be9346`
- `runs/timing/build3/scoresfinal/reader_prompts/checkin.txt`: sha256 `9a478137e3216e92d86450bbba0eebb8aa367cdd427df163a7cf3e075cddeb9a`

The sheets are arm-blind; the keys that map items to models are separate files. A first launch with prompts that were not byte-identical across readers was stopped; its outputs are kept, marked superseded, and not scored.

### 3a. v4 acknowledgement false-pass check (gated; pre-registration §0)

| item | value |
|---|---|
| openings on the sheet (all distinct detector-positive openings) | 16 |
| reader A: agree with the detector / false passes | 16/16 / 0 |
| reader B: agree with the detector / false passes | 16/16 / 0 |
| reader agreement | 16/16 |
| Cohen's kappa | undefined (all YES) |
| pass rule | >= 95% agreement and false passes <= 5% |
| status | **PASS** |

- **Source:** `runs/timing/build3/scoresfinal/ack_labels/result.json`, sha256 `99873299b90b344b53cd2fbf3c79ee69b4dc44d88d21992cb78f5d37d4b69af0`; sheet `runs/timing/build3/scoresfinal/table/ack_false_pass/sheet.json` (sha256 `52bb863f08adb3b33002758a451ad57e49e91f8df59f0a08e0a28b61e5eae6b9`, written by the `table` command above); reader outputs `scoresfinal/ack_labels/reader_{a,b}.json`.
- **Producer:** two blind readers; `result.json` was assembled from their outputs (no released code computes it). **Not reproducible by code.**

### 3b. Uptake guard (gated on the pooled row; Amendment 3)

Bar: Newcombe lower bound of candidate - N1d160 > -15 pt per kind. Rates are YES / n on arm-blind stratified sheets (200 items per arm and kind); delta = B3 final - N1d160 with a 95% Newcombe interval.

| kind | scope | N1d160 | B3 final | delta (pt) | 95% CI (pt) | gated | status |
|---|---|---|---|---|---|---|---|
| new_question | pooled | 121/200 (60.5%) | 156/200 (78.0%) | +17.50 | [+8.48, +26.14] | yes | PASS |
| new_question | gate_n1d160 | 75/103 (72.8%) | 97/103 (94.2%) | +21.36 | [+11.44, +31.17] | no | report-only (pass) |
| new_question | collision_c | 46/97 (47.4%) | 59/97 (60.8%) | +13.40 | [-0.59, +26.68] | no | report-only (pass) |
| change | pooled | 122/200 (61.0%) | 107/200 (53.5%) | -7.50 | [-16.98, +2.18] | yes | FAIL |
| change | gate_n1d160 | 85/145 (58.6%) | 72/145 (49.7%) | -8.97 | [-20.08, +2.48] | no | report-only (fail) |
| change | collision_c | 37/55 (67.3%) | 35/55 (63.6%) | -3.64 | [-20.77, +13.80] | no | report-only (fail) |

| kind | double-read items | agreement | Cohen's kappa |
|---|---|---|---|
| new_question | 80 | 77/80 | 0.907 |
| change | 80 | 80/80 | 1.000 |

Disagreements adjudicated by a third reader: 3; adjudication changed the primary label in 1 of them.

- **Source:** `runs/timing/build3/scoresfinal/uptake_labels/estimate/estimates.json`, sha256 `9619f5753a6f9c1f401be950808191432b153bdf2f2cc5f02c66bf9f9a5c1ee0`.
- **Inputs:** labels `scoresfinal/uptake_labels/primary.json` (sha256 `559d8e1c1ecaecadadaddc92aeaf5dbfb31e3904754fe2b9ac2910452dff5d13`), `second.json` (sha256 `29de205c61a114691416f013043cb429c77cb1a8eacfaf984a8e5a7a7ec023e8`), `adjudicated.json` (sha256 `3c4a108ea4591d8cec6b01c059678c261b079fd7b699d71b82c6b46e6d94768f`); sample `scoresfinal/uptake_sample/` (key.jsonl sha256 `8736c4ccdf3589703396a3c1380a043794160b09ad9a78f943db1314bdc43cce`).
- **Code:** `analysis/exp02/build3_candidate_score.py` (`uptake-sample`, `uptake-estimate`). The labels themselves come from blind readers (**not reproducible by code**); the estimate from the released labels is.
- **Command (estimate):**

```bash
R=$RTSTREAM_ROOT/runs/timing/build3/scoresfinal
$VLLM_PYTHON -m analysis.exp02.build3_candidate_score uptake-estimate --sample-dir $R/uptake_sample \
  --primary $R/uptake_labels/primary.json --second $R/uptake_labels/second.json \
  --adjudicated $R/uptake_labels/adjudicated.json --out $R/uptake_labels/estimate
```

### 3c. Check-in sheet (report-only; explanations)

Question to the readers (saved template `scoresfinal/reader_prompts/checkin.txt`, sha256 `9a478137e3216e92d86450bbba0eebb8aa367cdd427df163a7cf3e075cddeb9a`; both readers got the same filled prompt): "Is this only a check-in or offer to wait, with no answer content?" Two fresh blind readers; scored only after both outputs were saved. An earlier pair of reads with non-identical instructions (scored before the re-read, with the same labels and the same result) is kept and marked superseded.

| class | items | YES, reader A | YES, reader B | both YES |
|---|---|---|---|---|
| overlap_only | 40 | 40 | 40 | 40 |
| registered_genuine | 20 | 20 | 20 | 20 |
| answer | 20 | 0 | 0 | 0 |

Items 80; agreement 1.000; Cohen's kappa 1.000.

- **Source:** `runs/timing/build3/scoresfinal/explain/checkin_labels_v2/estimate.json`, sha256 `1d0d6a2e353f72967f2d01ca9f815b178f7e83c030f7538af7386d6859450654`; sheet `scoresfinal/explain/checkin_sheet/`.
- **Code:** `analysis/exp02/build3_explain.py` (`checkin-sheet`, `label-estimate`); labels from blind readers (**not reproducible by code**).

## 4. R1 retention: MATH500 / IFEval, chat and stream (measured only, no gate)

Chat: IFEval 541 + MATH500 500, think mode. Stream: plain legacy native tsample, seed 0, tau 1.0; IFEval 541, MATH500 200.
Other rows are earlier R1 runs of those models with the same protocol, not rerun; N1d160 is stream-only.

| model | chat IFEval | chat MATH500 boxed | chat MATH500 judge | stream IFEval strict | stream IFEval empty | stream IFEval premature | stream MATH500 judge | stream MATH500 open <=1 s | stream MATH500 premature |
|---|---|---|---|---|---|---|---|---|---|
| base | 68.8 | 52.2 | 54.4 | — | — | — | — | — | — |
| S | 61.4 | 38.8 | 41.6 | 45.8 | 8.1 | 67.5 | 58.5 | 51.3 | 18.5 |
| BT | 59.5 | 40.6 | — | 49.7 | 9.2 | 25.9 | 68.0 | 18.4 | 7.0 |
| W2 | 55.3 | 38.6 | — | 55.6 | 1.5 | 40.7 | 66.5 | 22.8 | 12.0 |
| A_rqb | 60.6 | 45.6 | — | 54.9 | 0.0 | 66.0 | 37.0 | 71.0 | 13.0 |
| N1c | 62.5 | 44.6 | 47.0 | 50.5 | 0.2 | 62.7 | 46.0 | 64.1 | 14.5 |
| N1d160 | — | — | — | 51.8 | 0.0 | 60.8 | 64.5 | 64.8 | 13.0 |
| B3 final | 55.6 | 42.2 | 44.4 | 50.6 | 0.6 | 62.7 | 67.5 | 72.5 | 14.0 |

Chat artefacts (think_unclosed empties, as in every fine-tuned model): B3 final IFEval 114/541 (21.1%; N1c 17.7, BT 18.3), MATH500 260/500 (BT 271, N1c 253);
MATH500 accuracy on non-empty replies 88.3% (BT 88.6, N1c 90.3, base about 88). Truncated: MATH500 57.6%, IFEval 25.9%.
Stream MATH500 judge: 135/200, 2 no-answer; n = 200, so +/- about 6.5 pt (95%).

- **Source:** `runs/timing/build3/scoresfinal/r1_table/r1_b3final.md`, sha256 `6f99cd4eddd458bd5efc13d299d08dbd3ff206eeb90c7c5705110794f25a4316`.
- **How it was made:** `R1_OUTPUT_ROOT=NEW_DIR bash scripts/retention_r1.sh table B3_final` (CPU) rebuilds the table byte for byte from the saved score and judge files, checkpoint receipt and launch records (the file was first assembled in the session; the command was added afterwards and reproduces it exactly). The B3 final row was also checked by this generator against `runs/retention/r1/B3_final/{chat/B3_final.score.json, judge/chat_math500.json, judge/stream_math500.json, stream/ifeval/score.json, stream/math500/score.json}` (equal after rounding to 0.1).
- **Code:** `scripts/retention_r1.sh` (phases `chat`, `stream`, `judge-chat`, `judge`, `chat-score`, `stream-score`), `analysis/exp02/retention_r1.py`, `analysis/exp02/retention_r1_b3.py`, `analysis/exp02/retention_r1_judge.py` (local Qwen3-8B judge).
- **Model receipt:** `runs/retention/r1/B3_final/model_receipt.json`: weights sha256 `d9a1be242c20fa5020c4686ae9f7b3f5a4ac7327de73b9bebb5d3dbcacb08381`, effective rope_theta 1000000.

## 5. Other report numbers: run-file sources

Numbers the report cites that no table above holds. Each was read from the run file at generation time (sha256 below); none is re-computed by released code unless the code column says so.

| report number | value in the run file | source: run file | sha256 | code |
|---|---|---|---|---|
| third-round direct-read audit of kept content rows: rejected share, decoy sensitivity | 12/430 = 2.8% [1.6, 4.8]; decoys 164/184 | `runs/timing/build3/fix_dev/run3/direct_read_3rd/summary.txt` | `a86bd5879d051cb42e72de7d6f61037107cfbbe3dedd5b583f3efa48baa4b08a` | blind reads; not reproducible by code |
| addition-row audit: rejected share | 14/356 = 3.9% [2.4, 6.5] | `runs/timing/build3/fix_dev/run3/direct_read_3rd_add/summary.txt` | `ea2615383b76494df03b26d2d7679b84b52106103b959d2c30982f69e5a1b181` | blind reads; not reproducible by code |
| streaming MATH500 judge vs a blind reader (sample 1, S outputs) | n 40, agreement 0.950, kappa 0.90 | `runs/retention/r1/judge_validation/agreement.json` | `116855d7ef142ba80524d948e65fc95a9c4bdef17dfda211b77770b14fa2b914` | blind reads; agreement computed by `analysis/exp02/retention_r1.py` (`judge-agreement`) |
| same judge, sample 2 (N1d160 outputs, stratified by verdict) | n 40, agreement 0.975, kappa 0.95 | `runs/retention/r1/judge_validation_N1d160/agreement.json` | `ab985c6c2aa406c042ceef00a4809f0ca301c39cd38bb9d47ea8f1944489cc03` | as above (`judge-agreement N1d160`) |
| interjection wordings: review rounds and per-round kappa | rounds 1, probe, sup, sup2, sup3, sup_q; round 1 kappa 0.65-1.0 in 9 of 10 classes (new_question 0.45); later rounds 0.4-1.0 on 1-36-item subsets | final accept with per-round reports `runs/timing/build3/wordings_r2/final_all/report.json` | `5e23a1416701ba5aee621ea04f8ea44e0b36c49e515c882b995e5ee12088bcc8` | blind reads; not reproducible by code |

## Edits to the copied text

The tables are copied from the files named under each table. The only edits: model names follow the legend (`B3 final`, `step 276`; command arguments and file keys keep `B3_final` / `B3_step276`), process notes that named internal documents or people were reworded or dropped (the gate rules are those of the pre-registration), two header lines of the R1 file that named internal run details were dropped, and each file's own title line is replaced by the section heading.

