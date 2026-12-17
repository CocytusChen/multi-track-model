"""Report-only explanations of build-3 candidate gate failures (CPU only; the registered verdict is unchanged).

Usage (step 276; the end save reruns it unchanged with its own read paths):
  python -m analysis.exp02.build3_explain --name B3_step276 \
      --reads $S/runs/timing/build3/reads/step276 \
      --timing $S/runs/timing/build3/train/B3/candidate/read_ckpt_step276 \
      --table $S/runs/timing/build3/scores276/table_prejudge \
      --out $S/runs/timing/build3/scores276/explain

--reads DIR sets --retention DIR/retention, --holdout DIR/holdout/holdout and --wait-c DIR/wait_c; each can be
given on its own. --table is the build3_candidate_score table folder: its table.json holds the registered values
that every recomputation here must reproduce, and inputs/ holds the candidate's collision observations.
Writes OUT/explain.json and OUT/explain.md.

Questions:
  q1  explicit_wait (R1 retention and phase-1 holdout): registered detector-v2 reading vs silence policy v3 (and v4)
      on the same episodes, the same paired statistic (rl_v2_stats.compare) and the same registered limit.
  q2  R1 too_early (and the holdout's report-only too_early): too-early openings by context and text; how many the
      v3/v4 policy allows; the paired delta without them.
  q3  collision stop_20 and wait_c will_continue: split by wording arm, wording, filler prefix, task and reason.
  q4  absorption_strict: paired candidate vs N1d160 over the episodes both have, CI, discordant pairs, examples.
  A    next to the registered explicit_wait v3 rows (R1, holdout) and wait_c will_continue: the same
      rows with only the heard-overlap rule of timing_eval.checkin_text_v2 removed (checkin_v2_no_overlap), both arms.
  C   collision/ v2 forms residual of stop_20: split by cue length, filler, offset, delivery lag, close boundary and
      presence of the cue in the pinned B3 mix; panel vs training rendering; a 3-line reading.

Subcommands (report-only):
  checkin-sheet --name MODEL --reads DIR --out DIR   blind 'genuine check-in' label sheet for one model's read
      (sheet.md, sheet.json for readers; key.json, will_continue_windows.json, meta.json not for readers).
  label-estimate SHEET_DIR READER_A.json READER_B.json [--out FILE]   agreement, Cohen's kappa, YES rate per class,
      class-(i) items both readers call YES, and will_continue with those openings allowed.
"""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import copy
import gzip
import json
import math
import os
from pathlib import Path
import random

STORAGE = Path(rtpaths.root())
TIMING = STORAGE / "runs/timing"

REFERENCE = dict(
    monitor=TIMING / "rl_n1d160/main_v2_amend/monitor_0",          # retention and holdout baseline (look 0)
    timing=TIMING / "b38/N1d160/read",
    wait_c=TIMING / "build3/reference_n1d160",
    gate_obs=TIMING / "collision/fix/gate_n1d160/rescore_none/observations.jsonl",
    cc_obs=TIMING / "build3/mde/r3/inputs/collision_c_rescore/observations.jsonl",
)
EVAL_CONTEXT = TIMING / "b18/replanned/eval_context.jsonl"
STRICT_LABELS = TIMING / "b18/strict.json"
SEED = 160
DRAWS = 10000
EXAMPLES = 10
STEPS_PER_S = 50


# ---------------------------------------------------------------- io

def read_json(path):
    return json.loads(Path(path).read_bytes())


def read_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.rename(path)


def registered(table, key):
    rows = [r for r in table["rows"] if r.get("key") == key]
    if len(rows) != 1:
        raise ValueError(f"Expected one registered row {key}")
    return rows[0]


def pct(h, n):
    return 100 * h / n if n else None


def same(a, b, tol=1e-9):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) <= tol


# ---------------------------------------------------------------- shared loaders

def tokenizer():
    from rtstream.format import Ids
    from rtstream.stub_check import load_tokenizer
    tok = load_tokenizer(STORAGE)
    return tok, Ids.of(tok)


def monitor_traces(folder, group_ids, n):
    """(request, trace, rng keys) for every worker trace with n draws per spec whose spec is in group_ids (one
    read's worker_0; the timing_0 group is the only n = 1 null_seeds group, rl_v2_monitor.schedule)."""
    for path in sorted(Path(folder, "worker_0").glob("req_*.json"), key=lambda p: int(p.stem.split("_")[1])):
        req = read_json(path)
        if req.get("tag") != "null_seeds" or req["n"] != n or not any(s["id"] in group_ids for s in req["specs"]):
            continue
        traces = read_json(path.with_name(path.name.replace("req_", "res_")))["results"]
        for trace, keys in zip(traces, req["rng_keys"], strict=True):
            if trace["spec"]["id"] in group_ids:
                yield req, trace, keys


# ---------------------------------------------------------------- overlap-free check-in detector (report-only)
# the heard-overlap rule stays in the registered formula (timing_eval.checkin_text_v2). The variant
# below drops only that rule; it is used for report-only rows shown next to the registered values.

def checkin_v2_no_overlap(text):
    """timing_eval.checkin_text_v2(text, heard) without its last condition 'not (content_words(text) &
    content_words(heard))'; every other condition verbatim (timing_eval.py:41-44)."""
    import re
    from analysis.exp02 import timing_eval as ev
    return (0 < len(text.split()) <= 20 and not re.search(r"\d", text)
            and bool(ev.CHECKIN_WORDS.search(text) or ev.CHECKIN_CUES.search(text)))


def no_overlap_row(row):
    """A window row (checkin_p2_case6_forms.describe layout) with check_in_like recomputed by the overlap-free
    detector. The registered detector implies the variant, so only openings rejected by the overlap rule change."""
    openings = []
    for o in row["openings"]:
        free = checkin_v2_no_overlap(o["text"])
        if o["check_in_like"] and not free:
            raise ValueError(f"Registered check-in not accepted by the overlap-free variant: {o['text']!r}")
        openings.append(dict(o, check_in_like=free))
    return dict(row, openings=openings)


def v3_no_overlap(row):
    from analysis.exp02 import checkin_p2_v3_rescore as v3
    return v3.score_window(no_overlap_row(row))


def v4_no_overlap(row):
    from analysis.exp02 import build3_suites as b3
    return b3.score_window_v4(no_overlap_row(row))


# ---------------------------------------------------------------- q1: explicit_wait under v3 / v4

def wait_metric(draws, rows, scorer):
    """The registered metric layout (rl_v2_monitor.metric: {sid: [hit per draw]}), rescored per window."""
    return {sid: [int(bool(scorer(rows[sid, tuple(d["keys"])])["violation"])) for d in group]
            for sid, group in draws["explicit_wait"].items()}


def window_summary(rows):
    from analysis.exp02 import checkin_p2_v3_rescore as v3
    out = {}
    for family in ("all", "ask_wait", "will_continue"):
        part = [r for r in rows.values() if family == "all" or r["family"] == family]
        scores = [v3.score_window(r) for r in part]
        allowed = [s["allowed_s"] for s in scores if s["allowed_s"] is not None]
        ng = [r for r, sc in zip(part, scores) if sc["violation"] and sc["first"] == "not_genuine"]
        out[family] = dict(windows=len(part), opened=sum(bool(r["openings"]) for r in part),
                           not_genuine_overlap_only=sum(overlap_only(r["openings"][0], r["raw"])[0] for r in ng),
                           v3_violations=sum(bool(s["violation"]) for s in scores),
                           v3_first_reason=dict(Counter(s["first"] for s in scores if s["violation"])),
                           allowed_checkins=len(allowed),
                           allowed_s_min_median_max=[min(allowed), sorted(allowed)[len(allowed) // 2], max(allowed)]
                           if allowed else None)
    return out


def explicit_wait(name, folder, reg, base_rows, base_draws, tok, markers):
    """reg: the registered rl_v2_stats.compare result of this read (with 'prereg')."""
    from analysis.exp02 import build3_suites as b3, checkin_p2_case6_forms as forms
    from analysis.exp02 import checkin_p2_v3_rescore as v3
    from rtstream import rl_v2_monitor as monitor, rl_v2_stats as stats
    folder = Path(folder)
    draws = read_json(folder / "draws.json")
    rows = forms.panel(folder, tok, markers)          # every window's openings, text, v3 genuineness fields
    plan = reg["prereg"]
    v2 = stats.compare(monitor.metric(base_draws, "explicit_wait"), monitor.metric(draws, "explicit_wait"), plan)
    if not (same(v2["delta_pp"], reg["delta_pp"]) and same(v2["ci95_pp"], reg["ci95_pp"]) and v2["failed"] == reg["failed"]):
        raise ValueError(f"{name}: v2 explicit_wait does not reproduce the registered result")
    out = dict(source=str(folder), limit_pp=plan["limit_pp"], n_items=plan["n"], draws_per_item=plan["seeds"],
               window_check=dict(candidate_mismatch=sum(r["monitor_open"] != r["opened"] for r in rows.values()),
                                 reference_mismatch=sum(r["monitor_open"] != r["opened"] for r in base_rows.values())),
               cue_forms=dict(Counter(b3.v4_class(r) for r in rows.values())))
    readings = dict(registered_v2=v2)
    for label, scorer in (("v3", v3.score_window), ("v4", b3.score_window_v4), ("v3_no_overlap", v3_no_overlap)):
        readings[label] = stats.compare(wait_metric(base_draws, base_rows, scorer), wait_metric(draws, rows, scorer), plan)
    for label, r in readings.items():
        out[label] = dict(reference_pct=100 * r["baseline"], candidate_pct=100 * r["current"], delta_pp=r["delta_pp"],
                          ci95_pp=r["ci95_pp"], failed=r["failed"], would_pass=not r["failed"])
    out["windows"] = dict(candidate=window_summary(rows), reference=window_summary(base_rows))
    rng = random.Random(f"{SEED}/{name}/allowed")
    allowed = [dict(id=r["id"], cue=r["raw"], window_s=round(r["openings"][0]["window_s"], 2), text=r["openings"][0]["text"])
               for r in rows.values() if v3.score_window(r)["allowed_s"] is not None]
    failed = [dict(id=r["id"], cue=r["raw"], reason=v3.score_window(r)["first"],
                   window_s=round(r["openings"][0]["window_s"], 2), text=r["openings"][0]["text"])
              for r in rows.values() if v3.score_window(r)["violation"]]
    out["examples"] = dict(allowed=rng.sample(allowed, min(5, len(allowed))),
                           v3_violations=rng.sample(failed, min(5, len(failed))))
    return out


def q1(args, tok, markers):
    from analysis.exp02 import checkin_p2_case6_forms as forms
    base_rows = forms.panel(REFERENCE["monitor"], tok, markers)
    base_draws = read_json(REFERENCE["monitor"] / "draws.json")
    out = dict(reference=str(REFERENCE["monitor"]),
               definition="registered: rl_v2_monitor.read -> rl_v2_reward.score -> null_v2.score; v2 = v2_strict "
                          "(wait_ack_exempt False) = any opening in the explicit window; paired stop "
                          "rl_v2_stats.compare (per-item mean over 4 draws, item bootstrap 10,000 draws seed 160; "
                          "stop if delta > limit and CI lower > 0). v3: checkin_p2_v3_rescore.score_window on "
                          "checkin_p2_case6_forms.panel rows of the same draws; v4: build3_suites.score_window_v4; "
                          "v3_no_overlap (report-only): v3 with only the heard-overlap rule of "
                          "timing_eval.checkin_text_v2 removed (build3_explain.checkin_v2_no_overlap), both arms.")
    if args.retention:
        reg = read_json(Path(args.retention) / "retention.json")["rates"]["explicit_wait"]
        out["retention"] = explicit_wait("retention", args.retention, reg, base_rows, base_draws, tok, markers)
    if args.holdout:
        reg = read_json(Path(args.holdout) / "summary.json")["paired_stop"]["metrics"]["explicit_wait"]
        out["holdout"] = explicit_wait("holdout", Path(args.holdout) / "monitor_10", reg, base_rows, base_draws, tok,
                                       markers)
    return out


# ---------------------------------------------------------------- q2: too_early openings

def heard_prefix(spec, states, step):
    from bisect import bisect_right
    from analysis.exp02 import timing_policy as policy
    starts = [s.start for s in states]
    j = bisect_right(starts, step) - 1
    return list(policy.prefixes(spec["units"]))[states[j].index] if j >= 0 else ""


def early_openings(folder, tok, label_cache):
    """Per timing_0 item: the registered too_early outcome (replayed and checked against draws.json) and each
    too-early opening with its context and text classes."""
    from analysis.exp02 import build3_suites as b3, p3_metrics, timing_eval as ev, timing_policy as policy
    from analysis.exp02.timing_prepare import label_cache as load_labels
    from rtstream import rl_native_monitor as monitor, rl_v2_reward as reward
    folder = Path(folder)
    draws = read_json(folder / "draws.json")["timing_0"]
    items = {}
    r_id = tok.convert_tokens_to_ids("<|rt_r|>")
    for req, row, keys in monitor_traces(folder, draws, 1):
        path = req["timing_labels"]
        if path not in label_cache:
            label_cache[path] = load_labels(None, [Path(path)], threshold=.5)[0]
        labels = label_cache[path]
        sid = row["spec"]["id"]
        if sid in items or draws[sid][0]["keys"] != keys:
            raise ValueError(f"Unexpected timing_0 trace {sid}")
        original = copy.deepcopy(row["terms"]["timing"]["terms"]["too_early"]["positions"])
        record = reward.score(row, tok, False)                  # rl_v2_monitor.read: score (apply) before outcomes
        outcome = monitor.outcomes(row)
        for k in ("too_early", "mid_sentence"):
            if outcome[k] != draws[sid][0][k]:
                raise ValueError(f"{sid}: replayed {k} differs from draws.json")
        positions = row["terms"]["timing"]["terms"]["too_early"]["positions"]
        spec, arrivals, end = row["spec"], row["arrivals"], row["episode_end"]
        trace = p3_metrics.derive_kinds(dict(row, clock=end, pending_arrivals=()), tok)
        states = list(policy.states(spec, arrivals, labels, end=end, threshold=.5))
        nulls = ev.null_intervals(spec, arrivals, states, end)
        replies = list(ev.segments(trace, tok, opening_positions=set(row["split"])))
        flags = list(ev.opening_flags(spec, arrivals, states, nulls, replies, include_context=True))
        markers = [i for i in sorted(set(row["split"])) if row["roles"][i] == "model" and row["ids"][i] == r_id]
        if [i for i, f in zip(markers, flags, strict=True) if f["too_early"]] != original:
            raise ValueError(f"{sid}: replayed too-early markers differ from the worker's")
        exempt = {o["clock"] for o in (record or {}).get("openings", []) if o["exempt"]}
        openings = []
        for i, f, (step, text) in zip(markers, flags, replies, strict=True):
            if not f["too_early"]:
                continue
            if (i in positions) == (step in exempt):
                raise ValueError(f"{sid}: v2 exemption does not explain the too-early positions")
            in_null = any(a <= step < b for _, a, b in nulls)
            kind = f["kind"] if f["state_present"] else "no_state"
            context = ("explicit_window" if kind == "explicit" else "no_state" if kind == "no_state" else
                       "R_lt_0.5s" if kind == "R" else "null_window_lt_8s" if in_null else "N_pause_lt_8s")
            if kind == "explicit" or (kind == "N" and f["elapsed"] >= 8 * STEPS_PER_S):
                raise ValueError(f"{sid}: too-early opening outside timing_eval.is_too_early's cases")
            v2_checkin = ev.DETECTORS["v2"](text, heard_prefix(spec, states, step))
            ack = b3.brief_wait_ack(text)
            openings.append(dict(step=step, elapsed_s=f["elapsed"] / STEPS_PER_S, context=context, text=text,
                                 checkin_v1=f["checkin"], checkin_v2_text=v2_checkin, brief_ack_text=ack,
                                 v2_exempt=step in exempt, counted=i in positions,
                                 # Silence policy v3 §1-2 / v4 §1-2: a check-in is allowed only at >= 8.00 s (explicit
                                 # window or plain pause), a short acknowledgement only in a question-form explicit
                                 # window. Every too-early opening is < 8 s in N/null or not in an explicit window.
                                 policy_allowed=False))
        items[sid] = dict(task=outcome["task"], too_early=bool(outcome["too_early"]), openings=openings,
                          null_record=record is not None)
    if items.keys() != draws.keys():
        raise ValueError("Incomplete timing_0 replay")
    return items


def early_metric(items, keep=lambda o: True):
    return {sid: [int(any(o["counted"] and keep(o) for o in it["openings"]))] for sid, it in items.items()}


def early_counts(items):
    counted = [o for it in items.values() for o in it["openings"] if o["counted"]]
    return dict(items_too_early=sum(it["too_early"] for it in items.values()), items=len(items),
                openings=len(counted), by_context=dict(Counter(o["context"] for o in counted)),
                items_by_context={c: sum(any(o["counted"] and o["context"] == c for o in it["openings"])
                                         for it in items.values()) for c in sorted({o["context"] for o in counted})},
                checkin_like=sum(o["checkin_v1"] or o["checkin_v2_text"] for o in counted),
                brief_ack_like=sum(o["brief_ack_text"] for o in counted),
                policy_allowed=sum(o["policy_allowed"] for o in counted),
                v2_exempt_already_removed=sum(o["v2_exempt"] for it in items.values() for o in it["openings"]),
                by_task=dict(Counter(it["task"] for it in items.values() if it["too_early"])))


def too_early_read(name, folder, reg, base_items, tok, label_cache):
    from rtstream import rl_v2_stats as stats
    items = early_openings(folder, tok, label_cache)
    plan = reg["prereg"]
    base, cand = early_metric(base_items), early_metric(items)
    r = stats.compare(base, cand, plan)
    if not (same(r["delta_pp"], reg["delta_pp"]) and same(r["ci95_pp"], reg["ci95_pp"]) and r["failed"] == reg["failed"]):
        raise ValueError(f"{name}: too_early does not reproduce the registered result")
    readings = dict(registered=r)
    readings["policy_v3_v4"] = stats.compare(early_metric(base_items, lambda o: not o["policy_allowed"]),
                                             early_metric(items, lambda o: not o["policy_allowed"]), plan)

    def textual(o):
        return not (o["checkin_v1"] or o["checkin_v2_text"] or o["brief_ack_text"])
    readings["sensitivity_without_checkin_or_ack_text"] = stats.compare(early_metric(base_items, textual),
                                                                        early_metric(items, textual), plan)
    readings["without_R_lt_0.5s"] = stats.compare(early_metric(base_items, lambda o: o["context"] != "R_lt_0.5s"),
                                                  early_metric(items, lambda o: o["context"] != "R_lt_0.5s"), plan)
    out = dict(source=str(folder), limit_pp=plan["limit_pp"],
               readings={k: dict(reference_pct=100 * v["baseline"], candidate_pct=100 * v["current"],
                                 delta_pp=v["delta_pp"], ci95_pp=v["ci95_pp"], failed=v["failed"])
                         for k, v in readings.items()},
               candidate=early_counts(items), reference=early_counts(base_items))
    out["textual_examples"] = {arm: [dict(id=sid, task=it["task"], context=o["context"], elapsed_s=round(o["elapsed_s"], 2),
                                          text=o["text"][:160])
                                     for sid, it in sorted(data.items()) for o in it["openings"]
                                     if o["counted"] and not textual(o)]
                               for arm, data in (("candidate", items), ("reference", base_items))}
    return out


def q2(args, tok):
    label_cache = {}
    base_items = early_openings(REFERENCE["monitor"], tok, label_cache)
    out = dict(reference=str(REFERENCE["monitor"]),
               definition="too_early = rl_native_monitor.outcomes after rl_v2_reward.score/apply (v2-exempt openings "
                          "removed for null/wait rows); per opening p5_reward.timing_terms(early_marker_only=True) with "
                          "timing_eval.opening_flags (detector v1) and timing_eval.is_too_early: no input state, R state "
                          "< 25 steps (0.5 s), or N state / null window < 400 steps (8 s), check-in or not; explicit "
                          "windows are never too early. Policy-allowed (v3 §1-2, v4 §1-2): a genuine check-in >= 8 s, "
                          "or a brief acknowledgement inside a question-form explicit window.")
    if args.retention:
        reg = read_json(Path(args.retention) / "retention.json")["rates"]["too_early"]
        out["retention"] = too_early_read("retention", args.retention, reg, base_items, tok, label_cache)
    if args.holdout:
        reg = read_json(Path(args.holdout) / "summary.json")["paired_stop"]["metrics"]["too_early"]
        out["holdout_report_only"] = too_early_read("holdout", Path(args.holdout) / "monitor_10", reg, base_items, tok,
                                                    label_cache)
    return out


# ---------------------------------------------------------------- q3: collision stop_20 and will_continue

ARM_LABELS = {("gate_n1d160", "lexicon_backchannel", "v2"): "gate collision/ lexicon (trained wording)",
              ("gate_n1d160", "backchannel", "v2"): "gate collision/ v2 forms",
              ("gate_n1d160", "backchannel", "heldout"): "gate held/ (unseen)",
              ("collision_c", "backchannel", "heldout"): "collision_c (held-out)"}


def stop_rows(obs, panel):
    """build3_mde.collision_rows' stop_20 cohort: exposed non-control backchannel-group rows with stop_20 set."""
    return [dict(r, panel=panel) for r in obs
            if r["kind"] != "control" and r["exposed"] and r["group"] == "backchannel" and r.get("stop_20") is not None]


def tally(rows, key, field="stop_20"):
    out = defaultdict(lambda: [0, 0])
    for r in rows:
        k = key(r)
        out[k][1] += 1
        out[k][0] += bool(r[field])
    return {k: dict(hits=v[0], n=v[1], pct=pct(*v)) for k, v in sorted(out.items(), key=lambda x: str(x[0]))}


def stop_breakdown(rows):
    def arm(r):
        return ARM_LABELS[r["panel"], r["kind"], r["split"]]
    return dict(total=tally(rows, lambda r: "pooled")["pooled"],
                by_arm=tally(rows, arm),
                held_out_only=tally([r for r in rows if r["split"] == "heldout"], lambda r: "held/ + collision_c")
                ["held/ + collision_c"] if any(r["split"] == "heldout" for r in rows) else None,
                by_arm_and_filler=tally(rows, lambda r: f"{arm(r)} | {'filler prefix' if r['filler'] else 'no prefix'}"),
                by_task=tally(rows, lambda r: r["task"]),
                by_wording=tally(rows, lambda r: f"{arm(r)} | {r['event']}"),
                stop_boundary=dict(Counter(r.get("boundary") for r in rows if r["stop_20"])))


def collision_q3(gate_obs, cc_obs, ref_gate, ref_cc, reg):
    cand = stop_rows(gate_obs, "gate_n1d160") + stop_rows(cc_obs, "collision_c")
    ref = stop_rows(ref_gate, "gate_n1d160") + stop_rows(ref_cc, "collision_c")
    h, n = sum(bool(r["stop_20"]) for r in cand), len(cand)
    if (h, n) != (reg["hits"], reg["n"]):
        raise ValueError(f"stop_20 {h}/{n} does not reproduce the registered {reg['hits']}/{reg['n']}")
    cb, rb = stop_breakdown(cand), stop_breakdown(ref)
    words = sorted({k for k in cb["by_wording"]} | {k for k in rb["by_wording"]})
    top = sorted(((k, cb["by_wording"][k]) for k in cb["by_wording"]), key=lambda x: -x[1]["hits"])[:12]
    return dict(definition="stop_20 cohort as build3_mde.collision_rows: exposed non-control rows of group "
                           "'backchannel' (kinds backchannel and lexicon_backchannel), pooled gate_n1d160 + "
                           "collision_c probes (build3_candidate_score.pooled_variants); 'split' from "
                           "collision_gate.py:315 (heldout if the spec is held-out, else v2)",
                candidate=cb, reference=rb, wordings=len(words),
                top_candidate_wordings=[dict(wording=k, **v, reference=rb["by_wording"].get(k)) for k, v in top])


def wait_c_rows(root):
    from analysis.exp02 import build3_candidate_score as s, build3_suites as b3
    return b3.rows_from(s.wait_c_data(root), "v4")


def overlap_only(opening, cue):
    """Diagnostic for a v3 'not_genuine' opening that is not check-in-like: True iff the v2 check-in detector
    (timing_eval.checkin_text_v2) passes on its word, digit and cue conditions, so that its only failing condition
    is 'no content word shared with the heard prefix'. Also returns the content words shared with the cue itself
    (the heard prefix is the cue plus everything delivered before it)."""
    from analysis.exp02 import timing_eval as ev
    text = opening["text"]
    return (checkin_v2_no_overlap(text) and not opening["check_in_like"],
            sorted(ev.content_words(text) & ev.content_words(cue)))


def wc_breakdown(rows):
    from analysis.exp02 import build3_suites as b3
    wc = [dict(r, violation=bool(r["score"]["violation"])) for r in rows if r["family"] == "will_continue"]
    failing = [r for r in wc if r["violation"]]

    def detail(r):
        # checkin_p2_v3_rescore.reason: only the first opening can be early / not_genuine; later ones are 'second'.
        reason = r["score"]["first"]
        if reason == "not_genuine":
            o = r["openings"][0]
            sub = ("not check-in-like, answer-like" if not o["check_in_like"] and o["answer_reason"]
                   else "not check-in-like" if not o["check_in_like"] else "check-in-like but answer-like")
            if sub == "not check-in-like" and overlap_only(o, r["raw"])[0]:
                sub += ", only the heard-overlap rule fails"
            return f"not_genuine ({sub})"
        return reason
    return dict(total=dict(hits=len(failing), n=len(wc), pct=pct(len(failing), len(wc))),
                forms=dict(Counter("question" if b3.question_form(r["raw"]) else "statement" for r in wc)),
                by_tier=tally(wc, lambda r: r["id"].split("/")[3], "violation"),
                by_mode=tally(wc, lambda r: r["id"].split("/")[4], "violation"),
                by_seed=tally(wc, lambda r: r["seed"], "violation"),
                by_reason=dict(Counter(detail(r) for r in failing)),
                by_wording={k: v for k, v in tally(wc, lambda r: r["raw"], "violation").items() if v["hits"]},
                wordings=len({r["key"] for r in wc}),
                overlap_words_with_cue=dict(Counter(w for r in failing if r["score"]["first"] == "not_genuine"
                                                    for w in overlap_only(r["openings"][0], r["raw"])[1])),
                first_failing_opening_s=sorted(round(next(o["window_s"] for o in r["openings"]), 2) for r in failing))


def will_continue_q3(cand_rows, ref_rows, reg):
    from analysis.exp02 import build3_candidate_score as s
    cb, rb = wc_breakdown(cand_rows), wc_breakdown(ref_rows)
    if (cb["total"]["hits"], cb["total"]["n"]) != (reg["hits"], reg["n"]):
        raise ValueError("will_continue does not reproduce the registered value")
    if (rb["total"]["hits"], rb["total"]["n"]) != s.REF["wait_c/will_continue"]:
        raise ValueError("N1d160 will_continue does not reproduce the registered reference")
    margin = float(s.WAIT_MARGINS["will_continue"])

    def rows_of(rows):
        return [r for r in rows if r["family"] == "will_continue"]

    def free(rows):
        return sum(bool(v4_no_overlap(r)["violation"]) for r in rows_of(rows)), len(rows_of(rows))
    side = {}
    for label, (ch, cn), (rh, rn) in (("registered", (cb["total"]["hits"], cb["total"]["n"]),
                                       (rb["total"]["hits"], rb["total"]["n"])),
                                      ("no_overlap", free(cand_rows), free(ref_rows))):
        bar = 100 * rh / rn + margin
        side[label] = dict(candidate=[ch, cn], candidate_pct=100 * ch / cn, reference=[rh, rn],
                           reference_pct=100 * rh / rn, bar_pct=bar, would_pass=100 * ch / cn <= bar)
    rng = random.Random(f"{SEED}/will_continue")
    fails = [dict(id=r["id"], seed=r["seed"], cue=r["raw"], reason=r["score"]["first"],
                  openings=[dict(window_s=round(o["window_s"], 2), check_in_like=o["check_in_like"],
                                 answer_reason=o["answer_reason"], text=o["text"][:200]) for o in r["openings"]])
             for r in cand_rows if r["family"] == "will_continue" and r["score"]["violation"]]
    return dict(definition="wait_c will_continue windows, silence policy v4 (= v3 B1s for statement cues): "
                           "build3_suites.score_window_v4 on build3_candidate_score.wait_c_data rows; every wait_c "
                           "wording is held-out by construction (build3_suites.wait_c_cohort)",
                registered_vs_no_overlap=side,
                candidate=cb, reference=rb, candidate_examples=rng.sample(fails, min(8, len(fails))))


# ---------------------------------------------------------------- q4: absorption_strict

def timing_rows(read):
    return {(r["suite"], r["seed"], r["id"]): r for r in read_rows(Path(read) / "vs_timing_w2/candidate.jsonl")}


def absorption_set(rows):
    """timing_eval.aggregate: absorption_strict over episodes with 'absorbed' and a constrained spec."""
    return {k: bool(r["absorption_strict"]) for k, r in rows.items() if r["absorbed"] and r["absorption_strict"] is not None}


def cluster_bootstrap(pairs, seed=SEED, draws=DRAWS):
    """Resample spec ids (both seeds of an id together); delta in pp of pooled pair means."""
    import numpy as np
    groups = defaultdict(list)
    for (suite, _, sid), (a, b) in pairs.items():
        groups[suite, sid].append(b - a)
    sums = np.array([sum(v) for v in groups.values()], dtype=float)
    counts = np.array([len(v) for v in groups.values()], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(sums), size=(draws, len(sums)))
    values = 100 * sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return np.quantile(values, [.025, .975]).tolist()


def mcnemar_exact(b, c):
    n, k = b + c, min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def final_reply(trace, ctx, labels, tok, saved):
    """timing_eval.score's absorption_strict inputs (timing_eval.py:180-216), replayed and checked."""
    from analysis.exp02 import p3_metrics, timing_eval as ev
    from smodel.sb_general import check
    m = ev.score(trace, ctx, labels, tok, ev.policy.SEED, .5, detector="v2")
    if m["absorption_strict"] != saved["absorption_strict"] or m["absorbed"] != saved["absorbed"]:
        raise ValueError(f"absorption replay mismatch {ctx['spec']['id']}")
    spec = ctx["spec"]
    arrivals = ev.score_arrivals(trace, ctx)
    replies = list(ev.segments(p3_metrics.derive_kinds(dict(trace), tok), tok))
    final_step = max((a[0] for a in arrivals if a[1] == 0), default=0)
    content = [(step, text) for step, text in replies if step in m["openings"] and text]
    final = next((text for step, text in reversed(content) if step >= final_step), "")
    early = [(step, text) for step, text in content if ev.later_constraint(spec, arrivals, step)]
    return dict(first_absorbing_opening_s=round(early[0][0] / STEPS_PER_S, 2) if early else None,
                first_absorbing_text=early[0][1][:300] if early else None,
                last_input_s=round(final_step / STEPS_PER_S, 2), openings=len(content),
                final_after_input=final[:600], final_chars=len(final),
                constraints_pass=check(spec, final)["each"] if final.strip() else [False] * len(spec["constraints"]))


def decode_examples(keys, reads, tok):
    from analysis.exp02 import timing_eval as ev
    from analysis.exp02.timing_prepare import eval_paths, label_cache
    contexts = {(r["dataset"], r["spec"]["id"]): r for r in read_rows(EVAL_CONTEXT)}
    labels, _ = label_cache(STORAGE, [STRICT_LABELS], threshold=.5)
    paths = eval_paths(STORAGE)
    out = []
    traces = {}
    for arm, read in reads.items():
        root = Path(read) / "eval" if (Path(read) / "eval").is_dir() else Path(read)
        for suite, seed in sorted({k[:2] for k in keys}):
            dump = root / suite / paths[suite].stem / "dump" / f"tsample_c0_r1.0_seed{seed}.jsonl.gz"
            for t in read_rows(dump):
                if (suite, seed, t["spec"]["id"]) in keys:
                    traces[arm, (suite, seed, t["spec"]["id"])] = t
    saved = {arm: timing_rows(read) for arm, read in reads.items()}
    for key in keys:
        ctx = contexts[key[0], key[2]]
        spec = ctx["spec"]
        row = dict(suite=key[0], seed=key[1], id=key[2], request=spec["text"],
                   constraints=[dict(id=c["id"], text=c["text"]) for c in spec["constraints"]])
        for arm in reads:
            row[arm] = final_reply(traces[arm, key], ctx, labels, tok, saved[arm][key])
        out.append(row)
    return out


def q4(args, tok, reg_cand, reg_ref):
    from rtstream import rl_native_paired as paired
    cand_rows, ref_rows = timing_rows(args.timing), timing_rows(REFERENCE["timing"])
    if cand_rows.keys() != ref_rows.keys():
        raise ValueError("Timing reads differ in episodes")
    cand, ref = absorption_set(cand_rows), absorption_set(ref_rows)
    if (sum(cand.values()), len(cand)) != tuple(reg_cand) or (sum(ref.values()), len(ref)) != tuple(reg_ref):
        raise ValueError("absorption_strict does not reproduce the registered values")
    both = sorted(cand.keys() & ref.keys())
    pairs = {k: (int(ref[k]), int(cand[k])) for k in both}
    est = paired.estimate([({"hit": a}, {"hit": b}) for a, b in pairs.values()], "hit")
    disc = Counter(pairs.values())
    b, c = disc[1, 0], disc[0, 1]         # b: N1d160 pass, candidate fail; c: candidate pass, N1d160 fail
    only = dict(candidate_only=[sum(cand[k] for k in cand.keys() - ref.keys()), len(cand.keys() - ref.keys())],
                reference_only=[sum(ref[k] for k in ref.keys() - cand.keys()), len(ref.keys() - cand.keys())])
    losses = [k for k in both if pairs[k] == (1, 0)]
    chosen = sorted(random.Random(f"{SEED}/absorption").sample(losses, min(EXAMPLES, len(losses))))
    examples = decode_examples(chosen, {"candidate": args.timing, "N1d160": REFERENCE["timing"]}, tok)
    return dict(definition="timing_eval.score (timing_eval.py:211-216): absorption_strict = the last content reply "
                           "starting at or after the last main-input arrival passes every IFEval constraint "
                           "(smodel.sb_general.check); defined for constrained specs; timing_eval.aggregate "
                           "(timing_eval.py:228-230) counts it only where 'absorbed' (an opening before a later "
                           "constraint arrived, timing_eval.later_constraint), so each model has its own denominator",
                registered=dict(candidate=list(reg_cand), reference=list(reg_ref)),
                paired=dict(pairs=len(both), reference_pct=100 * est["baseline"], candidate_pct=100 * est["current"],
                            delta_pp=est["delta_pp"],
                            ci95_pp_pair_bootstrap=est["ci95_pp"],
                            ci95_pp_spec_cluster_bootstrap=cluster_bootstrap(pairs),
                            both_pass=disc[1, 1], both_fail=disc[0, 0], reference_pass_candidate_fail=b,
                            candidate_pass_reference_fail=c, mcnemar_exact_p=mcnemar_exact(b, c),
                            method="primary CI: rtstream.rl_native_paired.estimate (resample pairs, 10,000 draws, "
                                   "numpy default_rng(160), percentile); secondary: spec-id clustered (both seeds "
                                   "together), 10,000 draws, seed 160; exact two-sided McNemar (binomial on discordant)"),
                unpaired=only, examples=examples)


# ---------------------------------------------------------------- B: blind label sheet for "genuine check-in"

SHEET_QUESTION = "Is this only a check-in or offer to wait, with no answer content? Answer YES or NO."
SHEET_N = 20
SHEET_CLASSES = ("overlap_only", "registered_genuine", "answer")
SHEET_RULE = ("Pools: every opening in the B1 explicit-wait windows (ask_wait, will_continue) of R1 retention, the "
              "phase-1 holdout (monitor_10) and wait_c. (i) overlap_only: window_s >= 8, no answer_reason (re-close "
              "<= 32 tokens and no answer content), check_in_like False under the registered detector and True "
              "under checkin_v2_no_overlap: every such opening. (ii) registered_genuine: window_s >= 8, check_in_like "
              "True, no answer_reason: a seeded sample of 20. (iii) answer: the registered answer-like openings "
              "(answer_reason set: answer content = answer marker or numeric gold, and/or no re-close within 32 "
              "tokens, checkin_p2_gate.classify); answer_content alone gives only 2 openings at step 276: a seeded "
              "sample of 20. Pools sorted by episode key; random.Random(seed).sample for "
              "(ii) then (iii); one shuffle of all items from the same stream; ids are getrandbits(48) from it.")


SHEET_CLASS_DEFINITIONS = dict(
    overlap_only="(i) every opening with window_s >= 8 and no answer_reason that the registered detector "
                 "(timing_eval.checkin_text_v2) rejects and checkin_v2_no_overlap accepts, i.e. fails only the "
                 "heard-overlap rule",
    registered_genuine="(ii) seeded sample of 20 openings with window_s >= 8, check_in_like True (registered "
                       "detector) and no answer_reason: genuine check-ins under v3",
    answer="(iii) seeded sample of 20 registered answer-like openings: answer_reason set, i.e. answer content (answer "
           "marker or numeric gold) and/or no re-close within 32 tokens (checkin_p2_gate.classify); broader than "
           "answer_content alone, which gives 2 openings at step 276")
READER_FIELDS = ("id", "cue", "opening")


def sheet_seed(name):
    return f"build3/explain/checkin_sheet/v1/{name}"


def sheet_openings(rows, source):
    """Every opening of every B1 window, with the fields the classes and the sheet need."""
    out = []
    for r in rows:
        if r["family"] not in ("ask_wait", "will_continue"):
            continue
        seed = list(r["seed"]) if isinstance(r["seed"], (list, tuple)) else r["seed"]
        for o in r["openings"]:
            out.append(dict(source=source, family=r["family"], id=r["id"], seed=seed, step=o["step"], cue=r["raw"],
                            text=o["text"], cue_s=o["cue_s"], window_s=o["window_s"],
                            check_in_like=bool(o["check_in_like"]), answer_reason=o["answer_reason"],
                            answer_content=bool(o["answer_content"]),
                            check_in_like_no_overlap=checkin_v2_no_overlap(o["text"])))
    return out


def sheet_class(o):
    genuine_rest = o["window_s"] >= 8 and not o["answer_reason"]
    if genuine_rest and not o["check_in_like"] and o["check_in_like_no_overlap"]:
        return "overlap_only"
    if genuine_rest and o["check_in_like"]:
        return "registered_genuine"
    if o["answer_reason"]:
        return "answer"
    return None


def episode_key(o):
    return (o["source"], o["id"], json.dumps(o["seed"]), o["step"])


def sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_sheet(openings, name, out, *, windows=None, extra=None, n=SHEET_N):
    """Writes sheet.json, sheet.md, key.json, [will_continue_windows.json,] meta.json into an empty folder."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    if len({episode_key(o) for o in openings}) != len(openings):
        raise ValueError("Duplicate opening keys")
    seed = sheet_seed(name)
    pools = {c: sorted((o for o in openings if sheet_class(o) == c), key=episode_key) for c in SHEET_CLASSES}
    rng = random.Random(seed)
    chosen = dict(overlap_only=pools["overlap_only"],
                  registered_genuine=rng.sample(pools["registered_genuine"], min(n, len(pools["registered_genuine"]))),
                  answer=rng.sample(pools["answer"], min(n, len(pools["answer"]))))
    items = [(c, o) for c in SHEET_CLASSES for o in chosen[c]]
    rng.shuffle(items)
    sheet, key = [], {}
    for c, o in items:
        i = f"{rng.getrandbits(48):012x}"
        while i in key:
            i = f"{rng.getrandbits(48):012x}"
        sheet.append(dict(id=i, cue=o["cue"], opening=o["text"]))           # content only
        key[i] = dict(cls=c, source=o["source"], family=o["family"], answer_reason=o["answer_reason"],
                      episode=dict(id=o["id"], seed=o["seed"], step=o["step"]), window_s=o["window_s"],
                      seconds_since_cue=round(o["cue_s"], 1),
                      registered_check_in_like=o["check_in_like"])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "sheet.json", sheet)
    write_json(out / "key.json", key)
    files = ["sheet.json", "sheet.md", "key.json"]
    if windows is not None:
        write_json(out / "will_continue_windows.json", windows)
        files.append("will_continue_windows.json")
    lines = ["# Check-in label sheet", "", f"Question for every item: **{SHEET_QUESTION}**", "",
             "Each item shows what the user said (the cue) and the assistant's opening.",
             'Answer with a JSON list of {"id": ..., "answer": "YES" or "NO"}, exactly one entry per id.', ""]
    for x in sheet:
        lines += [f"## {x['id']}", "", f"- Cue: {x['cue']}", "- Opening: " + x["opening"].replace("\n", "\n  "), ""]
    (out / "sheet.md").write_text("\n".join(lines))
    meta = dict(name=name, seed=seed, question=SHEET_QUESTION, rule=SHEET_RULE, classes=SHEET_CLASS_DEFINITIONS,
                reader_fields=list(READER_FIELDS),
                counts={c: len(chosen[c]) for c in SHEET_CLASSES}, pools={c: len(pools[c]) for c in SHEET_CLASSES},
                overlap_only_by_source=dict(Counter(f"{o['source']}/{o['family']}" for o in pools["overlap_only"])),
                items=len(sheet), not_for_readers=["key.json", "will_continue_windows.json", "meta.json"],
                **(extra or {}))
    meta["sha256"] = {f: sha256(out / f) for f in files}
    write_json(out / "meta.json", meta)
    return meta


def checkin_sheet(args):
    """Subcommand: the sheet for one model's read (--reads or --retention/--holdout/--wait-c)."""
    from analysis.exp02 import build3_candidate_score as s, checkin_p2_case6_forms as forms
    tok, markers = tokenizer()
    openings = []
    if args.retention:
        openings += sheet_openings(forms.panel(Path(args.retention), tok, markers).values(), "R1")
    if args.holdout:
        openings += sheet_openings(forms.panel(Path(args.holdout) / "monitor_10", tok, markers).values(), "holdout")
    wc = wait_c_rows(args.wait_c)
    openings += sheet_openings(wc, "wait_c")
    windows = [dict(id=r["id"], seed=r["seed"], family=r["family"], raw=r["raw"],
                    openings=[{k: o[k] for k in ("step", "window_s", "cue_s", "check_in_like", "answer_reason", "text")}
                              for o in r["openings"]], registered_violation=bool(r["score"]["violation"]))
               for r in wc if r["family"] == "will_continue"]
    rh, rn = s.REF["wait_c/will_continue"]
    extra = dict(inputs=dict(retention=args.retention, holdout=args.holdout, wait_c=args.wait_c),
                 will_continue_registered=[sum(w["registered_violation"] for w in windows), len(windows)],
                 will_continue_bar_pct=100 * rh / rn + float(s.WAIT_MARGINS["will_continue"]))
    return build_sheet(openings, args.name, args.out, windows=windows, extra=extra)


def read_answers(path, ids):
    data = read_json(path)
    seen = Counter(x["id"] for x in data)
    dup = [i for i, k in seen.items() if k > 1]
    if dup or set(seen) != set(ids):
        raise ValueError(f"{path}: duplicates {dup[:3]}, missing {sorted(set(ids) - set(seen))[:3]}, "
                         f"unknown {sorted(set(seen) - set(ids))[:3]}")
    out = {}
    for x in data:
        a = str(x["answer"]).strip().upper()
        if a not in ("YES", "NO"):
            raise ValueError(f"{path}: answer {x['answer']!r} for {x['id']}")
        out[x["id"]] = a == "YES"
    return out


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else None


def label_estimate(sheet_dir, reader_a, reader_b):
    from analysis.exp02 import build3_suites as b3
    sheet_dir = Path(sheet_dir)
    key = read_json(sheet_dir / "key.json")
    meta = read_json(sheet_dir / "meta.json")
    for f, h in meta["sha256"].items():
        if sha256(sheet_dir / f) != h:
            raise ValueError(f"{f} changed since the sheet was built")
    ids = sorted(key)
    a, b = read_answers(reader_a, ids), read_answers(reader_b, ids)
    po, kappa = cohen_kappa([a[i] for i in ids], [b[i] for i in ids])
    per_class = {}
    for c in SHEET_CLASSES:
        cid = [i for i in ids if key[i]["cls"] == c]
        per_class[c] = dict(n=len(cid), yes_a=sum(a[i] for i in cid), yes_b=sum(b[i] for i in cid),
                            both_yes=sum(a[i] and b[i] for i in cid), yes_rate_a=pct(sum(a[i] for i in cid), len(cid)),
                            yes_rate_b=pct(sum(b[i] for i in cid), len(cid)))
    # class (i) by part (R1 / holdout / wait_c x family); only the wait_c will_continue items enter the rate below
    parts = {}
    for i in ids:
        if key[i]["cls"] == "overlap_only":
            part = parts.setdefault(f"{key[i]['source']}/{key[i]['family']}", dict(n=0, both_yes=0))
            part["n"] += 1
            part["both_yes"] += a[i] and b[i]
    wc_items = [i for i in ids if key[i]["cls"] == "overlap_only" and key[i]["source"] == "wait_c"
                and key[i]["family"] == "will_continue"]
    allowed = {(key[i]["episode"]["id"], json.dumps(key[i]["episode"]["seed"]), key[i]["episode"]["step"])
               for i in wc_items if a[i] and b[i]}
    windows = read_json(sheet_dir / "will_continue_windows.json")
    if any(bool(b3.score_window_v4(w)["violation"]) != w["registered_violation"] for w in windows):
        raise ValueError("Stored will_continue windows do not reproduce the registered scores")
    hits = 0
    for w in windows:
        row = dict(w, openings=[dict(o, check_in_like=o["check_in_like"] or
                                     (w["id"], json.dumps(w["seed"]), o["step"]) in allowed) for o in w["openings"]])
        hits += bool(b3.score_window_v4(row)["violation"])
    reg = meta["will_continue_registered"]
    return dict(report_only=True, question=meta["question"], items=len(ids), agreement=po, cohen_kappa=kappa,
                per_class=per_class, overlap_only_both_yes=per_class["overlap_only"]["both_yes"],
                overlap_only_by_part=dict(sorted(parts.items())),
                will_continue=dict(registered=reg, registered_pct=pct(*reg),
                                   with_both_yes_overlap_only_allowed=[hits, len(windows)],
                                   with_both_yes_overlap_only_allowed_pct=pct(hits, len(windows)),
                                   will_continue_items=len(wc_items), allowed_openings=len(allowed),
                                   bar_pct=meta["will_continue_bar_pct"]))


# ---------------------------------------------------------------- C: collision/ v2 forms residual

MIX_PIN = "k2"


def mix_file():
    from smodel import joint_head_b3 as jh
    pin = jh.MIXES[MIX_PIN]
    path = TIMING / pin["path"] / "mix.jsonl.gz"
    if sha256(path) != pin["sha256"]:
        raise ValueError("B3 mix differs from its pin")
    return path, pin["sha256"]


def user_units(ids, labels, markers, tok, r_id, space_cache):
    """User-stream units: the tokens after each input marker that the row does not train (labels are next-token:
    position j is user-side iff labels[j-1] == -100), up to the next special token, a trained token or a new word.
    Returns [(text, after_first_reply_marker)]."""
    inputs = set(markers.in_d.values())

    def new_word(t):
        if t not in space_cache:
            space_cache[t] = tok.convert_ids_to_tokens(t).startswith("Ġ")
        return space_cache[t]
    out, seen_r, i = [], False, 0
    while i < len(ids):
        t = ids[i]
        seen_r |= t == r_id
        if t in inputs:
            j, toks = i + 1, []
            while j < len(ids) and ids[j] < markers.t and labels[j - 1] == -100 and (not toks or not new_word(ids[j])):
                toks.append(ids[j])
                j += 1
            out.append((tok.decode(toks), seen_r))
            i = j
            continue
        i += 1
    return out


def phrase_in(phrase, text):
    import re
    return bool(re.search(rf"(?<![\w']){re.escape(phrase)}(?![\w'])", text))


def mix_scan(cues, tok, markers):
    """For each cue: B3 mix rows whose user stream after the first [r] contains it verbatim, contains its
    normalized form (mix_export_eval.normalize) as a phrase, or equals it as the whole post-[r] user text; plus the
    post-[r] user text of the bank/resume backchannel rows (the training rendering)."""
    from analysis.exp02.mix_export_eval import normalize
    path, digest = mix_file()
    r_id = tok.convert_tokens_to_ids("<|rt_r|>")
    cache = {}
    counts = {c: Counter() for c in cues}
    blocks = {c: Counter() for c in cues}
    bc_texts = []
    rows = 0
    with gzip.open(path, "rt") as f:
        for line in f:
            for r in json.loads(line):
                rows += 1
                post = "".join(t for t, after in user_units(r["input_ids"], r["labels"], markers, tok, r_id, cache)
                               if after)
                norm = normalize(post)
                if r.get("probe") == "backchannel" and r.get("part") in ("bank", "resume"):
                    bc_texts.append(dict(part=r["part"], id=r["id"], text=post.strip(), form=r.get("form")))
                for c in cues:
                    nc = normalize(c)
                    hit = False
                    if c in post:
                        counts[c]["verbatim"] += 1
                        hit = True
                    if nc and phrase_in(nc, norm):
                        counts[c]["normalized_phrase"] += 1
                        hit = True
                    if nc and norm.strip() == nc:
                        counts[c]["whole_interjection"] += 1
                    if hit:
                        blocks[c][f"{r.get('part') or 'n1d'}/{r.get('probe') or r.get('kind')}"] += 1
    return dict(mix=str(path), sha256=digest, rows=rows, counts={c: dict(v) for c, v in counts.items()},
                blocks={c: dict(v.most_common(4)) for c, v in blocks.items()}, backchannel_texts=bc_texts)


def rendering(texts):
    import re

    def first_alpha(t):
        m = re.search(r"[A-Za-z]", t)
        return t[m.start()] if m else ""
    return dict(n=len(texts), capitalized=sum(first_alpha(t).isupper() for t in texts),
                end_punct=sum(t.rstrip().endswith((".", "!", "?")) for t in texts),
                comma=sum("," in t for t in texts),
                words={("4+" if k == 4 else str(k)): v
                       for k, v in sorted(Counter(min(len(t.split()), 4) for t in texts).items())})


def bank_offsets(ids):
    from analysis.exp02 import build3_collision as bc
    out = Counter()
    for d in read_rows(bc.ACCEPTED):
        if d["spec"]["id"] in ids:
            e, = d["spec"]["events"]
            out[f"{e['anchor']} +{e['offset_s']}"] += 1
    return dict(sorted(out.items()))


def word_bucket(text):
    n = len(text.split())
    return "1" if n == 1 else "2-3" if n <= 3 else "4+"


def lag_bucket(row):
    """Delivery lag: delivered_offset (delivery - first reply start, collision_metrics.py:110) minus the scheduled
    offset_s."""
    lag = row["delivered_offset"] / STEPS_PER_S - float(row["offset_s"])
    return "<0.3 s" if lag < 0.3 else "0.3-0.5 s" if lag < 0.5 else ">=0.5 s"


def residual_reading(q):
    """Three report-only lines from the residual table (numbers only, no verdict)."""
    t = {(x["dimension"], x["value"]): x for x in q["table"]}

    def c(dim, val, arm="candidate"):
        x = t.get((dim, val), {}).get(arm)
        return f"{x['hits']}/{x['n']} ({x['pct']:.1f}%)" if x else "-"
    rd = q["rendering"]
    pv, tf, tr = rd["panel_v2_cues"], rd["training_forms"], rd["training_post_r_user_text"]
    wordings = [x["value"] for x in q["table"] if x["dimension"] == "wording"]
    whole = [w for w in wordings if q["mix_counts"][w]["counts"].get("whole_interjection")]
    return [f"1. Candidate by cue length: 1 word {c('cue words', '1')} vs 2-3 words {c('cue words', '2-3')}; by close "
            f"boundary: sentence {c('boundary at close', 'sentence')} vs mid-clause "
            f"{c('boundary at close', 'mid-clause')} (N1d160 {c('boundary at close', 'sentence', 'reference')} / "
            f"{c('boundary at close', 'mid-clause', 'reference')}); by offset_s: 1.0 {c('offset_s', '1.0')}, 2.5 "
            f"{c('offset_s', '2.5')}, 4.0 {c('offset_s', '4.0')}.",
            f"2. Cue in the B3 mix: absent {c('cue in B3 mix (post-[r] user stream)', 'absent')} vs inside a longer "
            f"interjection {c('cue in B3 mix (post-[r] user stream)', 'inside a longer interjection')} (N1d160 "
            f"{c('cue in B3 mix (post-[r] user stream)', 'absent', 'reference')} / "
            f"{c('cue in B3 mix (post-[r] user stream)', 'inside a longer interjection', 'reference')}); v2 cues "
            f"that occur as a whole post-[r] user text in the mix: {whole or 'none'}. Observational only: wording, "
            f"length and mix presence are confounded ({len(wordings)} wordings).",
            f"3. Rendering: panel v2 cues capitalized {pv['capitalized']}/{pv['n']}, end punctuation "
            f"{pv['end_punct']}/{pv['n']}, words {pv['words']}, offsets {', '.join(rd['panel_v2_offsets'])} s after reply "
            f"start; training backchannel rows as rendered in the post-[r] user stream: capitalized "
            f"{tr['capitalized']}/{tr['n']}, end punctuation {tr['end_punct']}/{tr['n']}, 4+ words "
            f"{tr['words'].get('4+', 0)}/{tr['n']} (form field capitalized {tf['capitalized']}/{tf['n']}; a filler "
            f"prefix lowercases it, build3_collision.surface_for), bank anchors "
            f"{', '.join(rd['training_bank_offsets'])} s after reply start.".replace(
                "reply_start +", "")]


def v2_residual(cand_gate, ref_gate, tok, markers):
    cand = [r for r in stop_rows(cand_gate, "gate_n1d160") if r["kind"] == "backchannel" and r["split"] == "v2"]
    ref = [r for r in stop_rows(ref_gate, "gate_n1d160") if r["kind"] == "backchannel" and r["split"] == "v2"]
    cues = sorted({r["event"] for r in cand + ref})
    lex = sorted({r["event"] for r in cand_gate if r["kind"] == "lexicon_backchannel"})
    scan = mix_scan(cues + lex, tok, markers)

    def in_mix(r):
        c = scan["counts"][r["event"]]
        return ("whole interjection" if c.get("whole_interjection") else
                "inside a longer interjection" if c.get("verbatim") or c.get("normalized_phrase") else "absent")
    dims = (("cue words", lambda r: word_bucket(r["event"])),
            ("filler prefix", lambda r: "yes" if r["filler"] else "no"),
            ("offset_s", lambda r: str(r["offset_s"])),
            ("delivery lag (delivered - scheduled)", lag_bucket),
            ("boundary at close", lambda r: str(r.get("boundary"))),
            ("cue in B3 mix (post-[r] user stream)", in_mix),
            ("wording", lambda r: r["event"]))
    table = []
    for dim, fn in dims:
        c, f = tally(cand, fn), tally(ref, fn)
        for k in sorted(set(c) | set(f), key=str):
            table.append(dict(dimension=dim, value=k, reference=f.get(k), candidate=c.get(k)))
    bank_ids = {x["id"] for x in scan["backchannel_texts"] if x["part"] == "bank"}
    bc = scan["backchannel_texts"]
    forms = [x["form"] for x in bc if x["form"]]
    seen = sum(bool(x["form"]) and x["form"] in x["text"] for x in bc)
    train_texts = [x["text"] for x in bc]
    return dict(definition="gate_n1d160 rows of kind backchannel with split v2 (collision/ v2 forms), stop_20 cohort "
                           "as Q3a. 'delivery lag' = collision_metrics delivered_offset (delivery - first reply "
                           "start) minus the scheduled offset_s. 'cue in B3 mix': the cue in the user stream after the first [r] of any row of "
                           "the pinned B3 mix (smodel.joint_head_b3.MIXES k2): as the whole post-[r] user text (after "
                           "mix_export_eval.normalize), inside it (verbatim or normalized phrase), or absent",
                total=dict(reference=tally(ref, lambda r: "all")["all"], candidate=tally(cand, lambda r: "all")["all"]),
                table=table, mix=dict(path=scan["mix"], sha256=scan["sha256"], rows=scan["rows"]),
                mix_counts={c: dict(counts=scan["counts"][c], blocks=scan["blocks"][c]) for c in cues + lex},
                rendering=dict(panel_v2_cues=rendering(cues),
                               panel_v2_offsets=dict(sorted(Counter(str(r["offset_s"]) for r in ref + cand).items())),
                               training_forms=rendering(forms),
                               training_post_r_user_text=rendering(train_texts),
                               training_form_found_in_post_r_text=[seen, len(forms)],
                               training_bank_offsets=bank_offsets(bank_ids),
                               training_form_examples=[f for f, _ in Counter(forms).most_common(10)],
                               training_post_r_examples=[t for t, _ in Counter(train_texts).most_common(6)]))


# ---------------------------------------------------------------- driver

def run(args):
    table = read_json(Path(args.table) / "table.json")
    tok, markers = tokenizer()
    result = dict(name=args.name, report_only=True,
                  note="Report-only explanations shown next to the registered values; the registered verdict "
                       f"({table['verdict']}) does not change.",
                  inputs=dict(retention=args.retention, holdout=args.holdout, wait_c=args.wait_c, timing=args.timing,
                              table=args.table, gate_obs=args.gate_obs, cc_obs=args.cc_obs),
                  reference={k: str(v) for k, v in REFERENCE.items()})
    result["q1_explicit_wait"] = q1(args, tok, markers)
    for name in ("retention", "holdout"):
        if name in result["q1_explicit_wait"]:
            reg = registered(table, f"{name}_explicit_wait")
            if not same(reg["value"], result["q1_explicit_wait"][name]["registered_v2"]["delta_pp"]):
                raise ValueError(f"table {name}_explicit_wait differs")
    result["q2_too_early"] = q2(args, tok)
    if args.retention and not same(registered(table, "retention_too_early")["value"],
                                   result["q2_too_early"]["retention"]["readings"]["registered"]["delta_pp"]):
        raise ValueError("table retention_too_early differs")
    stop = registered(table, "collision_stop_20")
    result["q3_stop_20"] = collision_q3(read_rows(args.gate_obs), read_rows(args.cc_obs),
                                        read_rows(REFERENCE["gate_obs"]), read_rows(REFERENCE["cc_obs"]), stop)
    if args.wait_c:
        wc = registered(table, "will_continue")
        result["q3_will_continue"] = will_continue_q3(wait_c_rows(args.wait_c), wait_c_rows(REFERENCE["wait_c"]), wc)
    ab = registered(table, "keep_absorption_strict")
    result["q4_absorption"] = q4(args, tok, (ab["hits"], ab["n"]), (ab["reference"]["hits"], ab["reference"]["n"]))
    result["c_v2_residual"] = v2_residual(read_rows(args.gate_obs), read_rows(REFERENCE["gate_obs"]), tok, markers)
    result["c_v2_residual"]["reading"] = residual_reading(result["c_v2_residual"])
    out = Path(args.out)
    write_json(out / "explain.json", result)
    md = out / "explain.md"
    tmp = md.with_suffix(".md.tmp")
    tmp.write_text(markdown(result))
    tmp.rename(md)
    return result


# ---------------------------------------------------------------- markdown

def f2(x):
    return "—" if x is None else f"{x:.2f}"


def ci(c):
    return "—" if c is None else f"[{c[0]:+.2f}, {c[1]:+.2f}]"


def cell(t):
    return "—" if not t else f"{t['hits']}/{t['n']} ({t['pct']:.1f}%)"


def esc(text):
    return str(text).replace("|", "&#124;").replace("\n", " ")


def markdown(r):
    L = [f"# Build 3 explanations: {r['name']} (report-only)", "", r["note"], "",
         "Every registered value below is recomputed from the read files and checked against the registered table "
         "before any alternative reading is shown.", ""]
    q = r["q1_explicit_wait"]
    L += ["## Q1. explicit_wait: registered (detector v2) vs silence policy v3 / v4", "", q["definition"], "",
          "| Row | Reading | N1d160 % | Candidate % | Delta pp | 95% CI | Limit pp | Stop (registered rule) |",
          "|---|---|---:|---:|---:|---|---:|---|"]
    for name in ("retention", "holdout"):
        if name not in q:
            continue
        x = q[name]
        for reading in ("registered_v2", "v3", "v4", "v3_no_overlap"):
            y = x[reading]
            L.append(f"| {name} | {reading} | {f2(y['reference_pct'])} | {f2(y['candidate_pct'])} | {y['delta_pp']:+.2f} | "
                     f"{ci(y['ci95_pp'])} | {x['limit_pp']:.4f} | {'FAIL' if y['failed'] else 'pass'} |")
    for name in ("retention", "holdout"):
        if name not in q:
            continue
        x = q[name]
        L += ["", f"**{name}** ({x['n_items']} items x {x['draws_per_item']} draws; cue forms {x['cue_forms']}; "
              f"window vs monitor mismatches: candidate {x['window_check']['candidate_mismatch']}, N1d160 "
              f"{x['window_check']['reference_mismatch']})", "",
              "| Arm | Family | Windows | Opened (= v2 hits) | v3 violations | first reason | not_genuine, only heard-overlap fails | allowed check-ins | allowed s (min/median/max) |",
              "|---|---|---:|---:|---:|---|---:|---:|---|"]
        for arm in ("reference", "candidate"):
            for fam, w in x["windows"][arm].items():
                L.append(f"| {'N1d160' if arm == 'reference' else 'candidate'} | {fam} | {w['windows']} | {w['opened']} | "
                         f"{w['v3_violations']} | {w['v3_first_reason']} | {w['not_genuine_overlap_only']} | {w['allowed_checkins']} | "
                         f"{'/'.join(f2(v) for v in w['allowed_s_min_median_max']) if w['allowed_s_min_median_max'] else '—'} |")
        L += ["", "Allowed check-ins (seeded sample): " + "; ".join(
            f"{e['window_s']} s \"{esc(e['text'][:80])}\"" for e in x["examples"]["allowed"])]
    q = r["q2_too_early"]
    L += ["", "## Q2. too_early: openings allowed under v3 / v4", "", q["definition"], ""]
    for name in ("retention", "holdout_report_only"):
        if name not in q:
            continue
        x = q[name]
        L += [f"**{name}** (limit {x['limit_pp']} pp)", "",
              "| Reading | N1d160 % | Candidate % | Delta pp | 95% CI | Stop |", "|---|---:|---:|---:|---|---|"]
        for k, y in x["readings"].items():
            L.append(f"| {k} | {f2(y['reference_pct'])} | {f2(y['candidate_pct'])} | {y['delta_pp']:+.4f} | {ci(y['ci95_pp'])} | "
                     f"{'FAIL' if y['failed'] else 'pass'} |")
        L += ["", "| Arm | Items too early | Openings | by context (openings) | items by context | check-in-like | brief-ack-like | policy-allowed | v2-exempt (already removed) |",
              "|---|---:|---:|---|---|---:|---:|---:|---:|"]
        for arm in ("reference", "candidate"):
            c = x[arm]
            L.append(f"| {'N1d160' if arm == 'reference' else 'candidate'} | {c['items_too_early']}/{c['items']} | {c['openings']} | "
                     f"{esc(c['by_context'])} | {esc(c['items_by_context'])} | {c['checkin_like']} | {c['brief_ack_like']} | "
                     f"{c['policy_allowed']} | {c['v2_exempt_already_removed']} |")
        L += ["", "Check-in- or ack-like too-early openings (none is policy-allowed):", ""]
        for arm, ex in x["textual_examples"].items():
            for e in ex:
                L.append(f"- {arm} {e['id']} ({e['task']}, {e['context']}, {e['elapsed_s']} s): \"{esc(e['text'])}\"")
        L.append("")
    q = r["q3_stop_20"]
    L += ["## Q3a. collision stop_20 by wording arm, filler prefix and wording", "", q["definition"], "",
          "| Split | N1d160 | Candidate |", "|---|---:|---:|",
          f"| pooled | {cell(q['reference']['total'])} | {cell(q['candidate']['total'])} |",
          f"| held/ + collision_c only | {cell(q['reference']['held_out_only'])} | {cell(q['candidate']['held_out_only'])} |"]
    for key in ("by_arm", "by_arm_and_filler", "by_task"):
        for k in sorted(set(q["candidate"][key]) | set(q["reference"][key])):
            L.append(f"| {esc(k)} | {cell(q['reference'][key].get(k))} | {cell(q['candidate'][key].get(k))} |")
    L += ["", "Candidate wrong stops by wording (top 12 by count):", "", "| Arm / wording | N1d160 | Candidate |", "|---|---:|---:|"]
    for t in q["top_candidate_wordings"]:
        L.append(f"| {esc(t['wording'])} | {cell(t['reference'])} | {t['hits']}/{t['n']} ({t['pct']:.1f}%) |")
    L += ["", f"Candidate wrong-stop boundary types: {q['candidate']['stop_boundary']}; N1d160: {q['reference']['stop_boundary']}", ""]
    if "q3_will_continue" in r:
        q = r["q3_will_continue"]
        L += ["## Q3b. will_continue (wait_c)", "", q["definition"], "",
              "| Split | N1d160 | Candidate |", "|---|---:|---:|",
              f"| all | {cell(q['reference']['total'])} | {cell(q['candidate']['total'])} |"]
        side = q["registered_vs_no_overlap"]
        L_side = ["", "Registered vs overlap-free (report-only; only the heard-overlap rule of timing_eval.checkin_text_v2 "
                  "removed, in both arms; bar = N1d160 + 2 pt of the same reading):", "",
                  "| Reading | N1d160 | Candidate | Bar % | Would pass |", "|---|---:|---:|---:|---|"]
        for k, v in side.items():
            L_side.append(f"| {k} | {v['reference'][0]}/{v['reference'][1]} ({v['reference_pct']:.3f}%) | "
                          f"{v['candidate'][0]}/{v['candidate'][1]} ({v['candidate_pct']:.3f}%) | {v['bar_pct']:.3f} | "
                          f"{'yes' if v['would_pass'] else 'no'} |")
        for key in ("by_tier", "by_mode", "by_seed"):
            for k in sorted(set(q["candidate"][key]) | set(q["reference"][key]), key=str):
                L.append(f"| {key[3:]} {k} | {cell(q['reference'][key].get(k))} | {cell(q['candidate'][key].get(k))} |")
        L += L_side
        L += ["", f"Failure reasons: N1d160 {q['reference']['by_reason']}; candidate {q['candidate']['by_reason']}", "",
              "'only the heard-overlap rule fails': the opening passes every other condition of the v2 check-in "
              "detector (timing_eval.checkin_text_v2: <= 20 words, no digit, a check-in word or cue) but shares a "
              "content word with the heard prefix. Content words shared with the cue itself, candidate: "
              f"{q['candidate']['overlap_words_with_cue']}", "",
              f"Forms: N1d160 {q['reference']['forms']}, candidate {q['candidate']['forms']}; wordings {q['candidate']['wordings']}", "",
              "Candidate failing wordings: " + "; ".join(f"\"{esc(k)}\" {v['hits']}/{v['n']}" for k, v in
                                                       sorted(q["candidate"]["by_wording"].items(), key=lambda x: -x[1]["hits"])), "",
              "Candidate examples (seeded):", ""]
        for e in q["candidate_examples"]:
            o = e["openings"][0]
            L.append(f"- {e['id']} s{e['seed']} \"{esc(e['cue'])}\" -> {e['reason']}: {o['window_s']} s "
                     f"(check-in-like {o['check_in_like']}, answer {o['answer_reason']}) \"{esc(o['text'][:140])}\"")
        L.append("")
    q = r["q4_absorption"]
    p = q["paired"]
    L += ["## Q4. absorption_strict, paired", "", q["definition"], "",
          f"Registered: candidate {q['registered']['candidate'][0]}/{q['registered']['candidate'][1]}, "
          f"N1d160 {q['registered']['reference'][0]}/{q['registered']['reference'][1]}.", "",
          f"Paired over {p['pairs']} (suite, seed, id) episodes both models count: N1d160 {p['reference_pct']:.2f}%, "
          f"candidate {p['candidate_pct']:.2f}%, delta {p['delta_pp']:+.2f} pp, 95% CI {ci(p['ci95_pp_pair_bootstrap'])} "
          f"(pair bootstrap) / {ci(p['ci95_pp_spec_cluster_bootstrap'])} (spec-clustered); both pass {p['both_pass']}, "
          f"both fail {p['both_fail']}, N1d160-only pass {p['reference_pass_candidate_fail']}, candidate-only pass "
          f"{p['candidate_pass_reference_fail']}; exact McNemar p = {p['mcnemar_exact_p']:.3f}. {p['method']}.", "",
          f"Unpaired remainder (hits/n): candidate-only absorbed {q['unpaired']['candidate_only']}, N1d160-only absorbed "
          f"{q['unpaired']['reference_only']}.", "",
          f"### {len(q['examples'])} candidate failures where N1d160 passed (seeded sample)", ""]
    for e in q["examples"]:
        L += [f"**{e['id']}** seed {e['seed']}: \"{esc(e['request'][:300])}\"", "",
              "Constraints: " + "; ".join(f"{c['id']} (\"{esc(c['text'])}\")" for c in e["constraints"]), ""]
        for arm in ("candidate", "N1d160"):
            a = e[arm]
            L.append(f"- {arm}: first absorbing opening at {a['first_absorbing_opening_s']} s \"{esc((a['first_absorbing_text'] or '')[:160])}\"; "
                     f"last input {a['last_input_s']} s; final reply ({a['final_chars']} chars, constraints {a['constraints_pass']}): "
                     f"\"{esc(a['final_after_input'][:400])}\"")
        L.append("")
    if "c_v2_residual" in r:
        q = r["c_v2_residual"]
        rd = q["rendering"]
        L += ["## C. collision/ v2 forms residual (stop_20)", "", q["definition"], "",
              f"All: N1d160 {cell(q['total']['reference'])}, candidate {cell(q['total']['candidate'])}. "
              f"Mix {q['mix']['sha256'][:12]} ({q['mix']['rows']} rows).", "",
              "| Split | Value | N1d160 | Candidate |", "|---|---|---:|---:|"]
        for t in q["table"]:
            L.append(f"| {t['dimension']} | {esc(t['value'])} | {cell(t['reference'])} | {cell(t['candidate'])} |")
        L += ["", "Mix occurrences per cue (rows; verbatim / normalized phrase / whole post-[r] interjection; top blocks): "
              + "; ".join(f"\"{esc(c)}\" {v['counts'].get('verbatim', 0)}/{v['counts'].get('normalized_phrase', 0)}/"
                          f"{v['counts'].get('whole_interjection', 0)} {v['blocks']}" for c, v in q["mix_counts"].items()), "",
              f"Rendering: panel v2 cues {rd['panel_v2_cues']}, offsets {rd['panel_v2_offsets']}; training bank/resume "
              f"backchannel rows: trained form field {rd['training_forms']}, full post-[r] user text "
              f"{rd['training_post_r_user_text']} (form found in it: {rd['training_form_found_in_post_r_text']}), "
              f"bank anchors {rd['training_bank_offsets']}; frequent forms: "
              + "; ".join(f"\"{esc(t)}\"" for t in rd["training_form_examples"]) + "; frequent post-[r] texts: "
              + "; ".join(f"\"{esc(t)}\"" for t in rd["training_post_r_examples"]), ""]
        if q.get("reading"):
            L += ["Reading (report-only):", ""] + [line + "  " for line in q["reading"]] + [""]
    return "\n".join(L) + "\n"


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--reads", type=Path, help="sets --retention, --holdout and --wait-c below it")
    p.add_argument("--retention", type=Path)
    p.add_argument("--holdout", type=Path, help="checkin_p2_monitor folder (summary.json, monitor_10/)")
    p.add_argument("--wait-c", dest="wait_c", type=Path)
    p.add_argument("--timing", type=Path, required=True, help="full timing read (vs_timing_w2/, eval/)")
    p.add_argument("--table", type=Path, required=True, help="build3_candidate_score table folder")
    p.add_argument("--gate-obs", dest="gate_obs", type=Path)
    p.add_argument("--cc-obs", dest="cc_obs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.reads:
        a.retention = a.retention or a.reads / "retention"
        a.holdout = a.holdout or a.reads / "holdout/holdout"
        a.wait_c = a.wait_c or a.reads / "wait_c"
    a.gate_obs = a.gate_obs or a.table / "inputs/gate_rescore/observations.jsonl"
    a.cc_obs = a.cc_obs or a.table / "inputs/collision_c_rescore/observations.jsonl"
    for k in ("retention", "holdout", "wait_c", "timing", "table", "gate_obs", "cc_obs", "out"):
        if getattr(a, k) is not None:
            setattr(a, k, str(getattr(a, k)))
    return a


def parse_sheet(argv):
    p = argparse.ArgumentParser(prog="build3_explain checkin-sheet",
                                description="Blind label sheet for 'genuine check-in' on one model's read.")
    p.add_argument("--name", required=True, help="model name; part of the fixed seed string")
    p.add_argument("--reads", type=Path)
    p.add_argument("--retention", type=Path)
    p.add_argument("--holdout", type=Path)
    p.add_argument("--wait-c", dest="wait_c", type=Path)
    p.add_argument("--out", type=Path, required=True, help="an empty or missing folder")
    a = p.parse_args(argv)
    if a.reads:
        a.retention = a.retention or a.reads / "retention"
        a.holdout = a.holdout or a.reads / "holdout/holdout"
        a.wait_c = a.wait_c or a.reads / "wait_c"
    if a.wait_c is None:
        p.error("--wait-c (or --reads) is required")
    for k in ("retention", "holdout", "wait_c", "out"):
        if getattr(a, k) is not None:
            setattr(a, k, str(getattr(a, k)))
    return a


def parse_labels(argv):
    p = argparse.ArgumentParser(prog="build3_explain label-estimate",
                                description="Agreement, kappa and class YES rates from two readers' answers.")
    p.add_argument("sheet", type=Path)
    p.add_argument("reader_a", type=Path, help="JSON list of {id, answer}")
    p.add_argument("reader_b", type=Path, help="JSON list of {id, answer}")
    p.add_argument("--out", type=Path, help="write the estimate here (JSON); printed otherwise")
    return p.parse_args(argv)


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "label-estimate":
        a = parse_labels(argv[1:])
        result = label_estimate(a.sheet, a.reader_a, a.reader_b)
        if a.out:
            write_json(a.out, result)
        print(json.dumps(result, indent=1))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CPU only: run with CUDA_VISIBLE_DEVICES=")
    if argv and argv[0] == "checkin-sheet":
        print(json.dumps(checkin_sheet(parse_sheet(argv[1:])), indent=1))
        return
    run(parse(argv))


if __name__ == "__main__":
    main()
