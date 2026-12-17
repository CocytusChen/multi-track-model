"""CPU checks for B36a. Run with python -m analysis.exp02.timing_b36_eval."""

from rtstream import paths as rtpaths

from bisect import bisect_right
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random

import numpy as np

from analysis.exp02 import decision_head as h0, p3_metrics, timing_b35_cases as cases
from analysis.exp02 import timing_b35_pool as pool, timing_eval as ev, timing_policy as policy
from analysis.exp02.timing_policy import RATE
from rtstream.decision_head_h1 import listening_contexts, mid_thought_test
from rtstream.format import Ids, TS_IDS


def dump(path, records):
    with path.open("w") as f:
        for record in records:
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=f)


def split_ids(ids):
    ids = sorted(set(ids))
    random.Random(0).shuffle(ids)
    return ids[:len(ids) // 2], ids[len(ids) // 2:]


def classify(text, heard, **meta):
    return dict(**meta, text=text, heard=heard,
                **{name: detect(text, heard) for name, detect in ev.DETECTORS.items()})


def teacher_firsts(path, tok, ids):
    """First supervised reply of each base streaming teacher, before any follow-ups."""
    inputs = set(ids.in_d.values())
    controls = set(ids.modes + [ids.end, *TS_IDS])
    special = controls | inputs | set(ids.now_s.values()) | set(ids.wake_k.values())
    for row in pool.rows(path):
        tokens, mask = row["input_ids"], row["model"]
        if ids.r not in tokens:
            continue
        i = tokens.index(ids.r)
        if not mask[i]:
            continue
        reply = []
        for j in range(i + 1, len(tokens)):
            if tokens[j] in controls:
                break
            if mask[j]:
                reply.append(tokens[j])
        text = tok.decode(reply).strip()
        if text:
            arrivals = [j for j in range(i) if tokens[j] in inputs]
            heard = cases.heard_input(tokens, mask, arrivals, i, -1, special, tok)
            yield classify(text, heard, id=row["id"], task=row["task"], position=i)


def detector_report(timing, out, read_firsts, tok, ids):
    data = {r["spec"]["id"]: r["spec"] for r in pool.rows(timing / "b19/wait_ready/wait_selection.jsonl")
            if r["rule"] == "B"}
    if len(data) != 715:
        raise ValueError("Rule-B population changed")
    dev, test = split_ids(data)
    report = {}
    for name, keys in (("dev", dev), ("heldout", test), ("all", dev + test)):
        records = [classify(data[k]["checkin_text"], data[k]["heard"], id=k) for k in keys]
        report[name] = {v: cases.fraction(sum(r[v] for r in records), len(records)) for v in ev.DETECTORS}
        if name != "all":
            dump(out / f"{name}.jsonl", records)
        if name == "heldout":
            dump(out / "misses.jsonl", (r for r in records if not r["v2"]))
    teacher = list(teacher_firsts(timing / "b30/export_bt4/arm_S/streaming.jsonl", tok, ids))
    for name, source in (("A_rqb", read_firsts), ("BT", teacher)):
        sample = random.Random(0).sample(source, 1000)
        report[name] = dict(population=len(source),
                            **{v: cases.fraction(sum(r[v] for r in sample), len(sample)) for v in ev.DETECTORS})
        dump(out / f"{name}.jsonl", sample)
        dump(out / f"{name}_fp.jsonl", (r for r in sample if r["v2"]))
    return report


def query_steps(trace, ids, masked):
    """Replay the causal restricted mask from decode, excluding reply and synthetic probe steps."""
    return [trace["clock_at"][i] for i, flags in listening_contexts(trace, ids)
            if not masked(**flags, previous=trace["ids"][i - 1])]


def wake_window(start, stop, queries, sleeps):
    """Half-open observed silence, closed 8–10 and 8–12 s opportunities."""
    offsets = [(t - start) / RATE for t in queries if start <= t < stop]
    timers = [dict(at_s=(t - start) / RATE, duration_s=(wake - t - 1) / RATE, wake_s=(wake - start) / RATE)
              for t, wake in sleeps if start <= t < stop]
    return dict(onset=start, stop=stop, query_s=offsets, sleeps=timers,
                **{f"by_{hi}": any(8 <= t <= hi for t in offsets) for hi in (10, 12)})


def opportunities(row, states, nulls, trace, queries):
    intervals = {s.index: (s.start, s.stop) for s in states if s.kind == "N"}
    intervals.update({p: (a, b) for p, a, b in nulls})
    sleeps = list(pool.sleep_intervals(trace))
    for action in row["policy"]:
        if action["kind"] == "checkin":
            p = action["prefix"]
            start, end = intervals[p]
            if action["step"] != start + policy.draw(row["id"], p, "checkin"):
                raise ValueError("N onset differs from eval")
            window = wake_window(start, min(end, trace["clock"] + 1), queries, sleeps)
            yield dict(**cases.identity(row), prefix=p, due=action["step"], silence_end=end,
                       pooled=row["suite"] in ("wait_a", "wait_b") or row["task"] == "null", **window)


def wake_summary(windows):
    result = {}
    for name, data in (("all", windows), ("pool", [w for w in windows if w["pooled"]])):
        episodes = defaultdict(list)
        for w in data:
            episodes[w["suite"], w["seed"], w["id"]].append(w)
        summary = result[name] = {}
        for hi in (10, 12):
            key = f"by_{hi}"
            skipped = [w for w in data if not w[key]]
            sequences = Counter(tuple(s["duration_s"] for s in w["sleeps"] if s["at_s"] < 8) for w in skipped)
            summary[key] = dict(silences=cases.fraction(len(data) - len(skipped), len(data)),
                                episodes=cases.fraction(sum(any(w[key] for w in group)
                                                            for group in episodes.values()), len(episodes)),
                                skipped_sequences=sequences.most_common(10),
                                truncated=sum(w["stop"] <= w["onset"] + hi * RATE for w in skipped),
                                spanning_sleep=sum(any(s["at_s"] < 8 and s["wake_s"] > hi for s in w["sleeps"])
                                                   for w in skipped))
        summary["durations_s"] = Counter(s["duration_s"] for w in data for s in w["sleeps"])
        summary["query_seconds_floor"] = Counter(int(t) for w in data for t in w["query_s"])
        summary["query_count"] = cases.percentiles([len(w["query_s"]) for w in data])
        summary["first_at_or_after_8_s"] = cases.percentiles([min(t for t in w["query_s"] if t >= 8)
                                                             for w in data if any(t >= 8 for t in w["query_s"])])
    return result


def raw_mid(spec, arrivals, end, labels, steps, queries):
    """B35 gate with binary realized hazards. Any hit makes episode survival zero."""
    at, _, due = h0.policy_context(spec, arrivals, end, labels)
    return [step in queries and (due is None or step <= due + 3 * RATE // 2) and at(step)[3]
            for step in steps]


def audit_episode(row, ctx, trace, labels, tok, ids, masked, firsts, windows):
    spec = ctx["spec"]
    arrivals = ev.score_arrivals(trace, ctx)
    states = list(policy.states(spec, arrivals, labels, end=ctx["clock"], threshold=.5))
    starts = [s.start for s in states]
    nulls = ev.null_intervals(spec, arrivals, states, ctx["clock"])
    replies = list(ev.segments(p3_metrics.derive_kinds(trace, tok), tok))
    flags = list(ev.opening_flags(spec, arrivals, states, nulls, replies, include_context=True))
    queries = query_steps(trace, ids, masked)
    raw = raw_mid(spec, trace["arrivals"], trace["clock"], labels, [f["step"] for f in flags], set(queries))
    for i, ((step, text), f, hit) in enumerate(zip(replies, flags, raw, strict=True)):
        k = bisect_right(starts, step) - 1
        f.update(raw=hit, unlabelled=k >= 0 and not states[k].labelled)
        if i == 0 and f["kind"] == "R" and text:
            heard = list(policy.prefixes(spec["units"]))[states[k].index]
            firsts.append(classify(text, heard, **cases.identity(row), step=step))
    if (any(f["mid_sentence"] for f in flags) != row["mid_sentence"]
            or [f["step"] for f in flags if not f["checkin"]] != row["openings"]
            or [f["step"] for f in flags if f["checkin"]] != row["checkins"]):
        raise ValueError(f"{row['id']}: replay differs from saved eval")
    if row["checkin_eligible"]:
        observed = ev.null_intervals(spec, arrivals, states, min(ctx["clock"], trace["clock"]))
        windows.extend(opportunities(row, states, observed, trace, queries))
    return dict(**cases.identity(row), raw=any(raw), eval=row["mid_sentence"], openings=flags)


def calibration(records, prediction):
    counts = defaultdict(lambda: np.zeros(2))
    causes = defaultdict(Counter)
    for r in records:
        counts[r["id"]] += [r["eval"], r["raw"]]
        if r["raw"] != r["eval"]:
            hits = [f for f in r["openings"] if f["mid_sentence"] != f["raw"]]
            blind = any(f["blind"] for f in hits)
            unlabelled = any(f["kind"] == "N" and f["unlabelled"] for f in hits)
            cause = "blind" if blind else "unlabelled N" if unlabelled else "other"
            causes["eval only" if r["eval"] else "raw only"][cause] += 1
    data = np.array([counts[sid] for sid in sorted(counts)])
    observed, raw = data.sum(axis=0) * 100 / len(records)
    rng = np.random.default_rng(pool.BOOT_SEED)
    draws = np.array([data[rng.integers(len(data), size=len(data))].sum(axis=0) for _ in range(pool.REPLICATES)])
    ratios = draws[draws[:, 1] > 0]
    return dict(n=len(records), items=len(data), eval_pct=observed, raw_pct=raw, prediction_pct=prediction,
                both=sum(r["raw"] and r["eval"] for r in records), differences=causes,
                ratio=observed / raw, **pool.interval(ratios[:, 0] / ratios[:, 1]),
                observed_over_prediction=observed / prediction, raw_over_prediction=raw / prediction,
                gap_share=(raw - observed) / (prediction - observed))


def main():
    from transformers import AutoTokenizer

    timing = Path(rtpaths.root()) / "runs/timing"
    out = timing / "b35/b36a"
    (out / "detector").mkdir(parents=True, exist_ok=True)
    labels, _ = pool.label_cache(None, [timing / "b18/strict.json"], threshold=.5)
    tok = AutoTokenizer.from_pretrained(timing / "b30/sft_bt_s0/final", local_files_only=True)
    ids, masked = Ids.of(tok), mid_thought_test(tok)
    if ids.r != policy.R_ID or any(ids.sleep_ticks(t) != k for t, k in pool.SLEEP_TICKS.items()):
        raise ValueError("Unexpected marker IDs")
    firsts, windows = [], []
    records = [audit_episode(row, ctx, trace, labels, tok, ids, masked, firsts, windows)
               for row, ctx, trace in cases.episodes(timing)]
    dump(out / "wake.jsonl", windows)
    dump(out / "mid.jsonl", records)
    pred = json.loads((timing / "b35/A_rqb/read_restricted/prediction.json").read_bytes())["predicted"]
    mid = {name: calibration([r for r in records if r["seed"] in seeds], pred["mid_uncorrected"])
           for name, seeds in (("s01", (0, 1)), ("s23", (2, 3)), ("pooled", range(4)))}
    result = dict(mid=mid, wake=wake_summary(windows), detector=detector_report(timing, out / "detector", firsts, tok, ids))
    (out / "diagnostics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
