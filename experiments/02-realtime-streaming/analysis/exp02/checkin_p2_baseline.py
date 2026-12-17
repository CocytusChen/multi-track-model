"""Replay B36 metrics and exact native listening opportunities from the saved s0+s1 traces."""
from rtstream import paths as rtpaths

from collections import Counter, defaultdict
import os
from pathlib import Path

from analysis.exp02 import decision_head as h0, timing_b35_pool as pool, timing_b36_eval as wake
from analysis.exp02 import timing_b36_report as report, timing_eval as ev, timing_policy as policy
from rtstream.decision_head_h1 import mid_thought_test
from rtstream.format import Ids
from rtstream.stub_check import load_tokenizer


def repeats(window, steps):
    times = [t - window["onset"] for t in steps if window["onset"] <= t < window["stop"]]
    return sum(12 * policy.RATE <= t <= 30 * policy.RATE for t in times[1:])


def long_silences(trace, markers):
    """Observed post-answer and null exposures, censored at the next arrival or trace end."""
    spec, arrivals, end = trace["spec"], trace["arrivals"], trace["clock"]
    null = any(stop - start >= 400 for _, start, stop in policy.null_windows(
        spec, arrivals, end, post_reply_only=False))
    if spec.get("null_remark"):
        return False, end - max(a[0] for a in arrivals) >= 400
    main = policy.main_arrivals(arrivals)
    if not main or main[-1][2] != len(spec["units"]) - 1 or spec.get("incomplete_request"):
        return False, null
    model = [r == "model" for r in trace["roles"]]
    closing = None
    for i, mode, _ in h0.model_steps(trace["ids"], model, trace["prompt_len"], markers):
        if trace["ids"][i] == markers.r:
            closing = None
        if mode == "reply" and trace["ids"][i] == markers.end:
            closing = trace["clock_at"][i] + 1
    opens = policy.opening_clocks(trace)
    if closing is None or not opens or opens[-1] < main[-1][0]:
        return False, null
    stop = min([end + 1] + [a[0] for a in arrivals if a[0] >= closing])
    return stop - closing >= 400, null


def replay(directory, scores, contexts, suites, labels, tok, *, native):
    if h0.read_json(scores / "vs_timing_w2/report.json")["detector"] != "v2":
        raise ValueError("Expected v2 scores")
    markers = Ids.of(tok)
    mask = (lambda **_: False) if native else mid_thought_test(tok)
    events, windows, shares = defaultdict(list), [], defaultdict(Counter)
    pending = {(suite, sid, seed): None for suite, sid in contexts if suite in suites for seed in (0, 1)}
    for row in pool.rows(scores / "vs_timing_w2/candidate.jsonl"):
        key = row["suite"], row["id"], row["seed"]
        if pending[key] is not None:
            raise ValueError(f"Duplicate score {key}")
        pending[key] = row
    for suite, source in suites.items():
        for seed in (0, 1):
            path = directory / "eval" / suite / source.stem / "dump" / f"tsample_c0_r1.0_seed{seed}.jsonl.gz"
            for trace in pool.rows(path):
                sid = trace["spec"]["id"]
                row = pending.pop((suite, sid, seed))
                ctx = contexts[suite, sid]
                spec = ctx["spec"]
                for k, v in report.trace_events(row, ctx, labels, trace, tok=tok, detections=[]):
                    events[k].append(v)
                for k, v in pool.case_events(row, ctx, labels, trace, sleep_metric="covering"):
                    if k in ("checkin_present", "early_checkin", "explicit_open") or k.startswith("opening_"):
                        events[k].append(v)
                if row["null_eligible"]:
                    events["null_violation"].append(row["null_violation"])
                after, null = long_silences(dict(trace, spec=spec), markers)
                eligible = row["checkin_eligible"] and pool.wait_or_null(row, spec)
                shares[suite].update(rows=1, eligible=int(eligible), explicit=int(policy.wait_rule(spec) == "A"),
                                     after=int(after), null=int(null), null_task=int(spec["task"] == "null"))
                if eligible:
                    arrivals = ev.score_arrivals(trace, ctx)
                    states = list(policy.states(spec, arrivals, labels, end=ctx["clock"], threshold=.5))
                    nulls = ev.null_intervals(spec, arrivals, states, min(ctx["clock"], trace["clock"]))
                    queries = wake.query_steps(trace, markers, mask)
                    for w in wake.opportunities(row, states, nulls, trace, queries):
                        windows.append(w)
                        times = [t - w["onset"] for t in row["checkins"] if w["onset"] <= t < w["stop"]]
                        for hi in (10, 12):
                            events[f"silence_8_{hi}"].append(any(400 <= t <= hi * policy.RATE for t in times))
                        events["repeat_12_30"].append(repeats(w, row["checkins"]) > 0)
    if pending:
        raise ValueError("Missing traces")
    return dict(metrics={k: dict(hits=sum(v), n=len(v)) for k, v in events.items()},
                wake=wake.wake_summary(windows)["pool"], suites=shares, total=sum(shares.values(), Counter()))


def build(timing):
    storage = timing.parents[1]
    contexts = {(x["dataset"], x["spec"]["id"]): x for x in pool.rows(timing / "b18/replanned/eval_context.jsonl")}
    labels, _ = pool.label_cache(storage, [timing / "b18/strict.json"], threshold=.5)
    common = contexts, pool.eval_paths(storage), labels, load_tokenizer(storage)
    read = timing / "b38/N1d160/read"
    prediction = h0.read_json(read / "prediction.json")
    if (prediction["arm"], prediction["schedule"], prediction["model_sha256"]) != (
            "N1d160", "unrestricted", (read / "full.DONE").read_text().strip()):
        raise ValueError("Unexpected N1d160 read")
    result = dict(N1d160=replay(read, read, *common, native=True),
                  A_rqb=replay(timing / "b35/A_rqb/read_restricted", timing / "b35/b36a/rescore/s01",
                               *common, native=False))
    h0.save_json(timing / "checkin_p2/build/baseline.json", result)


if __name__ == "__main__":
    build(Path(rtpaths.root()) / "runs/timing")
