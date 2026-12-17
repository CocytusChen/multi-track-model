"""Measure the best opening schedule available on B34's frozen decision clocks."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np

from analysis.exp02 import decision_head as h0, decision_head_h1b_tags as tags, timing_eval as ev
from analysis.exp02 import rl_eot_calibration as cal, timing_policy as policy
from analysis.exp02.decision_head_h1 import PROBE, RATE, WINDOW

R_WINDOW = (RATE // 2, 3 * RATE // 2)
CHECKIN_WINDOW = (8 * RATE, 10 * RATE)
GAP_HORIZON = 2 * RATE
GAP_BIN = RATE // 10


@dataclass(frozen=True)
class Listening:
    start: int
    end: int
    previous_open: int | None
    recorded_open: bool


def listening_segments(trace, markers):
    """Inclusive clock limits of the recorded listening episodes, even if asleep throughout."""
    seq, clocks, roles = (trace[k] for k in ("ids", "clock_at", "roles"))
    prompt = trace["prompt_len"]
    start, previous = clocks[prompt - 1], None
    closes = {*markers.stop, markers.t}
    for i, mode, _ in h0.model_steps(seq, [r == "model" for r in roles], prompt, markers):
        token, clock = seq[i], clocks[i]
        if mode == "reply":
            if token == markers.r:
                previous = clock
            elif token in closes:
                start = clock + 1
        elif token == markers.r:
            yield Listening(start, clock, previous, True)
            start, previous = None, clock
    if start is not None and start <= trace["clock"]:
        yield Listening(start, trace["clock"], previous, False)


def select_opening(steps, onset, *, checkin=False):
    """Choose one observation in the window, with a late fallback for R only."""
    low, high = CHECKIN_WINDOW if checkin else R_WINDOW
    for p in steps:
        if p["target"] == PROBE or p["mid"] or p["clock"] < onset + low:
            continue
        if p["clock"] <= onset + high or not checkin:
            return p
        break
    return None


def has_r_time(start, end, nulls):
    """Whether at least one clock in [start, end] has no null override."""
    if start > end:
        return False
    for lo, hi in sorted((lo, hi) for _, lo, hi in nulls):
        if lo > start:
            break
        if hi > start:
            start = hi
    return start <= end


def action_type(markers, token, mode):
    sleep = markers.sleep_ticks(token)
    if sleep is not None:
        return "sleep" if token == markers.sleep else f"sleep_{sleep}"
    return "thought" if token == markers.t or mode == "think" else "other"


def add_gaps(gaps, points):
    for left, right in zip(points, points[1:]):
        gaps[left["action"]].append(right["clock"] - left["clock"])


def score_trace(row, trace, context, labels, markers, *, query=None, full_gaps=None):
    spec, arrivals, end = (trace[k] for k in ("spec", "arrivals", "clock"))
    states = list(policy.states(spec, arrivals, labels, end=end, threshold=.5))
    nulls = ev.null_intervals(spec, arrivals, states, end)
    modes = {i: mode for i, mode, _ in h0.model_steps(
        trace["ids"], [role == "model" for role in trace["roles"]], trace["prompt_len"], markers)}
    by_episode = defaultdict(list)
    for j, (position, flag) in enumerate(zip(row["positions"], context, strict=True)):
        if position["target"] == PROBE or (query is not None and not query[j]):
            continue
        point = dict(position, **flag)
        i = position["index"]
        point.update(mid=position["mid_sentence"] or flag["mid_sentence"], mid_sentence=position["mid_sentence"],
                     action=action_type(markers, trace["ids"][i], modes[i]))
        by_episode[point["episode"]].append(point)
    chosen = {}
    candidate_records, gap_sizes = [], defaultdict(list)
    episodes = list(listening_segments(trace, markers))
    if set(by_episode) - set(range(len(episodes))):
        raise ValueError(f"{row['item']} has decisions in a missing listening segment")
    for episode_id, episode in enumerate(episodes):
        steps = by_episode[episode_id]
        if any(not episode.start <= p["clock"] <= episode.end for p in steps):
            raise ValueError(f"{row['item']}:{episode_id} has a decision outside its episode")
        groups = defaultdict(list)
        for p in steps:
            if p["kind"] == "R":
                groups[p["onset"]].append(p)

        for state in states:
            if state.kind != "R" or (episode.previous_open is not None and state.start <= episode.previous_open):
                continue
            start = max(state.start, episode.start)
            stop = min(episode.end, state.stop - 1 if state.stop is not None else episode.end)
            if not has_r_time(start, stop, nulls):
                continue
            r_steps = groups[state.start]
            opening = select_opening(r_steps, state.start)
            if opening is not None:
                chosen[opening["index"]] = (opening, False)
            deadline = state.start + R_WINDOW[1]
            first = opening["clock"] if opening is not None else None
            window_steps = sum(state.start + R_WINDOW[0] <= p["clock"] <= deadline for p in r_steps)
            physical_late = next((p["clock"] for p in r_steps if p["clock"] > deadline), None)
            candidate_records.append(dict(
                item=row["item"], source=row["source"], episode=episode_id, onset=state.start,
                episode_start=episode.start, end=stop, observed_opening=episode.recorded_open,
                truncated_at_reply=episode.recorded_open and stop == episode.end and stop < deadline,
                physical_steps_in_window=window_steps, first_opening=first,
                first_physical_late=physical_late,
                in_window=first is not None and first <= deadline))
            through = min(state.start + GAP_HORIZON, first) if first is not None else state.start + GAP_HORIZON
            observed = [p for p in r_steps if state.start <= p["clock"] <= through
                        and (opening is None or p["index"] <= opening["index"])]
            add_gaps(gap_sizes, observed)
            if full_gaps is not None:
                add_gaps(full_gaps, [p for p in r_steps if state.start <= p["clock"] <= state.start + GAP_HORIZON])

        # Keep annotated check-in opportunities and observed eval-classified
        # check-ins separate from R. N contexts without either stay closed.
        checkin_onsets = {p["onset"] for p in steps if p["kind"] == "N" and
                          (p["checkin"] or (p["target"] == WINDOW and p["r_elapsed"] < 0))}
        for onset in sorted(checkin_onsets):
            eligible = [dict(p, mid=False) for p in steps if p["kind"] == "N" and p["onset"] == onset
                        and not p["mid_sentence"] and not p["blind"]]
            opening = select_opening(eligible, onset, checkin=True)
            if opening is not None:
                chosen[opening["index"]] = (opening, True)

    openings = [p["clock"] for p, checkin in chosen.values() if not checkin]
    late = ev.late_prefixes(states, openings)
    early = any(ev.is_too_early(p["state_present"], p["kind"], p["clock"] - p["onset"], checkin)
                for p, checkin in chosen.values())
    mid = any(p["mid_sentence"] for p, checkin in chosen.values() if not checkin)
    after = [p for p in row["positions"] if p["immediate_after_reply"]]
    return (dict(too_early=early, too_late=bool(late), mid=mid, after_n=len(after),
                 after_opens=sum(p["index"] in chosen for p in after),
                 after_probe_n=sum(p["target"] == PROBE for p in after), late_prefixes=len(late),
                 late_eligible_prefixes=len(ev.late_prefixes(states, [])),
                 checkins=sum(checkin for _, checkin in chosen.values()), openings=len(openings)),
            candidate_records, gap_sizes)


def percentiles(clocks):
    if not clocks:
        return dict(n=0, median_s=None, p90_s=None, max_s=None)
    values = np.asarray(clocks) / RATE
    return dict(n=len(values), median_s=float(np.median(values)), p90_s=float(np.percentile(values, 90)),
                max_s=float(values.max()))


def summarize(trace_scores, candidates, gaps):
    n = len(trace_scores)
    count = len(candidates)
    after_n = sum(s["after_n"] for s in trace_scores)
    late_delays = [c["first_opening"] - c["onset"] - R_WINDOW[1] for c in candidates
                   if c["first_opening"] is not None and not c["in_window"]]
    physical_delays = [c["first_physical_late"] - c["onset"] - R_WINDOW[1] for c in candidates
                       if not c["physical_steps_in_window"] and c["first_physical_late"] is not None]
    missing = sum(not c["in_window"] for c in candidates)
    physical_missing = sum(c["physical_steps_in_window"] == 0 for c in candidates)
    for action in ("thought", "other"):
        gaps.setdefault(action, [])
    gaps["all"] = [gap for values in gaps.values() for gap in values]
    gaps["any_sleep"] = [gap for k, values in gaps.items() if k.startswith("sleep") for gap in values]
    return dict(
        traces=n, too_early_pct=100 * sum(s["too_early"] for s in trace_scores) / n,
        too_late_pct=100 * sum(s["too_late"] for s in trace_scores) / n,
        late_prefixes=sum(s["late_prefixes"] for s in trace_scores),
        late_eligible_prefixes=sum(s["late_eligible_prefixes"] for s in trace_scores),
        mid_pct=100 * sum(s["mid"] for s in trace_scores) / n,
        mid_scaled_pct=160 * sum(s["mid"] for s in trace_scores) / n,
        after_reply_end_n=after_n,
        after_reply_end_probe_n=sum(s["after_probe_n"] for s in trace_scores),
        after_reply_end_hazard=sum(s["after_opens"] for s in trace_scores) / after_n if after_n else None,
        r_candidates=count, r_no_eligible_window=missing, r_no_physical_window=physical_missing,
        r_no_eligible_window_pct=100 * missing / count if count else None,
        r_no_physical_window_pct=100 * physical_missing / count if count else None,
        r_no_physical_window_reply_cut=sum(
            not c["physical_steps_in_window"] and c["truncated_at_reply"] for c in candidates),
        r_no_opening=missing - len(late_delays), r_late_delay=percentiles(late_delays),
        r_physical_late_delay=percentiles(physical_delays),
        r_reopening_candidates=sum(c["episode"] > 0 for c in candidates),
        r_truncated_at_reply=sum(c["truncated_at_reply"] for c in candidates),
        checkins=sum(s["checkins"] for s in trace_scores),
        gaps={k: dict(percentiles(values), bins=np.bincount(
            np.asarray(values, dtype=np.int64) // GAP_BIN, minlength=GAP_HORIZON // GAP_BIN + 1).tolist())
              for k, values in gaps.items()})


def render(result):
    sources = ("rollout", "export")
    a, b = (result[k] for k in sources)

    def shown(value):
        return "—" if value is None else f"{value:.5g}"

    metrics = {
        "traces": "Traces", "too_early_pct": "Too early %", "too_late_pct": "Too late %",
        "late_eligible_prefixes": "R prefixes eligible for eval lateness", "late_prefixes": "Late R prefixes",
        "mid_pct": "Mid-sentence %", "mid_scaled_pct": "Mid × 1.6 %",
        "after_reply_end_n": "After-reply positions", "after_reply_end_probe_n": "After-reply probes",
        "after_reply_end_hazard": "After-reply mean hazard", "r_candidates": "R candidates",
        "r_reopening_candidates": "R candidates in later listening episodes",
        "r_truncated_at_reply": "R candidates cut by a recorded opening before deadline",
        "r_no_physical_window_pct": "R with no decision in window %",
        "r_no_physical_window_reply_cut": "No-window candidates cut by a recorded opening",
        "r_no_eligible_window_pct": "R with no eligible decision in window %",
        "r_no_opening": "R with no observed eligible opening",
        "checkins": "Hypothetical check-ins",
    }
    out = ["# B34d decision-structure floor", "",
           "After a hypothetical opening the rollout continuation is counterfactual. Score each R candidate through its first hypothetical opening only.",
           "The recorded listening segment bounds each candidate. A recorded reply can truncate its opportunities. The floor is conditional on the observed decision schedule.",
           "Candidates come from the eval's R states overlapping a listening episode, including candidates that receive no decisions. A later episode requires a fresh R onset after the previous opening.",
           "The physical-window count includes mid-sentence and blind-window steps. The eligible-window count excludes them. Eval lateness uses the inclusive [R, R + 1.5 s] interval and the eval's state-duration filter.",
           "", "| Metric | Held-out BT rollouts | Held-out teacher traces |", "|---|---:|---:|"]
    out.extend(f"| {label} | {shown(a[k])} | {shown(b[k])} |" for k, label in metrics.items())
    for kind, label in (("r_late_delay", "Eligible late fallback"), ("r_physical_late_delay", "Physical late decision")):
        for k, stat in (("n", "count"), ("median_s", "median delay (s)"), ("p90_s", "p90 delay (s)")):
            out.append(f"| {label} {stat} | {shown(a[kind][k])} | {shown(b[kind][k])} |")
    out += ["", "## Gaps with both endpoints in R through R + 2 s", "",
            "| Action at first decision | BT n | BT median s | BT p90 s | BT max s | Teacher n | Teacher median s | Teacher p90 s | Teacher max s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    kinds = ["all", "any_sleep", *sorted((a["gaps"].keys() | b["gaps"].keys()) - {"all", "any_sleep"})]
    for kind in kinds:
        cells = [shown(data["gaps"].get(kind, {}).get(k)) for data in (a, b) for k in ("n", "median_s", "p90_s", "max_s")]
        out.append(f"| {kind} | " + " | ".join(cells) + " |")
    out += ["", "Histogram counts in 0.1 s bins. Each cell gives BT / teacher.",
            "", "| Gap (s) | " + " | ".join(kinds) + " |", "|---|" + "---:|" * len(kinds)]
    for i in range(GAP_HORIZON // GAP_BIN + 1):
        cells = [" / ".join(str(data["gaps"].get(k, {}).get("bins", [0] * (GAP_HORIZON // GAP_BIN + 1))[i])
                            for data in (a, b)) for k in kinds]
        out.append(f"| {i / 10:.1f}–{(i + 1) / 10:.1f} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def heldout_traces(storage):
    from analysis.exp02.timing_prepare import label_cache
    from rtstream.format import Ids
    from transformers import AutoTokenizer

    timing = storage / "runs/timing"
    run = timing / "b34"
    h1b = run / "h1b"
    collection = h0.read_json(run / "collect.json")
    verified = h0.read_json(h1b / "tags/manifest.json")["b34"]
    job = verified["features"]
    manifest, features = tags.cohort_paths(timing)["b34"]
    label_path = timing / "b18/strict.json"
    if (h0.sha256(manifest) != job["manifest_sha256"] or job != h0.read_json(features / "complete.json")
            or h0.sha256(label_path) != collection["labels_sha256"]):
        raise ValueError("The original B34 inputs differ from the verified tag cohort")
    labels, _ = label_cache(storage, [label_path], threshold=.5)
    tok = AutoTokenizer.from_pretrained(timing / "b30/sft_bt_s0/final", local_files_only=True)
    markers = Ids.of(tok)
    cohort = {k: set(v) for k, v in collection["heldout_items"].items()}
    originals = {}
    for raw_path, digest in collection["source_dumps"].items():
        path = Path(raw_path)
        if h0.sha256(path) != digest:
            raise ValueError(f"Changed rollout source {path}")
        for trace in cal.rows(path):
            item = trace["spec"]["id"]
            if item in cohort["rollout"]:
                originals["rollout", item] = trace
    for trace in tags.export_traces(timing / "b30/export_bt4/arm_S", cohort["export"], tok, markers):
        originals["export", trace["spec"]["id"]] = trace
    if originals.keys() != {(source, item) for source, items in cohort.items() for item in items}:
        raise ValueError("Missing or unexpected held-out source trace")
    batches = h0.chunks((r for r in cal.rows(manifest) if r["positions"]), job["shard_rows"])
    for shard, rows in enumerate(batches):
        with np.load(features / f"{shard:03d}.npz", allow_pickle=False) as data:
            side = tags.read_tags(h1b, "b34", shard, data, verified["shards"][shard])
            index, clock, item_ids = (data[key] for key in ("index", "clock", "item"))
            start = 0
            for row in rows:
                stop = start + len(row["positions"])
                if row["split"] == "heldout":
                    source, item = row["source"], row["item"]
                    trace = originals.pop((source, item))
                    context = tags.tags_for_trace(row, trace, labels, tok, markers)
                    if (not np.array_equal(index[start:stop], [p["index"] for p in row["positions"]])
                            or not np.array_equal(clock[start:stop], [p["clock"] for p in row["positions"]])
                            or not (item_ids[start:stop] == item).all()
                            or any(not np.array_equal([f[k] for f in context], side[k][start:stop]) for k in tags.TAG_KEYS)):
                        raise ValueError(f"Floor source differs from side tags for {source}/{item}")
                    yield row, trace, context, labels, markers
                start = stop
            if start != len(side["onset"]):
                raise ValueError(f"Floor position count mismatch in shard {shard}")
        print(f"Floor shard {shard + 1}/{job['shards']}", flush=True)
    if originals:
        raise ValueError("The floor did not score every held-out trace")


def evaluate(storage):
    out = storage / "runs/timing/b34/h1b/floor"
    out.mkdir(parents=True, exist_ok=True)
    scores, candidates, gaps = defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(list))
    for row, trace, context, labels, markers in heldout_traces(storage):
        source = row["source"]
        score, per_r, per_action = score_trace(row, trace, context, labels, markers)
        scores[source].append(score)
        candidates[source].extend(per_r)
        for key, values in per_action.items():
            gaps[source][key].extend(values)
    result = {k: summarize(scores[k], candidates[k], gaps[k]) for k in scores}
    h0.save_json(out / "floor.json", result)
    h0.save_positions_manifest(out / "candidates.jsonl.gz", (r for rows in candidates.values() for r in rows))
    (out / "floor.md").write_text(render(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    evaluate(Path(rtpaths.root()))


if __name__ == "__main__":
    main()
