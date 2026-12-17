"""Train and evaluate H1 on the causal BT decision steps of listening episodes.

For step logits z_t, let h_t = sigmoid(z_t), S be the steps on which the
policy wants to survive, D the overdue unopened R steps, and W the nonempty
target windows reached by an episode. Maximize the mean episode log likelihood

  L_e = sum_{t in S} log(1-h_t) + sum_{t in D} log(h_t)
        + sum_{w in W} log(sum_{t in w} h_t prod_{s in w, s<t}(1-h_s)).

The inner sum marginalizes the first opening time in each reached window:
each possible opening requires surviving the earlier steps of that window.
It equals 1 - prod_{t in w}(1-h_t). Distinct windows are conditional on
reaching their input state on the recorded trace. A window with no observed
decision step supplies no event term. Every overdue R step gets its own
open-now term. An observed reply ends its episode. The next listening
episode starts after the reply, with the old R target retired unless new
input arrived. Probe-only raw contexts immediately after [/] are gate data.
"""

from rtstream import paths as rtpaths

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import math
import os
from pathlib import Path
import random

from analysis.exp02 import decision_head as h0, decision_head_trace as b33, timing_policy as policy

RATE = policy.RATE
SURVIVE, WINDOW, OVERDUE, PROBE, MASKED = range(5)
TARGETS = ("survive", "window", "overdue", "probe", "masked")
POSITION_TYPES = ("after_reply_end", "wake", "after_input", "thought_boundary", "mid_thought", "other")
QUERY_TYPES = ("wake", "after_input", "thought_boundary", "thought_end", "after_reply_end", "other", "mid_thought")
ARMS = ("hidden", "timing")


def query_points(types):
    import numpy as np

    types = np.asarray(types, dtype=str)
    if not np.isin(types, QUERY_TYPES).all():
        raise ValueError(f"Unknown B34 position types: {np.setdiff1d(types, QUERY_TYPES).tolist()}")
    return types != "mid_thought"


def item_split(items, previous):
    """Preserve B33 assignments, then use a seed-0 fill to reach the 20% quota."""
    items = set(items)
    split = {item: previous[item] for item in items if item in previous}
    new = sorted(items - split.keys())
    random.Random(0).shuffle(new)
    quota = round(.2 * len(items)) - sum(s == "heldout" for s in split.values())
    if not 0 <= quota <= len(new):
        raise ValueError("The fixed B33 split is incompatible with the H1 20% item quota")
    split.update((item, "heldout" if i < quota else "fit") for i, item in enumerate(new))
    return split


def contexts(trace, markers, points):
    """Split a listening episode if an arrival intervenes. Probes precede any next env token."""
    ids, roles = trace["ids"], trace["roles"]
    arrivals = sorted(a[0] for a in trace["arrivals"] if a[0] <= trace["clock"])
    model = [r == "model" for r in roles]
    steps = h0.model_steps(ids, model, trace["prompt_len"], markers)
    # Repeated [r] inside a still-active reply updates last_open but is not a new listening episode.
    opens, actual, closed = [], set(), []
    for i, mode, _ in steps:
        if mode == "reply" and (ids[i] == markers.t or ids[i] in markers.stop):
            closed.append(i)
        if ids[i] == markers.r:
            opens.append(i)
            if mode != "reply":
                actual.add(i)
    lookup = {}
    for p in points:
        i = p["index"]
        probe = i == len(ids) or not model[i]
        clock = p["clock"] - int(probe)
        previous = bisect_right(opens, i - 1)
        if previous == 0:
            context = "initial"
        else:
            last_open = trace["clock_at"][opens[previous - 1]]
            context = "new_input" if bisect_right(arrivals, clock) > bisect_right(arrivals, last_open) else "within"
        if p["is_opening"] != (not probe and ids[i] == markers.r):
            raise ValueError(f"Opening mismatch at {i}")
        episode = bisect_right(closed, i - 1) if probe else p["episode"]
        lookup[i] = context, probe, episode, p["is_opening"]
    if actual != {i for i, (_, _, _, opening) in lookup.items() if opening}:
        raise ValueError("Unaccounted opening in the unrestricted trace")
    return lookup


def within_turn_targets(points, lookup, *, kind, truncated=False, for_scoring=False):
    """Relabel only the pre-arrival part of each post-reply episode, in decision order.

    Return the full span as well as the actual WINDOW members. Causal mid-thought
    steps count towards the span but cannot carry event loss or window hazard.
    A mid-thought opening masks the entire training span. Held-out scoring
    still measures hazard on the original eligible steps in that span.
    """
    if kind not in ("streaming", "branch", "rollout"):
        raise ValueError(f"Unknown listening row kind {kind}")
    groups = defaultdict(list)
    for p in points:
        context, _, episode, _ = lookup[p["index"]]
        if context == "within":
            groups[episode].append(p)
    window = 1 + max((p["window"] for p in points), default=-1)
    events = []
    for episode, group in groups.items():
        opening = group[-1]["is_opening"]
        if kind == "rollout" or (kind == "branch" and truncated and not opening and group[-1] is points[-1]):
            for p in group:
                p.update(target=MASKED, window=-1)
            continue
        if not opening:
            continue
        # thought_boundary already uses is_boundary on the preceding text token.
        length = next((i for i, p in enumerate(reversed(group[-32:]), 1)
                       if POSITION_TYPES[p["position_type"]] == "thought_boundary"), None)
        span = group[-(length or 8):]
        mask_span = not for_scoring and POSITION_TYPES[span[-1]["position_type"]] == "mid_thought"
        for p in span:
            if mask_span:
                p.update(target=MASKED, window=-1)
            elif POSITION_TYPES[p["position_type"]] != "mid_thought":
                p.update(target=WINDOW, window=window, r_elapsed=-1)
        events.append(dict(episode=episode, start=span[0]["index"], end=span[-1]["index"],
                           first=group[0]["index"], length=len(span), boundary=length is not None,
                           members=sum(p["target"] == WINDOW for p in span)))
        window += 1
    return events


def listening_positions(trace, markers, is_boundary, is_text, labels, *, supervise_probes=False, checkin_tail=None,
                        within_turn="survive", kind="streaming"):
    from rtstream.arrival import sentence_final

    if within_turn not in ("survive", "teacher_event"):
        raise ValueError(f"Invalid within_turn mode {within_turn}")
    if checkin_tail not in (None, 12):
        raise ValueError("The B36 check-in tail ends at 12 seconds")
    spec, seq, clocks, arrivals = (trace[k] for k in ("spec", "ids", "clock_at", "arrivals"))
    end, prompt = trace["clock"], trace["prompt_len"]
    is_model = [r == "model" for r in trace["roles"]]
    positions = b33.trace_positions(trace, markers, is_boundary, is_text, labels, full_horizon=True)
    by_index = {p["index"]: p for p in positions}
    states = list(policy.states(spec, arrivals, labels, end=end, threshold=.5))
    starts = [s.start for s in states]
    mid_prefix = [not sentence_final(text) for text in policy.prefixes(spec["units"])]
    delivered = sorted((a[0], a[1], a[2]) for a in arrivals if a[0] <= end)
    arrival_clocks = [a[0] for a in delivered]
    responses = {i for i, event in enumerate(spec.get("events", ()), 1)
                 if event.get("response_needed") or event.get("label") == "correction"}
    response_ends = {event: max(a[2] for a in delivered if a[1] == event)
                     for event in responses & {a[1] for a in delivered}}
    nulls = list(policy.null_windows(spec, arrivals, end, post_reply_only=False))
    wait = policy.wait_window(spec)
    has_checkin = bool(spec.get("checkin_text") or spec.get("checkin"))
    checkin_wait = policy.wait_rule(spec) == "B" and has_checkin
    before_first_open = True
    episode, segment_start, last_open = 0, clocks[prompt - 1], None
    windows = {}
    checked_in = set()
    probes = []
    closes = {*markers.stop, markers.t}

    for index, mode, _ in h0.model_steps(seq, is_model, prompt, markers):
        token, clock = seq[index], clocks[index]
        if mode == "reply":
            if token == markers.r:
                last_open = clock
            if token in closes:
                episode += 1
                segment_start = clock + 1
            if token == markers.end and index + 1 not in by_index:
                probes.append((index + 1, clock + 1, episode))
            continue
        p = by_index[index]
        state_i = bisect_right(starts, clock) - 1
        state = states[state_i] if state_i >= 0 else None
        arrival_i = bisect_right(arrival_clocks, clock) - 1
        last_arrival = arrival_clocks[arrival_i] if arrival_i >= 0 else None
        new_input = last_open is None or (last_arrival is not None and last_arrival > last_open)
        # Input at the opening clock was already visible to that opening.
        active_state = state if state and (last_open is None or state.start > last_open) else None
        remark = next(((event, start) for event, start, stop in reversed(nulls) if start <= clock < stop), None)
        in_wait = wait and wait[0] <= clock < wait[1]
        # A non-response event can start a new listening context after a reply.
        # Before the first reply it leaves the outstanding main request active.
        r_start = (active_state.start if active_state and active_state.kind == "R" and not in_wait
                   and (not remark or last_open is None) else -1)
        if arrival_i >= 0 and not in_wait:
            step, event, unit = delivered[arrival_i]
            if event in responses and (last_open is None or step > last_open):
                r_start = step if unit == response_ends[event] else -1
        target, key = SURVIVE, None
        if new_input:
            checkin = None
            if in_wait and checkin_wait:
                checkin = ("wait", wait[0])
            elif remark and r_start < 0:
                event, start = remark
                raw = spec["events"][event - 1]
                if raw.get("checkin_text") or raw.get("checkin") or spec.get("checkin_text"):
                    checkin = (f"remark_{event}", start)
            elif active_state and spec.get("null_remark") and has_checkin:
                checkin = ("null", active_state.start)
            if checkin and checkin_tail and in_wait and policy.wait_rule(spec) == "A":
                checkin = None
            if checkin:
                elapsed = clock - checkin[1]
                if checkin not in checked_in and 8 * RATE <= elapsed <= 10 * RATE:
                    target, key = WINDOW, checkin
                    if token == markers.r:
                        checked_in.add(checkin)
                elif (checkin_tail and checkin not in checked_in
                      and 10 * RATE < elapsed <= checkin_tail * RATE):
                    target = OVERDUE
                    if token == markers.r:
                        checked_in.add(checkin)
            elif r_start >= 0 and not p["mid_sentence"]:
                elapsed = clock - r_start
                if elapsed > 3 * RATE // 2:
                    target = OVERDUE
                elif elapsed >= RATE // 2:
                    target, key = WINDOW, ("R", r_start)

        prev = seq[index - 1]
        ptype = p["type"]
        if is_model[index - 1] and prev == markers.end and ptype == "after_reply_end":
            causal_type = "after_reply_end"
        elif p["at_wake"]:
            causal_type = "wake"
        elif not is_model[index - 1]:
            causal_type = "after_input"
        elif mode == "think" and is_text(prev):
            causal_type = "thought_boundary" if is_boundary(prev) else "mid_thought"
        else:
            causal_type = "other"

        due = p["final_t_open"]
        p.update(episode=episode, target=target, window=windows.setdefault((episode, key), len(windows))
                 if key is not None else -1, segment_elapsed=max(0, clock - segment_start),
                 r_elapsed=clock - r_start if r_start >= 0 else -1, position_type=POSITION_TYPES.index(causal_type),
                 prefix_mid_sentence=bool(state and mid_prefix[state.index]),
                 before_first_open=before_first_open, immediate_after_reply=causal_type == "after_reply_end",
                 gate_step=due < 0 or clock <= due + 3 * RATE // 2)
        if token == markers.r:
            before_first_open = False
            last_open = clock

    for index, clock, probe_episode in probes:
        arrival_i = bisect_right(arrival_clocks, clock - 1) - 1
        silence = clock - arrival_clocks[arrival_i] if arrival_i >= 0 else -1
        state_i = bisect_right(starts, clock - 1) - 1
        positions.append(dict(index=index, clock=clock, type="after_reply_end", at_wake=False,
                              policy="N", silence=silence, mid_sentence=False, is_opening=False, before_post_r_open=False,
                              r_start=-1, t_open=-1, final_t_open=-1,
                              episode=probe_episode if supervise_probes else -1,
                              target=SURVIVE if supervise_probes else PROBE, window=-1,
                              segment_elapsed=0, r_elapsed=-1, position_type=0, before_first_open=False,
                              prefix_mid_sentence=state_i >= 0 and mid_prefix[states[state_i].index],
                              immediate_after_reply=True, gate_step=False))
    positions.sort(key=lambda p: p["index"])
    if within_turn == "teacher_event":
        within_turn_targets(positions, contexts(trace, markers, positions), kind=kind,
                            truncated=trace.get("truncated", False))
    return positions


def collect(storage, run, base, n, *, checkin_tail=None):
    from analysis.exp02.rl_eot_calibration import rows
    from analysis.exp02.timing_boundary import boundary_test
    from analysis.exp02.timing_prepare import label_cache
    from rtstream.format import BASE_VOCAB, Ids
    from rtstream.timing_rl_pool import family
    from transformers import AutoTokenizer

    timing = storage / "runs/timing"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    markers = Ids.of(tok)
    if markers.r != h0.R_ID:
        raise ValueError("Unexpected [r] tokenizer ID")
    special = set(tok.all_special_ids)
    is_boundary = boundary_test(tok)

    def is_text(token):
        return token < BASE_VOCAB and token not in special

    label_path = timing / "b18/strict.json"
    labels, _ = label_cache(storage, [label_path], threshold=.5)
    previous_manifest = timing / "b33/positions.jsonl.gz"
    previous_digest = h0.sha256(previous_manifest)
    if previous_digest != h0.read_json(previous_manifest.parent / "collect.json")["manifest_sha256"]:
        raise ValueError("The B33 split manifest differs from its collection report")
    previous = {}
    for row in rows(previous_manifest):
        if previous.setdefault(row["item"], row["split"]) != row["split"]:
            raise ValueError(f"Inconsistent B33 item split for {row['item']}")

    cohort = []

    def add(source, trace, group):
        positions = listening_positions(trace, markers, is_boundary, is_text, labels, checkin_tail=checkin_tail)
        cohort.append(dict(source=source, item=trace["spec"]["id"], family=group, end=trace["clock"],
                           ids=trace["ids"][:positions[-1]["index"]] if positions else [], positions=positions))

    teacher = timing / "b30/export_bt4/arm_S"
    export = h0.export_data(teacher, n, tok, markers)
    if len(export) != n:
        raise ValueError(f"Expected {n} BT4 rows")
    for sid in sorted(export):
        spec, ids, model, clocks, arrivals, prompt, end, group = export.pop(sid)
        add("export", dict(spec=spec, ids=ids, roles=["model" if m else "env" for m in model],
                           clock_at=clocks, arrivals=arrivals, prompt_len=prompt, clock=end), group)
    rollout = timing / "b31/roll_bt"
    if not (rollout / "complete").is_file():
        raise ValueError("The B31 BT rollout is incomplete")
    dumps = sorted((rollout / "dump").glob("*.jsonl.gz"))
    for path in dumps:
        for trace in rows(path):
            spec = trace["spec"]
            add("rollout", trace, "wait" if policy.wait_rule(spec) else family(spec))
    if len({r["item"] for r in cohort if r["source"] == "rollout"}) != 2862:
        raise ValueError("Expected 2,862 distinct B31 rollouts")
    if len({(r["source"], r["item"]) for r in cohort}) != len(cohort):
        raise ValueError("Duplicate trace within a source")
    splits = item_split((r["item"] for r in cohort), previous)
    random.Random(0).shuffle(cohort)
    counts = defaultdict(Counter)
    heldout = defaultdict(list)
    for row in cohort:
        source, item = row["source"], row["item"]
        row["split"] = splits[item]
        if row["split"] == "heldout":
            heldout[source].append(item)
        stats = counts[f"{source}/{row['split']}"]
        stats["traces"] += 1
        stats["prefix_tokens"] += len(row["ids"])
        targets = {p["episode"] for p in row["positions"] if p["target"] in (WINDOW, OVERDUE)}
        episodes = {p["episode"] for p in row["positions"] if p["target"] != PROBE}
        stats["episodes"] += len(episodes)
        stats["event_episodes"] += len(targets)
        stats["survival_only_episodes"] += len(episodes - targets)
        stats["reopening_episodes"] += sum(e > 0 for e in episodes)
        stats["observed_reopenings"] += sum(p["episode"] > 0 and p["is_opening"] for p in row["positions"])
        stats.update(TARGETS[p["target"]] for p in row["positions"])
        stats["no_decision_traces"] += not episodes
        stats["checkin_window_steps"] += sum(p["target"] == WINDOW and p["r_elapsed"] < 0 for p in row["positions"])
    run.mkdir(parents=True, exist_ok=True)
    manifest = run / "positions.jsonl.gz"
    h0.save_positions_manifest(manifest, cohort)
    report = dict(counts=dict(counts), items_by_split=Counter(splits.values()), heldout_items=heldout,
                  reused_b33_items=len(splits.keys() & previous.keys()), traces=len(cohort),
                  prefixes=sum(bool(r["positions"]) for r in cohort),
                  source_dumps={str(p): h0.sha256(p) for p in dumps}, labels_sha256=h0.sha256(label_path),
                  b33_manifest_sha256=previous_digest, manifest_sha256=h0.sha256(manifest))
    if checkin_tail is not None:
        report["checkin_tail"] = checkin_tail
    h0.save_json(run / "collect.json", report)
    print(dict(counts), flush=True)


def extract(run, base, shard_rows, max_shards):
    from analysis.exp02.rl_eot_calibration import rows

    if shard_rows < 1 or max_shards < 0:
        raise ValueError("Shard size must be positive and max shards must be nonnegative")
    manifest = run / "positions.jsonl.gz"
    report = h0.read_json(run / "collect.json")
    digest = h0.sha256(manifest)
    if digest != report["manifest_sha256"]:
        raise ValueError("Positions manifest differs from collect report")
    out = run / "feats"
    out.mkdir(exist_ok=True)
    job = dict(manifest_sha256=digest, bt_row_sha256=h0.array_digest(h0.bt_row(base)), shard_rows=shard_rows,
               shards=math.ceil(report["prefixes"] / shard_rows))
    h0.extraction_manifest(out, job)
    def prefixes():
        for row in rows(manifest):
            if row["positions"]:
                for position in row["positions"]:
                    position["end"] = row["end"]
                yield row

    h0.extract_batches(base, out, prefixes(), job, max_shards, head_chunk=128)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "extract", "fit", "gates", "smoke"))
    storage = Path(rtpaths.root())
    parser.add_argument("--run", type=Path, default=storage / "runs/timing/b34")
    parser.add_argument("--base", type=Path, default=storage / "runs/timing/b30/sft_bt_s0/final")
    parser.add_argument("--export-rows", type=int, default=3000)
    parser.add_argument("--checkin-tail", type=int, choices=[12], help="B36 check-in overdue cutoff in seconds")
    parser.add_argument("--shard-rows", type=int, default=300)
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--arm", choices=(*ARMS, "causal"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.phase == "collect":
        collect(storage, args.run, args.base, args.export_rows, checkin_tail=args.checkin_tail)
    elif args.phase == "extract":
        extract(args.run, args.base, args.shard_rows, args.max_shards)
    else:
        from analysis.exp02 import decision_head_h1_fit as fit
        getattr(fit, args.phase)(args)


if __name__ == "__main__":
    main()
