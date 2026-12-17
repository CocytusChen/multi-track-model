"""Sample DAgger slices, profile rollouts, repair timing violations, and mix SFT data.

The original runs used a different directory name for rounds 1 and 2.
Use --out and --round1-repairs to point to those archived directories and files.
"""

from rtstream import paths as rtpaths

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import chain, groupby
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    # The rollout used Punkt. Set the default before importing the renderer,
    # which reads RT_SENT once at import time.
    os.environ.setdefault("RT_SENT", "punkt")

from analysis.exp02 import mix_export as mix, p3_metrics, timing_eval, timing_policy as policy
from analysis.exp02 import rl_eot_calibration as cal
from analysis.exp02.mix_export_eval import EvalIndex, eval_source_ids, general_source_aliases, load_para_whitelist
from analysis.exp02.mix_export_eval import question, source_ids
from analysis.exp02.p3v3_mix_gate import contamination_hits
from analysis.exp02.p3v3_mix_export import MAX_LEN, verify_sft_loader
from analysis.exp02.timing_prepare import label_cache
from analysis.exp02.turnstate_export import align_source
from analysis.exp02.turnstate_stats import boundaries
from rtstream.format import Ids, STEPS_PER_TICK, TS_IDS
from rtstream.timing_rl_pool import family

# Simultaneous opening flags retain every label. Prefer the most specific for repair reporting.
TYPES = ("late", "null_violation", "mid_sentence", "too_early")
FLAGS = {name: "too_late" if name == "late" else name for name in TYPES}
MISMATCH_LIMIT = .25
BT_EXPORT = "export_bt_late"
BTW_EXPORT = "export_btw"
BT_SKIP_REASONS = ("intermediate_input", *(f"early_{kind}" for kind in TYPES[1:]))
THOUGHT_MIN = 20
THOUGHT_GUARD = round(.3 * policy.RATE)
COMPUTATION = {"gsm8k", "lmath", "corr"}
POOL_QUOTAS = {"null": 900, "dolly_k1plus": 700, "dolly_k0": 500, "gsm8k": 450, "corr": 450}
WAIT_SLICE_SIZE = 400
WAIT_ID_PREFIXES = ("wait_A/", "wait_B/", "timing_wait_")
FORMS = ("speech", "paste", "typing")
CUT_TYPES = ("wake", "thought_end", "mid_thought", "early_variants")
SKIP_REASONS = (
    "no_wake_decision", "arrival_mismatch_count", "arrival_mismatch_tokens", "arrival_mismatch_clocks",
    "no_export_opening", "export_opened_before_cut", "negative_delta", "arrival_in_shift", "no_export_boundary",
    "negative_delta_input", "wait_suffix_checkin", "wait_outside_explicit",
    "gate_failure", "guard_mid_thought_computation", "not_trained_at_cut",
)


@dataclass(frozen=True)
class Violation:
    type: str
    clock: int
    cut_clock: int | None
    cut_position: int | None
    prefix: int | None
    due_clock: int | None = None
    cut_type: str | None = None
    skip_reason: str | None = None


def wake_decisions(trace, ids):
    """Model positions following timer wakes or input that interrupted a sleep."""
    wakes, inputs = set(ids.wake_k.values()), set(ids.in_d.values())
    sleeping, woken = False, False
    for i in range(trace["prompt_len"], len(trace["ids"])):
        token, role = trace["ids"][i], trace["roles"][i]
        if role == "model":
            if woken:
                yield i
            sleeping, woken = ids.sleep_ticks(token) is not None, False
        elif token in wakes or (sleeping and token in inputs):
            woken = True


def late_cut(trace, ids, due, deadline, prefix):
    """Choose the action at the first wake, the thought boundary, or the guard's mid-thought cut."""
    clocks = trace["clock_at"]
    model = [i for i in range(trace["prompt_len"], len(clocks)) if trace["roles"][i] == "model"]
    j = bisect_left([clocks[i] for i in model], due)
    if j == len(model):
        return Violation("late", deadline, None, None, prefix, due, skip_reason="no_wake_decision")
    tokens = trace["ids"]
    controls = {ids.t, ids.r, ids.end, ids.sleep, *ids.sleep_k.values()}
    previous_mode = next((tokens[i] for i in reversed(model[:j]) if tokens[i] in controls), None)
    if previous_mode == ids.t:
        limit = due + policy.OPEN_GRACE + THOUGHT_GUARD
        boundary = next((k for k in range(j, len(model)) if tokens[model[k]] in controls), None)
        if boundary is not None:
            at = model[boundary]
            close = tokens[at] == ids.end
            if clocks[at] <= limit:
                # The explicit closer stays in the prefix. A mode switch or sleep is itself the next decision.
                if boundary + int(close) < len(model):
                    cut = model[boundary + int(close)]
                    return Violation("late", deadline, clocks[cut], cut, prefix, due, "thought_end")
                return Violation("late", deadline, None, None, prefix, due, "thought_end", "no_wake_decision")
        elif trace["clock"] <= limit:
            return Violation("late", deadline, None, None, prefix, due, skip_reason="no_wake_decision")
        if trace["spec"]["task"] in COMPUTATION:
            return Violation("late", deadline, None, None, prefix, due, "mid_thought", "guard_mid_thought_computation")
        cut = model[j]
        return Violation("late", deadline, clocks[cut], cut, prefix, due, "mid_thought")
    cut = next((i for i in wake_decisions(trace, ids) if clocks[i] >= due), None)
    return Violation("late", deadline, clocks[cut] if cut is not None else None, cut, prefix, due,
                     "wake", "no_wake_decision" if cut is None else None)


def profile_episode(trace, labels, tok, ids):
    spec, arrivals, end = trace["spec"], trace["arrivals"], trace["clock"]
    clocks = trace["clock_at"]
    options = dict(end=end, threshold=.5)
    states = list(policy.states(spec, arrivals, labels, **options))
    actions = policy.timeline(spec, arrivals, labels, **options)
    nulls = timing_eval.null_intervals(spec, arrivals, states, end)
    replies = list(timing_eval.segments(trace, tok))
    opens, violations = [], []
    positions = (i for i, (t, role) in enumerate(zip(trace["ids"], trace["roles"], strict=True))
                 if t == ids.r and role == "model")
    for pos, flags in zip(positions, timing_eval.opening_flags(spec, arrivals, states, nulls, replies), strict=True):
        if not flags["checkin"]:
            opens.append(clocks[pos])
        violations.extend(Violation(name, clocks[pos], clocks[pos], pos, flags["prefix"], cut_type="early_variants")
                          for name in TYPES[1:] if flags[name])
    for action, _, deadline in timing_eval.policy_late_prefixes(states, actions, opens):
        violations.append(late_cut(trace, ids, action.step, deadline, action.prefix))
    violations.sort(key=lambda v: (v.clock, v.cut_position if v.type in TYPES[1:] else -1, TYPES.index(v.type)))

    # Same observed horizon and arrivals for both scorers, including reply-triggered events.
    context = dict(spec=spec, clock=end, arrivals=[a for a in arrivals if not a[1]
                   or spec["events"][a[1] - 1]["anchor"] == "input_end"])
    scored = timing_eval.score(trace, context, labels, tok, threshold=.5, policy_late=True)
    legacy = timing_eval.score_timing(spec, arrivals, labels, replies, **options)
    flags = {key: any(v.type == name for v in violations) for name, key in FLAGS.items()}
    disagreements = {key: {"profile": value, "timing_eval": scored[key]}
                     for key, value in flags.items() if value != scored[key]}
    legacy_differences = {key: {"profile": value, "timing_eval": legacy[key]}
                          for key, value in flags.items() if value != legacy[key]}
    return dict(id=spec["id"], family="wait" if policy.wait_rule(spec) else family(spec), kind=spec["kind"], flags=flags,
                policy=scored["policy"], violations=[asdict(v) for v in violations],
                first=asdict(violations[0]) if violations else None, disagreements=disagreements,
                legacy_differences=legacy_differences)


def rollout_paths(root, seed=0):
    if not (root / "complete").is_file():
        raise ValueError(f"{root}: waiting for complete")
    name = f"tsample_c0_r1.0_seed{seed}.jsonl"
    paths = sorted((root / "dump").glob(name + "*"))
    if not paths or any(p.name not in {name, name + ".gz"} for p in paths):
        raise ValueError(f"{root}: missing or unexpected seed-{seed} dumps")
    return paths


def slice_context(specs, tok):
    """Recover the prepared units missing from threshold_eval's on-disk specs."""
    from rtstream.eval.threshold_eval import plans_for
    from rtstream.stable_tok import StableTokenizer

    prepared = []
    plans = plans_for(specs.values(), tok, Ids.of(tok), StableTokenizer(tok), prepared_specs=prepared)
    return {spec["id"]: dict(spec=spec, arrivals=[(clock, 0, i, len(tokens), onset)
                                                 for i, (clock, tokens, _, onset) in enumerate(plan.arrivals)])
            for spec, plan in zip(prepared, plans, strict=True)}


def trace_rows(paths, expected, tok):
    seen, expected_ids = set(), set(expected)
    for path in paths:
        for trace in cal.rows(path):
            sid = trace["spec"]["id"]
            if sid not in expected_ids or sid in seen:
                raise ValueError(f"{path}: unexpected or duplicate slice spec {sid}")
            seen.add(sid)
            if "units" not in trace["spec"]:
                context = expected[sid]
                if [tuple(a) for a in policy.main_arrivals(trace["arrivals"])] != context["arrivals"]:
                    raise ValueError(f"{path}: {sid} cannot recover prepared units with the current rollout settings")
                trace["spec"] = context["spec"]
            yield path, p3_metrics.derive_kinds(trace, tok)
    if seen != expected_ids:
        raise ValueError(f"Dumps missing {len(expected_ids - seen)} slice specs")


def profile(paths, expected, labels, tok, out, *, inputs=None):
    ids = Ids.of(tok)
    episodes = {trace["spec"]["id"]: dict(profile_episode(trace, labels, tok, ids), dump=str(path))
                for path, trace in trace_rows(paths, expected, tok)}
    groups = defaultdict(Counter)
    for row in episodes.values():
        for group in ("overall", row["family"], row["kind"]):
            counts = groups[group]
            counts["episodes"] += 1
            if row["first"]:
                counts["any"] += 1
                counts[row["first"]["type"]] += 1
    disagreements = {sid: row["disagreements"] for sid, row in episodes.items() if row["disagreements"]}
    legacy = {sid: row["legacy_differences"] for sid, row in episodes.items() if row["legacy_differences"]}
    early = sum(groups["overall"][t] for t in TYPES[1:])
    late = groups["overall"]["late"]
    result = dict(episodes=episodes, counts=groups, disagreements=disagreements, legacy_differences=legacy,
                  early_dominated=early > late, inputs=inputs or {}, dumps={str(path): mix.sha256(path) for path in paths})
    write_status(out / "profile.json", result)
    table = ["| Group | Episodes | Any | Late | Null window | Mid-sentence | Too early |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for group in sorted(groups, key=lambda group: (group != "overall", group)):
        counts = groups[group]
        table.append("| " + " | ".join([group, *(str(counts[k]) for k in ("episodes", "any", *TYPES))]) + " |")
    comparison = "outnumber" if early > late else "match" if early == late else "trail"
    table.extend(["", f"Early variants ({early}) {comparison} late violations ({late}).",
                  f"Timing evaluator disagreements **{len(disagreements)}**.",
                  f"Legacy fixed-deadline differences **{len(legacy)}**.",
                  "Simultaneous opening violations count once in the table, in the order null window, "
                  "mid-sentence, too early. The JSON retains all flags and events."])
    (out / "profile.md").write_text("\n".join(table) + "\n")
    if disagreements:
        raise AssertionError(f"{len(disagreements)} timing_eval disagreements. See {out / 'profile.json'}")
    return result


@dataclass(frozen=True)
class Token:
    id: int
    clock: int
    model: int
    reply: int = 0
    think: int = 0


def trace_tokens(trace):
    return [Token(t, clock, int(role == "model"), int(kind == "reply"), int(kind == "think"))
            for t, clock, role, kind in zip(trace["ids"], trace["clock_at"], trace["roles"], trace["kinds"], strict=True)]


def export_retime(row):
    timing = row.get("timing_policy", {})
    return timing.get("final_opening", timing)


def export_tokens(row, receipt, raw, ids):
    """Rebuild export clocks, undoing the timer insertion and tail trim before source alignment."""
    seq, mask = row["input_ids"], row["model"]
    reply = mix.expand_mask(receipt["reply"], len(seq))
    think = mix.expand_mask(receipt["think"], len(seq))
    timing = export_retime(row)
    trim = timing.get("null_trim")
    timers = timing["timers"] if timing.get("treatment") == "retime_later" else []
    delta = timing["opening"] - timing["old"] if timers else 0
    end = trim["end"] if trim else raw["clock"] + delta
    if row.get("boundary_open"):
        # BT stores the written overlay clocks and schedule. Its last edited opening
        # records the cumulative shift of the model trajectory through the tail.
        edits = row.get("boundary_edits")
        delay = (max(edits, key=lambda edit: edit["ordinal"])["delay_steps"] if edits
                 else row["boundary_open"]["delay_steps"])
        clocks = row["clock_at"]
        return ([Token(*fields) for fields in zip(seq, clocks, mask, reply, think, strict=True)],
                row["arrivals"], max(clocks[-1], end + delay))
    at = timing["splice"] if timers else 0
    keep = trim["keep"] if trim else len(seq)
    indices = list(range(at)) + list(range(at + 2 * len(timers), keep))
    retained = dict(row, input_ids=[seq[i] for i in indices])
    trimmed_raw, trim_clock = raw, None
    if trim:
        raw_cut = bisect_left(raw["clock_at"], trim["end"] - delta)
        last = raw_cut - 1
        model = raw["roles"][last] == "model"
        sleeping = model and ids.sleep_ticks(raw["ids"][last]) is not None
        trim_clock = raw["clock_at"][last] + int(model and not sleeping) + delta
        stop = last if sleeping else raw_cut
        trimmed_raw = dict(raw, **{k: raw[k][:stop] for k in ("ids", "roles", "kinds", "clock_at")})
    clocks, _ = align_source(retained, dict(think=mix.compact_mask([think[i] for i in indices])), trimmed_raw)
    if timers:
        inserted = []
        clock = timing["old"]
        for timer in timers:
            inserted.extend((clock, clock + 1 + STEPS_PER_TICK * timer))
            clock = inserted[-1]
        if clock != timing["opening"] or clocks[at] != timing["old"] or seq[at + len(inserted)] != ids.r:
            raise ValueError(f"{row['id']}: B21 opening splice disagrees with source clocks")
        clocks = clocks[:at] + inserted + [clock + delta for clock in clocks[at:]]
    if trim:
        for timer in trim["timers"]:
            clocks.extend((trim_clock, trim_clock + 1 + STEPS_PER_TICK * timer))
            trim_clock = clocks[-1]
        if trim["timers"]:
            clocks.pop()
    def shifted(step):
        return step + delta if timers and step > timing["old"] else step

    arrivals = [(shifted(step), utt, idx, size, shifted(onset) if onset is not None else None)
                for step, utt, idx, size, onset in raw["arrivals"]]
    return [Token(*fields) for fields in zip(seq, clocks, mask, reply, think, strict=True)], arrivals, end


def arrival_blocks(tokens, prompt_len, ids):
    """Yield the input marker and its payload at the actual delivery clock."""
    markers = set(ids.in_d.values())
    other = set(ids.wake_k.values()) | set(ids.now_s.values())
    i = prompt_len
    while i < len(tokens):
        token = tokens[i]
        if token.model or token.id not in markers:
            i += 1
            continue
        j = i + 1
        while j < len(tokens) and not tokens[j].model and tokens[j].id not in markers | other:
            if tokens[j].clock != token.clock:
                raise ValueError("input payload clock differs from its marker")
            j += 1
        yield i, j
        i = j


def delivered_units(tokens, blocks, arrivals):
    """Map each nonempty delivered unit to its input block and payload positions."""
    pending = iter(a for a in arrivals if a[3])
    for start, stop in blocks:
        pos = start + 1
        while pos < stop:
            a = next(pending, None)
            if a is None or a[0] > tokens[start].clock or pos + a[3] > stop:
                raise ValueError(f"input block at step {tokens[start].clock} disagrees with the arrival schedule")
            yield a, start, pos, pos + a[3]
            pos += a[3]


def wait_reply_normalizer(receipts, tok):
    def normalize(sid, episode):
        if tok is None or receipts[sid]["provenance"]["source"] != "p3_wait":
            return episode
        from analysis.exp02.timing_export import wait_reply_edits

        spans = mix.compact_mask([kind == "reply" for kind in episode["kinds"]])
        edits = wait_reply_edits(episode["ids"], spans, tok)
        if not edits:
            return episode
        ids, roles, kinds, clocks = (episode[key][:] for key in ("ids", "roles", "kinds", "clock_at"))
        for start, stop, tokens in reversed(edits):
            ids[start:stop] = tokens
            roles[start:stop] = ["model"] * len(tokens)
            kinds[start:stop] = ["reply"] * len(tokens)
            clocks[start:stop] = [clocks[min(start + i, stop - 1)] for i in range(len(tokens))]
        return dict(episode, ids=ids, roles=roles, kinds=kinds, clock_at=clocks)
    return normalize


def export_main_records(source, spec_ids, ids, *, tok=None):
    """Recover the recorded main schedule and payload for each selected streaming row."""
    source = Path(source)
    receipts = unique_index(r for r in mix.rows(source / "selection_ids.jsonl")
                            if r["kind"] == "streaming" and r["id"] in spec_ids)
    teachers = unique_index(row for row in mix.rows(source / "streaming.jsonl") if row["id"] in spec_ids)
    skipped = {sid: "streaming row missing from export" for sid in spec_ids - teachers.keys()}
    wanted, *_ = cal.episode_sources(source / "streaming.jsonl", only_ids=spec_ids, unresolved=skipped)
    for path in list(wanted):
        if not Path(path).is_file():
            skipped.update({sid: f"source episode file missing: {path}" for sid, _ in wanted.pop(path).values()})
    records = {}
    normalizer = wait_reply_normalizer(receipts, tok)
    for sid, raw, _ in cal.selected_episodes(wanted, unresolved=skipped, normalize_reply=normalizer):
        try:
            row = teachers[sid]
            tokens, arrivals, _ = export_tokens(row, receipts[sid], raw, ids)
            blocks = arrival_blocks(tokens, row["prompt_len"], ids)
            delivery = main_delivery(tokens, blocks, arrivals)
            payloads = {idx: payload for idx, _, payload in delivery}
            main = policy.main_arrivals(arrivals)
            units = raw["spec"]["units"]
            if not main or sorted(a[2] for a in main) != list(range(len(units))):
                raise ValueError("main arrival indices disagree with the recorded text units")
            schedule = [(step, payloads[idx] if size else [], idx == len(units) - 1, onset, idx)
                        for step, _, idx, size, onset in main]
            spec = raw["spec"]
            if (window := row.get("timing_policy", {}).get("window")) and policy.wait_window(spec) != tuple(window):
                raise ValueError("recorded wait window differs from export")
            records[sid] = dict(arrivals=schedule, delivery=delivery, spec=spec, export=source,
                                retimed=export_retime(row).get("treatment") == "retime_later")
        except (ValueError, KeyError) as error:
            skipped[sid] = f"cannot recover recorded main arrivals: {error}"
    for sid in spec_ids - records.keys() - skipped.keys():
        skipped[sid] = "streaming row has no resolvable source episode"
    return records, skipped


def export_assignments(sources, spec_ids):
    """Find exactly one eligible streaming row per spec across the requested exports."""
    manifests = {source: json.loads((source / "manifest.json").read_text()).get("timing_policy", {})
                 if (source / "manifest.json").is_file() else {} for source in sources}
    # The timing arm and its no-wait W2 variant share the base corpus. In this
    # pairing the timing arm supplies only the rows W2 dropped.
    paired = any(manifest.get("no_wait") for manifest in manifests.values())
    assignments = defaultdict(set)
    remaining = set(spec_ids)
    for source in sources:
        wait_only = paired and bool(manifests[source].get("wait"))
        matched = set()
        for row in mix.rows(source / "streaming.jsonl"):
            sid = row["id"]
            if sid in spec_ids and (not wait_only or row["provenance"]["source"] == "p3_wait"):
                if sid in matched or sid not in remaining:
                    raise AssertionError(f"{sid}: resolves in more than one export row")
                matched.add(sid)
        assignments[source].update(matched)
        remaining.difference_update(matched)
    if remaining:
        raise AssertionError(f"{len(remaining)} specs have no export row, including {min(remaining)}")
    return assignments


def resolve_export_records(sources, spec_ids, ids, *, tok=None):
    records, skipped = {}, {}
    arms = [path / "arm_S" if (path / "arm_S" / "streaming.jsonl").is_file()
            and not (path / "streaming.jsonl").is_file() else path for path in map(Path, sources)]
    for source, selected in export_assignments(arms, spec_ids).items():
        if selected:
            found, errors = export_main_records(source, selected, ids, tok=tok)
            records.update(found)
            skipped.update(errors)
    if skipped or records.keys() != spec_ids:
        raise AssertionError(f"Unresolved export arrivals for {len(skipped)} specs: {list(skipped.items())[:5]}")
    return records


def main_delivery(tokens, blocks, arrivals):
    return [(a[2], tokens[marker].clock, [t.id for t in tokens[start:stop]])
            for a, marker, start, stop in delivered_units(tokens, blocks, arrivals) if a[1] == 0]


def first_difference(expected, actual):
    index = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b),
                 min(len(expected), len(actual)))
    return dict(unit=index, export=expected[index:index + 3], actual=actual[index:index + 3],
                export_count=len(expected), actual_count=len(actual))


def preflight(specs, records, skipped, tok):
    from rtstream.eval.threshold_eval import plans_for, recorded_main
    from rtstream.stable_tok import StableTokenizer

    ids = Ids.of(tok)
    selected = [spec for sid, spec in specs.items() if sid in records]
    plans = plans_for(selected, tok, ids, StableTokenizer(tok), export_records=records)
    differences = {}
    for spec, plan in zip(selected, plans, strict=True):
        sid = spec["id"]
        actual = recorded_main(plan.machine(ids))
        expected = records[sid]["arrivals"]
        if actual != expected:
            differences[sid] = first_difference(expected, actual)
    by_export = Counter(str(record["export"]) for record in records.values())
    return dict(specs=len(specs), plans_built=len(plans), matching=len(plans) - len(differences),
                retimed=sum(record["retimed"] for record in records.values()),
                asr_noise=sum(bool(record["spec"].get("asr_noise")) for record in records.values()),
                by_export=by_export, skipped=skipped, differences=differences)


def verify_main_dumps(paths, records, skipped, tok):
    ids = Ids.of(tok)
    seen, differences, delivery_differences = set(), {}, {}
    for path in paths:
        for trace in cal.rows(path):
            sid = trace["spec"]["id"]
            if sid not in records or sid in seen:
                differences[sid] = dict(error="unexpected or duplicate dump row", path=str(path))
                continue
            seen.add(sid)
            expected = records[sid]["arrivals"]
            actual = [tuple(a) for a in trace.get("main_arrivals", ())]
            metadata = [(a[0], a[2], a[3], a[4]) for a in policy.main_arrivals(trace["arrivals"])]
            expected_meta = [(step, idx, len(payload), onset) for step, payload, _, onset, idx in expected]
            if actual != expected:
                differences[sid] = first_difference(expected, actual)
            if metadata != expected_meta:
                differences.setdefault(sid, {})["schedule_metadata"] = first_difference(expected_meta, metadata)
            if trace["spec"].get("units") != records[sid]["spec"]["units"]:
                differences.setdefault(sid, {})["text_units"] = "dump units differ from recorded export text"
            try:
                tokens = trace_tokens(p3_metrics.derive_kinds(trace, tok))
                blocks = arrival_blocks(tokens, trace["prompt_len"], ids)
                delivery = main_delivery(tokens, blocks, trace["arrivals"])
                if delivery != records[sid]["delivery"]:
                    delivery_differences[sid] = first_difference(records[sid]["delivery"], delivery)
            except ValueError as error:
                delivery_differences[sid] = dict(error=str(error))
    for sid in records.keys() - seen:
        differences[sid] = dict(error="missing dump row")
    return dict(expected=len(records), checked=len(seen), matching=len(seen - differences.keys()),
                skipped=skipped, differences=differences, delivery_differences=delivery_differences)


def heard(tokens, blocks, end):
    return [(t.id, t.clock) for start, stop in blocks for t in tokens[start + 1:stop] if t.clock <= end]


def opening_anchored(spec, arrival):
    utt = arrival[1]
    events = spec.get("events", ())
    return 0 < utt <= len(events) and events[utt - 1]["anchor"] in {"reply_start", "reply_end", "after_reply"}


def fixed_arrivals(spec, arrivals):
    return [a for a in arrivals if not opening_anchored(spec, a)]


def scheduled(arrivals, end):
    return [tuple(a) for a in arrivals if a[0] <= end]


def fixed_delivery(tokens, units, spec, end, *, before=None, after=0):
    return [(t.id, t.clock) for a, _, start, stop in units
            if start >= after and (before is None or stop <= before) and not opening_anchored(spec, a)
            for t in tokens[start:stop] if t.clock <= end]


def opening_offsets(trace, tokens, units, cut, ids, *, retime=None):
    anchors = {i + 1: clock for i, _, clock in trace.get("fired", ())}
    old, delta = retime or (0, 0)
    if delta:
        anchors = {utt: clock + (delta if clock >= old else 0) for utt, clock in anchors.items()}
    spec = trace["spec"]
    offsets = []
    for a, marker, start, stop in units:
        if stop > cut or not opening_anchored(spec, a):
            continue
        step, utt, index, _, onset = a
        event = spec["events"][utt - 1]
        trigger = anchors.get(utt)
        if trigger is None and event["anchor"] == "reply_start":
            trigger = next((t.clock for t in tokens if t.model and t.id == ids.r), None)
        if trigger is None:
            raise ValueError(f"{spec['id']}: missing trigger for opening-anchored event {utt}")
        offsets.append((utt, index, step - trigger, None if onset is None else onset - trigger,
                        tokens[marker].clock - trigger, tuple(t.id for t in tokens[start:stop])))
    return offsets


def arrival_mismatch(w2, teacher, w2_clocks, teacher_clocks):
    if len(w2) != len(teacher) or len(w2_clocks) != len(teacher_clocks):
        return "arrival_mismatch_count"
    if [t for t, _ in w2] != [t for t, _ in teacher]:
        return "arrival_mismatch_tokens"
    if w2 != teacher or w2_clocks != teacher_clocks:
        return "arrival_mismatch_clocks"
    return None


def teacher_boundaries(tokens, prompt_len, ids):
    trace = dict(ids=[t.id for t in tokens], clock_at=[t.clock for t in tokens], prompt_len=prompt_len,
                 kinds=["think" if t.think else "reply" if t.reply else None for t in tokens],
                 roles=["model" if t.model else "env" for t in tokens])
    return sorted(set(wake_decisions(trace, ids)) | {i for i, *_ in boundaries(trace)})


def masked_pad(start, stop, inputs, ids):
    """Pad to the source boundary, interrupting a sleep on an input or a forced grid wake."""
    pad, forced, clock = [], 0, start
    for arrivals in [*inputs, []]:
        target = arrivals[0].clock if arrivals else stop
        if clock < target:
            gap = target - clock
            timers, duration = policy.sleep_timers(gap)
            for timer in timers:
                pad.append(Token(ids.sleep_k[timer], clock, 1))
                clock = min(clock + 1 + STEPS_PER_TICK * timer, target)
                if clock < target or not arrivals:
                    pad.append(Token(ids.wake_k[timer], clock, 0))
                if clock == target:
                    break
            forced += int(not arrivals and duration != gap)
        pad.extend(arrivals)
        clock = target
    return pad, forced


def shift_suffix(teacher, boundary, units, spec, delta, *, moves_with_reply=None):
    """Shift the model trajectory and opening-anchored input, keeping fixed input on its clock."""
    if moves_with_reply is None:
        def moves_with_reply(arrival):
            return opening_anchored(spec, arrival)
    shifts, splits = {}, {}
    for marker, group in groupby(units, key=lambda x: x[1]):
        if marker < boundary:
            continue
        runs = [(shift, list(run)) for shift, run in groupby(group, key=lambda u: (
            delta if moves_with_reply(u[0]) else 0))]
        for i, (shift, run) in enumerate(runs):
            start, stop = run[0][2], run[-1][3]
            shifts.update(dict.fromkeys(range(start, stop), shift))
            if i == 0:
                shifts[marker] = shift
            else:
                # The driver may have merged several units under one input marker.
                # Keep a marker with each group if the splice moves them apart.
                splits[start] = Token(teacher[marker].id, teacher[marker].clock + shift, 0)
    suffix = []
    for i, token in enumerate(teacher[boundary:], boundary):
        if i in splits:
            suffix.append(splits[i])
        suffix.append(Token(token.id, token.clock + shifts.get(i, delta), token.model, token.reply, token.think))
    return sorted(suffix, key=lambda t: (t.clock, t.model))


def gap_has_input(start, stop, arrivals, deliveries):
    return any(start <= step <= stop for step in chain((a[0] for a in arrivals), deliveries))


def intermediate_input(suffix, arrivals, teacher, units, boundary, ids):
    """Check main schedule and delivery clocks within the first spliced reply."""
    model = (token for token in suffix if token.model)
    opening = next(model).clock
    end = opening
    for token in model:
        end = token.clock
        if token.id in (ids.end, ids.t, ids.r) or ids.sleep_ticks(token.id) is not None:
            break
    # Primary input retains its original clocks in shift_suffix.
    main = policy.main_arrivals(arrivals)
    delivered = (teacher[marker].clock for a, marker, _, _ in units if a[1] == 0 and marker >= boundary)
    return any(opening < clock <= end for clock in chain((a[0] for a in main), delivered))


def gate_row(row, receipt, prefix, output, teacher_suffix, expected_suffix, expected_inputs, violation, ids,
             arrivals, opening_clock, tok, *, negative_gap_clear=False):
    from analysis.exp02.p3v3_mix_gate import box_gate
    from rtstream import p2_filter

    cut, clock = violation.cut_position, violation.cut_clock
    late = violation.type == "late"
    m = row["model"]
    target = next((t for t, trained in zip(output, m, strict=True) if trained), None)
    teacher_target = next((t for t in teacher_suffix if t.model), None)
    target_start = len(output) - len(expected_suffix)
    actual_reply = [t for t, take in zip(row["input_ids"], mix.expand_mask(receipt["reply"], len(m)), strict=True)
                    if take]
    shift_ok = (negative_gap_clear if late and clock < opening_clock else
                not policy.crosses_input(arrivals, opening_clock, clock) if late else True)
    checks = dict(
        prefix_mask=row["input_ids"][:cut] == [t.id for t in prefix] and not any(m[:cut]),
        input_identity=heard(output, list(arrival_blocks(output, row["prompt_len"], ids)), float("inf"))
        == expected_inputs,
        environment_mask=all(label == (t.model if i >= cut else 0)
                             for i, (t, label) in enumerate(zip(output, m, strict=True)))
        and not any(m[i] for start, stop in arrival_blocks(output, row["prompt_len"], ids)
                    for i in range(start, stop)),
        first_action=bool(target and teacher_target) and (
            (target.id == ids.r and target.clock == clock) if late else
            m.index(1) == cut and target.id != ids.r and target.clock == clock),
        reply_identity=(not late or bool(actual_reply)) and actual_reply == [t.id for t in teacher_suffix if t.reply],
        suffix_identity=output[-len(expected_suffix):] == expected_suffix if expected_suffix else False,
        timing_shift=(row["provenance"]["delta"] == clock - opening_clock and shift_ok) if late else
        row["provenance"]["delta"] == 0 and output[-len(teacher_suffix):] == teacher_suffix,
        monotone_clock=all(a.clock <= b.clock for a, b in zip(output, output[1:])),
        max_length=len(output) <= MAX_LEN,
    )
    sleeps = {ids.sleep, *ids.sleep_k.values()}
    env = {*ids.in_d.values(), *ids.wake_k.values(), *ids.now_s.values()}
    control = env | sleeps | {ids.r, ids.t, ids.end, *TS_IDS}
    _, mask_errors = mix.check_mask("streaming", row, receipt, (env, sleeps, control))
    checks["mix_gate_mask"] = not mask_errors
    rep = mix.expand_mask(receipt["reply"], len(m))
    think = mix.expand_mask(receipt["think"], len(m))
    checks["receipt_token_kind"] = all(not (r and t) and not ((r or t) and not trained)
                                       for r, t, trained in zip(rep, think, m, strict=True))
    checks["mix_gate_boxes"] = not box_gate(row["input_ids"], receipt, len(output), tok, control) and (
        r"\boxed" not in tok.decode(actual_reply))
    checks["mix_gate_cue_leak"] = not p2_filter.cue_leak(tok.decode(actual_reply))
    return checks


def repair_episode(trace, row, receipt, raw, violation, dump, tok, ids, *, round_number=1):
    if round_number == "bt" and violation.type != "late":
        return None, dict(reason=f"early_{violation.type}")
    cut, clock = violation.cut_position, violation.cut_clock
    if cut is None:
        return None, dict(reason=violation.skip_reason or "no_wake_decision")
    student = trace_tokens(trace)
    teacher, arrivals, end = export_tokens(row, receipt, raw, ids)
    w2_blocks = list(arrival_blocks(student, trace["prompt_len"], ids))
    blocks = list(arrival_blocks(teacher, row["prompt_len"], ids))
    wait = row.get("timing_policy", {}) if row["provenance"].get("source") == "p3_wait" else {}
    final_clock = wait["final_opening"]["opening"] if wait else None
    openings = {i: token.clock for i, token in enumerate(teacher) if token.model and token.id == ids.r}
    opening = next((i for i, step in openings.items() if not wait or step == final_clock), None)
    if wait and opening is None:
        raise ValueError(f"{row['id']}: missing post-wait export opening")
    old = teacher[opening].clock if opening is not None else None
    late = violation.type == "late"
    delta = clock - old if late and old is not None else 0
    negative_gap_clear = False
    if late and delta < 0 and round_number in (2, "bt"):
        gap_arrivals = chain(trace["arrivals"], arrivals)
        deliveries = chain((student[i].clock for i, _ in w2_blocks), (teacher[i].clock for i, _ in blocks))
        negative_gap_clear = not gap_has_input(clock, old, gap_arrivals, deliveries)
        if not negative_gap_clear:
            return None, dict(reason="negative_delta_input")
    span = max(clock, end + max(0, delta))
    student_units = list(delivered_units(student, w2_blocks, trace["arrivals"]))
    teacher_units = list(delivered_units(teacher, blocks, arrivals))
    w2_input = fixed_delivery(student, student_units, trace["spec"], span)
    teacher_input = fixed_delivery(teacher, teacher_units, raw["spec"], span)
    w2_clocks = scheduled(fixed_arrivals(trace["spec"], trace["arrivals"]), span)
    fixed_teacher = fixed_arrivals(raw["spec"], arrivals)
    teacher_clocks = scheduled(fixed_teacher, span)
    mismatch = arrival_mismatch(w2_input, teacher_input, w2_clocks, teacher_clocks)
    if mismatch:
        index = next((i for i, pair in enumerate(zip(w2_input, teacher_input)) if pair[0] != pair[1]),
                     min(len(w2_input), len(teacher_input)))
        scheduled_index = next((i for i, pair in enumerate(zip(w2_clocks, teacher_clocks)) if pair[0] != pair[1]),
                               min(len(w2_clocks), len(teacher_clocks)))
        w2_main = scheduled(policy.main_arrivals(trace["arrivals"]), span)
        export_main = scheduled(policy.main_arrivals(arrivals), span)
        details = dict(first_delivery_difference=index, w2_count=len(w2_input), export_count=len(teacher_input),
                       first_schedule_difference=scheduled_index,
                       w2_scheduled_count=len(w2_clocks), export_scheduled_count=len(teacher_clocks),
                       w2_scheduled_clocks=w2_clocks[scheduled_index:scheduled_index + 5],
                       export_scheduled_clocks=teacher_clocks[scheduled_index:scheduled_index + 5],
                       main_schedule_equal=w2_main == export_main,
                       text_equal=trace["spec"].get("text") == raw["spec"].get("text"),
                       export_treatment=row.get("timing_policy", {}).get("treatment", "unchanged"),
                       w2_delivery=w2_input[index:index + 5], export_delivery=teacher_input[index:index + 5],
                       w2_text=tok.decode([t for t, _ in w2_input[index:index + 5]]),
                       export_text=tok.decode([t for t, _ in teacher_input[index:index + 5]]))
        fields = ("kind", "tier", "case", "seed", "asr_noise", "noise_level", "noise_applied",
                  "afterthought_chars", "m_a", "filler_until_word")
        details.update({side: {k: spec.get(k) for k in fields}
                        for side, spec in (("w2", trace["spec"]), ("export", raw["spec"]))})
        return None, dict(reason=mismatch, arrival_checked=True, mismatch=details)
    if late and opening is None:
        return None, dict(reason="no_export_opening", arrival_checked=True)
    checkin = wait.get("checkin")
    if checkin is not None and checkin not in openings.values():
        raise ValueError(f"{row['id']}: missing wait export check-in opening")
    if wait and not late and checkin is not None and clock <= checkin:
        return None, dict(reason="wait_suffix_checkin", arrival_checked=True)
    if wait and not late:
        start, stop = wait["window"]
        if policy.wait_rule(raw["spec"]) != "A" or not start <= clock < stop:
            return None, dict(reason="wait_outside_explicit", arrival_checked=True)
    if not late and old is not None and old <= clock:
        return None, dict(reason="export_opened_before_cut", arrival_checked=True)
    timing = export_retime(row)
    retime = ((timing["old"], timing["opening"] - timing["old"])
              if timing.get("treatment") == "retime_later" and timing.get("timers") else None)
    teacher_prefix = opening if late and opening is not None else bisect_right([t.clock for t in teacher], clock)
    w2_offsets = opening_offsets(trace, student, student_units, cut, ids)
    if row.get("boundary_open"):
        export_offsets = opening_offsets(dict(raw, fired=row["fired"]), teacher, teacher_units, teacher_prefix, ids)
    else:
        export_offsets = opening_offsets(raw, teacher, teacher_units, teacher_prefix, ids, retime=retime)
    if w2_offsets != export_offsets:
        expected = [item[-1] for item in export_offsets]
        actual = [item[-1] for item in w2_offsets]
        reason = "arrival_mismatch_count" if len(expected) != len(actual) else (
            "arrival_mismatch_tokens" if expected != actual else "arrival_mismatch_clocks")
        return None, dict(reason=reason, arrival_checked=True,
                          mismatch=dict(opening_anchored_prefix=first_difference(export_offsets, w2_offsets)))
    if late and delta < 0 and not negative_gap_clear:
        return None, dict(reason="negative_delta", arrival_checked=True)
    if late and policy.crosses_input(fixed_teacher, old, clock):
        return None, dict(reason="arrival_in_shift", arrival_checked=True)
    if late and any(old < when <= clock for _, when in teacher_input):
        return None, dict(reason="arrival_in_shift", arrival_checked=True)

    prefix = student[:cut]
    pad, forced, pad_steps = [], 0, 0
    if late:
        boundary = opening
        suffix_start = boundary
        suffix = shift_suffix(teacher, boundary, teacher_units, raw["spec"], delta)
        if round_number == "bt" and intermediate_input(suffix, arrivals, teacher, teacher_units, boundary, ids):
            return None, dict(reason="intermediate_input", arrival_checked=True)
        suffix_inputs = []
        for a, marker, start, stop in teacher_units:
            if marker >= boundary:
                shift = delta if opening_anchored(raw["spec"], a) else 0
                suffix_inputs.extend((t.id, t.clock + shift) for t in teacher[start:stop])
        suffix_inputs.sort(key=lambda t: t[1])
    else:
        boundary = next((i for i in teacher_boundaries(teacher, row["prompt_len"], ids) if teacher[i].clock >= clock),
                        None)
        if boundary is None:
            return None, dict(reason="no_export_boundary", arrival_checked=True)
        boundary_clock = teacher[boundary].clock
        leads = [teacher[a:b] for a, b in blocks if b <= boundary and clock < teacher[a].clock <= boundary_clock]
        suffix_start = next((a for a, b in blocks if b <= boundary and clock < teacher[a].clock), boundary)
        pad, forced = masked_pad(clock, boundary_clock, leads, ids)
        pad_steps = boundary_clock - clock
        suffix = teacher[boundary:]
        suffix_inputs = heard(pad + suffix, list(arrival_blocks(pad + suffix, 0, ids)), float("inf"))
    if checkin is not None and any(step == checkin and i >= boundary for i, step in openings.items()):
        return None, dict(reason="wait_suffix_checkin", arrival_checked=True)
    output = prefix + pad + suffix
    last_input = max((b for _, b in w2_blocks if b <= cut), default=trace["prompt_len"])
    thoughts = sum(t.think for t in prefix[last_input:])
    pad_tokens = sum(t.id in ids.sleep_k.values() for t in pad)
    cut_type = violation.cut_type or ("wake" if late else "early_variants")
    provenance = dict(row["provenance"], type=violation.type, cut_type=cut_type, cut_clock=clock, cut_position=cut, delta=delta,
                      pad=dict(steps=pad_steps, sleeps=pad_tokens, forced_wakes=forced), export_row_id=row["id"],
                      export_boundary=boundary, export_opening_clock=old, source_dump=str(dump),
                      n_thinking_after_last_arrival=thoughts)
    ex = dict(id=f"{row['id']}#dagger{round_number}", task=row["task"], set=row["set"], round=row.get("round", 0),
              # Fix round : the pad's wait actions are trained, so the policy's action at the cut itself gets the
              # gradient (B24-B26 masked the pad, and early repairs trained 2-3 tokens after the wrong opening).
              input_ids=[t.id for t in output], model=[0] * len(prefix) + [t.model for t in pad] + [t.model for t in suffix],
              prompt_len=trace["prompt_len"],
              clock_at=[t.clock for t in output], provenance=provenance)
    if ex["model"].index(1) != cut if 1 in ex["model"] else True:
        return None, dict(reason="not_trained_at_cut", arrival_checked=True)
    r = mix.receipt("streaming", ex, receipt["input"], receipt["question"], receipt["source_ids"],
                    reply=[t.reply and m for t, m in zip(output, ex["model"], strict=True)])
    r.update(think=mix.compact_mask([t.think and m for t, m in zip(output, ex["model"], strict=True)]),
             source_dump=str(dump))
    prefix_inputs = heard(prefix, [(a, b) for a, b in w2_blocks if b <= cut], float("inf"))
    checks = gate_row(ex, r, prefix, output, teacher[boundary:], suffix, prefix_inputs + suffix_inputs, violation, ids,
                      fixed_teacher, old, tok, negative_gap_clear=negative_gap_clear)
    checks["fixed_input_identity"] = (
        fixed_delivery(student, student_units, trace["spec"], span, before=cut)
        + fixed_delivery(teacher, teacher_units, raw["spec"], span, after=suffix_start) == teacher_input
    )
    failures = [name for name, ok in checks.items() if not ok]
    info = dict(reason="gate_failure" if failures else "ok", arrival_checked=True,
                gate_failures=failures, checks=checks, pad=provenance["pad"], thoughts=thoughts, cut_type=cut_type)
    return (ex, r) if not failures else None, info


def unique_index(entries):
    result = {}
    for entry in entries:
        sid = entry["id"]
        if sid in result:
            raise ValueError(f"duplicate id {sid}")
        result[sid] = entry
    return result


def apportion(sizes, n, *, weights_only=False):
    total = sum(sizes.values())
    if not (n > 0 and total > 0 and (weights_only or n <= total)):
        raise ValueError(f"Cannot sample {n} rows from {total}")
    quotas = {k: n * count // total for k, count in sizes.items()}
    ranked = sorted(sizes, key=lambda k: (-(n * sizes[k] % total), k))
    for k in ranked[:n - sum(quotas.values())]:
        quotas[k] += 1
    return quotas


def pool_groups(specs, prior_ids, exported_ids):
    groups = defaultdict(list)
    for sid, spec in sorted(specs.items()):
        if sid not in prior_ids and sid in exported_ids:
            groups[family(spec)].append(spec)
    return groups


def slice2_pool(specs, round1_ids, w2_ids):
    groups = pool_groups(specs, round1_ids, w2_ids)
    rng = random.Random(1)
    selected = [spec for group, n in POOL_QUOTAS.items() for spec in rng.sample(groups[group], n)]
    return selected, dict(pool=len(specs), in_round1=len(specs.keys() & round1_ids),
                          without_w2_row=len(specs.keys() - round1_ids - w2_ids),
                          available={group: len(groups[group]) for group in POOL_QUOTAS},
                          selected=Counter(family(spec) for spec in selected),
                          selected_by_form=Counter(spec["kind"] for spec in selected))


def slice2_wait(candidates, eval_suites, aliases, whitelist, *, size=WAIT_SLICE_SIZE):
    """Apply the export's question/source/13-gram checks to both eval wait suites."""
    eval_ids = {name: specs.keys() for name, specs in eval_suites.items()}
    index = EvalIndex(((name, sid, question(spec), eval_source_ids(spec, aliases))
                       for name, specs in eval_suites.items() for sid, spec in specs.items()), whitelist)
    groups = defaultdict(list)
    criteria = ("id", "source_ids", "exact", "residual_13grams")
    exclusions = Counter(dict.fromkeys(("any", *criteria), 0))
    by_suite = {name: Counter(dict.fromkeys(("any", *criteria), 0)) for name in eval_ids}
    for sid, (spec, receipt) in sorted(candidates.items()):
        if not sid.startswith(WAIT_ID_PREFIXES) or policy.wait_rule(spec) not in {"A", "B"} or spec["kind"] not in FORMS:
            raise ValueError(f"{sid}: unexpected wait spec")
        aliases_in_receipt = set(receipt["source_ids"]) | source_ids(spec, training=True)
        texts = [question(spec), *(receipt[key] for key in ("question", "heard_question", "mixfix_question")
                                   if receipt.get(key))]
        hits = defaultdict(set)
        for name, ids in eval_ids.items():
            if sid in ids or spec["id"] in ids or receipt["provenance"]["spec_id"] in ids:
                hits[name].add("id")
        for hit in contamination_hits(index, {}, sid, "streaming", texts, aliases_in_receipt):
            hits[hit["eval_set"]].update(hit.keys() & {"source_ids", "exact", "residual_13grams"})
        if hits:
            for name, fields in hits.items():
                by_suite[name].update(fields | {"any"})
            exclusions.update(set().union(*hits.values()) | {"any"})
            continue
        groups[policy.wait_rule(spec), spec["kind"]].append(spec)

    sizes = {k: len(v) for k, v in groups.items()}
    quotas = apportion(sizes, size)
    rng = random.Random(1)
    selected = [spec for key in sorted(quotas) for spec in rng.sample(groups[key], quotas[key])]
    strata = [dict(rule=rule, kind=kind, available=sizes.get((rule, kind), 0), selected=quotas.get((rule, kind), 0))
              for rule in ("A", "B") for kind in FORMS]
    return selected, dict(candidates=len(candidates), eval_items=index.counts, excluded=exclusions,
                          excluded_by_suite=by_suite, strata=strata, selected=len(selected), selected_eval_overlap=0)


def run_slice2(pool, round1, w2, wait, eval_paths, slice_path, out, storage):
    from rtstream.stub_check import load_tokenizer

    w2_stream = w2 / "streaming.jsonl"
    wait_stream = wait / "streaming.jsonl"
    wait_receipts = wait / "selection_ids.jsonl"
    pool_specs, prior = unique_index(mix.rows(pool)), unique_index(mix.rows(round1))
    w2_ids = {row["id"] for row in mix.rows(w2_stream)}
    pool_slice, pool_report = slice2_pool(pool_specs, prior.keys(), w2_ids)
    wait_ids = {row["id"] for row in mix.rows(wait_stream) if row["provenance"]["source"] == "p3_wait"}
    receipts = unique_index(row for row in mix.rows(wait_receipts) if row["kind"] == "streaming" and row["id"] in wait_ids)
    refs, *_ = cal.episode_sources(wait_stream, only_ids=wait_ids)
    normalizer = wait_reply_normalizer(receipts, load_tokenizer(storage))
    candidates = {sid: (ep["spec"], receipts[sid]) for sid, ep, _ in
                  cal.selected_episodes(refs, normalize_reply=normalizer)}
    if candidates.keys() != wait_ids:
        raise ValueError("Missing wait export source episode")
    eval_suites = {name: unique_index(mix.rows(path)) for name, path in eval_paths.items()}
    wait_slice, wait_report = slice2_wait(candidates, eval_suites, general_source_aliases(storage),
                                          load_para_whitelist())
    # The rollout renders the source request and the wait cue. Teacher-only references
    # and the generated check-in wording are not inputs to the rollout.
    omit = {"ref_think", "ref_closed", "checkin_text", "checkin_cands"}
    selected = [*pool_slice, *({k: v for k, v in spec.items() if k not in omit} for spec in wait_slice)]
    if len(unique_index(selected).keys() & prior.keys()):
        raise ValueError("Round-2 slice includes round-1 IDs")
    slice_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=slice_path.parent) as stage:
        staged = Path(stage) / slice_path.name
        mix.write_rows(staged, selected)
        staged.replace(slice_path)
    paths = [pool, round1, w2_stream, wait_stream, wait_receipts, *eval_paths.values(), *map(Path, refs)]
    result = dict(seed=1, total=len(selected), round1_overlap=0, pool=pool_report, wait=wait_report,
                  sources={str(path): mix.sha256(path) for path in paths},
                  output={str(slice_path): mix.sha256(slice_path)})
    write_status(out / "slice_report.json", result)
    return result


def bt_slice_quotas(groups, *, redistribute=False):
    quotas = {group: dict(requested=requested, eligible=len(groups[group]), taken=min(requested, len(groups[group])))
              for group, requested in POOL_QUOTAS.items()}
    if redistribute:
        remaining = sum(q["requested"] - q["taken"] for q in quotas.values())
        while remaining:
            weights = {group: q["requested"] for group, q in quotas.items()
                       if group != "null" and q["taken"] < q["eligible"]}
            if not weights:
                break
            for group, extra in apportion(weights, remaining, weights_only=True).items():
                q = quotas[group]
                taken = min(extra, q["eligible"] - q["taken"])
                q["taken"] += taken
                remaining -= taken
    return quotas


def b34_heldout(collect, positions, positions_digest):
    report = json.loads(collect.read_text())
    if report["manifest_sha256"] != positions_digest:
        raise ValueError("B34 positions differ from the collection report")
    by_source = defaultdict(set)
    for row in cal.rows(positions):
        if row["split"] == "heldout":
            by_source[row["source"]].add(row["item"])
    declared = {source: set(items) for source, items in report["heldout_items"].items()}
    heldout = set().union(*by_source.values())
    if by_source != declared or len(heldout) != report["items_by_split"]["heldout"]:
        raise ValueError("B34 held-out membership differs between collect.json and positions.jsonl.gz")
    return heldout


def run_slice_bt(pool, round1, round2, source, slice_path, *, b31=None, b34=None, tok=None):
    """Use the BT pool sampler, with additional split and arrival gates for B35r."""
    jh = b31 is not None
    report_path = slice_path.with_name("slice_report.json")
    if jh and (slice_path.exists() or report_path.exists()):
        raise FileExistsError(f"B35r slice output already exists in {slice_path.parent}")
    stream = source / "streaming.jsonl"
    manifest = source / "manifest.json"
    paths = (pool, round1, round2, stream, manifest)
    if jh:
        collect, positions = b34 / "collect.json", b34 / "positions.jsonl.gz"
        receipts = source / "selection_ids.jsonl"
        paths += (b31, collect, positions, receipts)
    hashes = {str(path): mix.sha256(path) for path in paths}
    outputs = json.loads(manifest.read_text())["outputs"]
    if outputs[stream.name] != hashes[str(stream)]:
        raise ValueError(f"{source}: streaming file differs from its gated manifest")
    specs = unique_index(mix.rows(pool))
    first, second = (unique_index(mix.rows(path)).keys() for path in (round1, round2))
    exclusions = {"round1": first, "round2": second}
    if jh:
        if outputs[receipts.name] != hashes[str(receipts)]:
            raise ValueError(f"{source}: selection receipts differ from the gated manifest")
        exclusions["b31"] = unique_index(mix.rows(b31)).keys()
        exclusions["b34_heldout"] = b34_heldout(collect, positions, hashes[str(positions)])
    eligible = {sid: spec for sid, spec in specs.items()
                if not policy.wait_rule(spec) and not sid.startswith(WAIT_ID_PREFIXES)}
    bt_ids = {row["id"] for row in mix.rows(stream) if row["provenance"]["source"] != "p3_wait"}
    prior = set().union(*exclusions.values())
    groups = pool_groups(eligible, prior, bt_ids)
    quotas = bt_slice_quotas(groups, redistribute=jh)
    seed = 3 if jh else 2
    rng = random.Random(seed)
    selected = [spec for group, quota in quotas.items() for spec in rng.sample(groups[group], quota["taken"])]
    selected_ids = unique_index(selected).keys()
    overlaps = {f"{name}_overlap": len(selected_ids & ids) for name, ids in exclusions.items()}
    if any(overlaps.values()) or not selected_ids <= bt_ids:
        raise ValueError("BT slice membership is inconsistent")
    result = dict(status="ok", seed=seed, total=len(selected), pool=len(specs), wait_excluded=len(specs) - len(eligible),
                  in_round1=len(specs.keys() & first), in_round2=len(specs.keys() & second),
                  **overlaps,
                  without_bt_row=len(eligible.keys() - prior - bt_ids), quotas=quotas,
                  selected_by_form=Counter(spec["kind"] for spec in selected), sources=hashes)
    if jh:
        if not selected_ids:
            raise ValueError("B35r slice has no eligible specs")
        records = resolve_export_records([source], set(selected_ids), Ids.of(tok), tok=tok)
        result.update(exclusion_sizes={name: len(ids) for name, ids in exclusions.items()},
                      in_b31=len(specs.keys() & exclusions["b31"]),
                      in_b34_heldout=len(specs.keys() & exclusions["b34_heldout"]),
                      arrivals=dict(resolved=len(records), missing=len(selected_ids - records.keys())),
                      target=sum(POOL_QUOTAS.values()))
    staging_parent = slice_path.parent.parent if jh else slice_path.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=staging_parent) as stage:
        staged = Path(stage) / "slice"
        staged.mkdir()
        mix.write_rows(staged / slice_path.name, selected)
        result["output"] = {str(slice_path): mix.sha256(staged / slice_path.name)}
        mix.write_json(staged / report_path.name, result)
        if jh:
            staged.rename(slice_path.parent)
        else:
            (staged / slice_path.name).replace(slice_path)
            (staged / report_path.name).replace(report_path)
    return result


def fraction(n, total):
    return dict(count=n, total=total, share=n / total if total else None)


def write_status(path, data):
    with TemporaryDirectory(dir=path.parent) as stage:
        staged = Path(stage) / path.name
        mix.write_json(staged, data)
        staged.replace(path)


def repair_report(outcomes, *, round_number=1):
    by_kind, thought, accepted, gates = defaultdict(Counter), defaultdict(Counter), Counter(), Counter()
    families = sorted({entry["family"] for entry in outcomes})
    by_cut = {cut: dict.fromkeys(families, 0) for cut in CUT_TYPES}
    guard = defaultdict(Counter)
    pads = Counter()
    for entry in outcomes:
        reason = entry["reason"]
        if entry.get("arrival_checked"):
            for kind in ("overall", entry["kind"]):
                by_kind[kind]["total"] += 1
                by_kind[kind]["count"] += reason.startswith("arrival_mismatch_")
        for gate, ok in entry.get("checks", {}).items():
            gates[gate] += int(ok)
        if entry["type"] == "late":
            for group in ("overall", entry["family"]):
                guard[group]["total"] += 1
                guard[group]["count"] += reason == "guard_mid_thought_computation"
        if reason == "ok":
            accepted[entry["type"]] += 1
            cut = entry.get("cut_type") or ("wake" if entry["type"] == "late" else "early_variants")
            by_cut[cut][entry["family"]] += 1
            if entry["pad"]["steps"]:
                pads[entry["pad"]["steps"]] += 1
            repair_class = "a" if entry["type"] == "late" else "b"
            for group in ("overall", entry["type"], entry["family"], repair_class,
                          f"{repair_class}/{entry['family']}"):
                thought[group]["total"] += 1
                thought[group]["count"] += entry["thoughts"] >= THOUGHT_MIN
    mismatch = {k: fraction(by_kind[k]["count"], by_kind[k]["total"])
                for k in ("overall", "speech", "paste", "typing")}
    rows = accepted.total()
    reasons = Counter(dict.fromkeys(SKIP_REASONS, 0))
    if round_number == "bt":
        reasons.update(dict.fromkeys(BT_SKIP_REASONS, 0))
    reasons.update(x["reason"] for x in outcomes)
    failures = Counter(gate for entry in outcomes for gate in entry.get("gate_failures", ()))
    return dict(accepted=rows, accepted_by_type=accepted, accepted_by_cut_and_family=by_cut,
                wait_by_type={t: Counter(x["reason"] for x in outcomes if x["type"] == t and x["family"] == "wait")
                              for t in TYPES},
                guard_skipped={k: fraction(guard[k]["count"], guard[k]["total"]) for k in ("overall", *families)},
                reasons=reasons,
                skips_by_type={t: Counter(x["reason"] for x in outcomes if x["type"] == t and x["reason"] != "ok")
                               for t in TYPES}, arrival_mismatch=mismatch,
                mismatch_limit=MISMATCH_LIMIT, mismatch_stop=(mismatch["overall"]["share"] or 0) > MISMATCH_LIMIT,
                thought_discontinuity={k: fraction(v["count"], v["total"]) for k, v in thought.items()},
                padded_rows=pads.total(), pad_steps=pads,
                forced_pad_wakes=sum(x["pad"]["forced_wakes"] for x in outcomes if x["reason"] == "ok"),
                gates=dict(ok=False, passed=gates, failures=failures), outcomes=outcomes)


def run_repair(paths, expected, profile_data, source, out, storage, tok, sources, *, round_number=1):
    profiled = profile_data["episodes"]
    wanted = {sid for sid, v in profiled.items() if v["first"] is not None}
    assignments = source if isinstance(source, dict) else {source: wanted}
    teachers, receipts, raw, source_hashes = {}, {}, {}, {}
    refs_used = set()
    for export_source, selected in assignments.items():
        selected = selected & wanted
        if not selected:
            continue
        stream, receipt_file, manifest = (export_source / name for name in
                                          ("streaming.jsonl", "selection_ids.jsonl", "manifest.json"))
        hashes = {str(path): mix.sha256(path) for path in (stream, receipt_file, manifest)}
        outputs = json.loads(manifest.read_text())["outputs"]
        if any(outputs[p.name] != hashes[str(p)] for p in (stream, receipt_file)):
            raise ValueError(f"{export_source}: streaming files differ from their gated manifest")
        source_hashes.update(hashes)
        teachers.update(unique_index(row for row in mix.rows(stream) if row["id"] in selected))
        receipts.update(unique_index(row for row in mix.rows(receipt_file)
                                     if row["kind"] == "streaming" and row["id"] in selected))
        refs, *_ = cal.episode_sources(stream, only_ids=selected)
        refs_used.update(refs)
        normalizer = wait_reply_normalizer(receipts, tok)
        raw.update((sid, ep) for sid, ep, _ in cal.selected_episodes(refs, normalize_reply=normalizer))
    if any(index.keys() != wanted for index in (teachers, receipts, raw)):
        raise ValueError("Missing export streaming row, receipt or source episode")
    ids = Ids.of(tok)
    accepted, outcomes = [], []
    for path, trace in trace_rows(paths, expected, tok):
        sid = trace["spec"]["id"]
        if sid in wanted:
            p = profiled[sid]
            violation = Violation(**p["first"])
            try:
                pair, info = repair_episode(trace, teachers[sid], receipts[sid], raw[sid], violation, path, tok, ids,
                                            round_number=round_number)
            except ValueError as error:
                pair = None
                info = dict(reason="gate_failure", gate_failures=["invalid_splice"], error=str(error))
            outcomes.append(dict({"cut_type": violation.cut_type}, id=sid, family=p["family"],
                                 kind=p["kind"], type=violation.type, **info))
            if pair:
                accepted.append(pair)
    report = dict(repair_report(outcomes, round_number=round_number), sources=dict(sources, **source_hashes))
    report_path = out / "repair_report.json"
    write_status(report_path, report)
    if report["mismatch_stop"]:
        return report
    if report["gates"]["failures"]:
        raise ValueError(f"Repair gate failures in {report_path}")
    if not accepted:
        raise ValueError(f"No repairs accepted. See {report_path}")
    export = out / (BT_EXPORT if round_number == "bt" else f"export_dagger{round_number}")
    with TemporaryDirectory(dir=out / "scratch") as stage:
        staged = Path(stage) / "repairs.jsonl"
        mix.write_rows(staged, (ex for ex, _ in accepted))
        report["loader"] = verify_sft_loader(storage, staged, len(accepted))
        receipts_path = Path(stage) / "selection_ids.jsonl"
        mix.write_rows(receipts_path, (r for _, r in accepted))
        export.mkdir(exist_ok=True)
        staged.replace(export / staged.name)
        receipts_path.replace(export / receipts_path.name)
    report["outputs"] = {name: mix.sha256(export / name) for name in ("repairs.jsonl", "selection_ids.jsonl")}
    report["sources"].update({path: mix.sha256(path) for path in sorted(refs_used)})
    report["gates"]["ok"] = True
    write_status(report_path, report)
    return report


def stratum(row, dolly_families):
    if row["provenance"]["source"] == "chat":
        return "chat", row["task"]
    parent = row["provenance"]["spec_id"]
    return ("branches" if "branch" in row else "streaming",
            # 389 W2 Dolly branch rows have a branch-only parent (no streaming row to resolve k0 / k1+ from).
            dolly_families.get(parent, "dolly_unresolved") if row["task"] == "dolly" else row["task"])


def stratified_sample(entries, dolly_families, n, seed=0):
    """Apportion the sample by largest remainder over the joint W2 strata."""
    groups = defaultdict(list)
    for row in entries:
        groups[stratum(row, dolly_families)].append(row)
    sizes = {k: len(v) for k, v in groups.items()}
    quotas = apportion(sizes, n)
    rng = random.Random(seed)
    selected = [row for k in sorted(groups) for row in rng.sample(groups[k], quotas[k])]
    return selected, [dict(type=k[0], family=k[1], available=sizes[k], sampled=quotas[k]) for k in sorted(groups)]


def btw_positions(row, trace, labels, ids):
    """Find masked BT control actions immediately following a wake or now marker."""
    from analysis.exp02.timing_rn_audit import policy_kind

    p = row["provenance"]
    cut, start = p["cut_position"], row["prompt_len"]
    tokens, clocks, mask = row["input_ids"], row["clock_at"], row["model"]
    if not (p["type"] == "late" and start <= cut < len(trace["ids"]) and cut < len(tokens)
            and len(tokens) == len(clocks) == len(mask) and start == trace["prompt_len"]
            and tokens[:cut] == trace["ids"][:cut] and clocks[:cut + 1] == trace["clock_at"][:cut + 1]
            and clocks[cut] == p["cut_clock"] and trace["roles"][cut] == "model"
            and not any(mask[:cut]) and mask[cut] == 1 and tokens[cut] == ids.r):
        raise ValueError(f"{row['id']}: B31 late cut or BT prefix differs from the trace")
    wakes = {*ids.wake_k.values(), *ids.now_s.values()}
    controls = {*ids.modes, ids.end, *ids.judgements}
    states = list(policy.states(trace["spec"], trace["arrivals"], labels, end=trace["clock"], threshold=.5))
    available, masked_text = [], 0
    for i in range(start, cut):
        if (trace["roles"][i] != "model" or tokens[i - 1] not in wakes
                or policy_kind(states, clocks[i]) not in {"N", "explicit"}):
            continue
        if tokens[i] == ids.r:
            raise ValueError(f"{row['id']}: unexpected [r] at a BT N wake (position {i})")
        if tokens[i] in controls:
            available.append(i)
        else:
            masked_text += 1
    r_targets = [i for i in range(cut, len(tokens)) if mask[i] and tokens[i] == ids.r and tokens[i - 1] in wakes]
    return available, r_targets, masked_text


def select_btw_positions(available, families, total):
    """Stratify random position priorities by family and enforce the smallest feasible row cap."""
    dense = sum(map(len, available.values()))
    if not 0 < total <= dense:
        raise ValueError(f"Cannot sample {total} BTW positions from {dense}")
    cap = next(m for m in range(1, max(map(len, available.values())) + 1)
               if sum(min(m, len(positions)) for positions in available.values()) >= total)
    groups, capacity = defaultdict(list), Counter()
    for sid, positions in available.items():
        if positions:
            group = families[sid]
            groups[group].extend((sid, i) for i in positions)
            capacity[group] += min(cap, len(positions))
    quotas = apportion({group: len(positions) for group, positions in groups.items()}, total)
    quotas = {group: min(quota, capacity[group]) for group, quota in quotas.items()}
    remainder = total - sum(quotas.values())
    if remainder:
        extra = apportion({group: capacity[group] - quota for group, quota in quotas.items()}, remainder)
        quotas = {group: quota + extra[group] for group, quota in quotas.items()}
    selected = {sid: [] for sid in available}
    rng = random.Random(0)
    for group, positions in sorted(groups.items()):
        rng.shuffle(positions)
        remaining = quotas[group]
        for sid, i in positions:
            if not remaining:
                break
            if len(selected[sid]) < cap:
                selected[sid].append(i)
                remaining -= 1
    return {sid: sorted(positions) for sid, positions in selected.items()}, cap


def gate_btw_row(row, receipt, selected, available, original, tok, ids):
    from analysis.exp02.p3v3_mix_gate import box_gate
    from rtstream import p2_filter

    original_mask = row["model"]
    mask = original_mask.copy()
    for i in selected:
        mask[i] = 1
    repaired = dict(row, model=mask)
    restored = dict(repaired, model=original_mask)
    if (json.dumps(restored, separators=(",", ":")).encode() + b"\n" != original
            or [i for i, (a, b) in enumerate(zip(original_mask, mask, strict=True)) if a != b] != selected
            or not set(selected) <= set(available)):
        raise ValueError(f"{row['id']}: BTW changed data outside the selected N wakes")
    updated = dict(receipt, model=mix.compact_mask(mask))
    sleeps = {ids.sleep, *ids.sleep_k.values()}
    env = {*ids.in_d.values(), *ids.wake_k.values(), *ids.now_s.values()}
    control = env | sleeps | {ids.r, ids.t, ids.end, *TS_IDS}
    _, errors = mix.check_mask("streaming", repaired, updated, (env, sleeps, control))
    tokens = row["input_ids"]
    reply = mix.expand_mask(receipt["reply"], len(tokens))
    think = mix.expand_mask(receipt["think"], len(tokens))
    if errors or any(tokens[i] == ids.r or reply[i] or think[i] for i in selected):
        raise ValueError(f"{row['id']}: BTW failed the p3v3 target mask gate: {errors}")
    if selected:
        reply_text = tok.decode([t for t, take in zip(tokens, reply, strict=True) if take])
        if box_gate(tokens, updated, len(tokens), tok, control) or r"\boxed" in reply_text or p2_filter.cue_leak(reply_text):
            raise ValueError(f"{row['id']}: BTW failed the p3v3 box or reply cue gate")
    return repaired, updated


def run_btw(source, frozen_export, label_path, out, storage, tok):
    manifest_path = frozen_export / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    source_files = {}
    for path in (frozen_export / "repairs.jsonl", frozen_export / "selection_ids.jsonl", label_path,
                 source / "manifest.json"):
        expected = manifest["outputs"].get(path.name) if path.parent == frozen_export else manifest["sources"].get(str(path))
        source_files[str(path)] = mix.sha256(path)
        if source_files[str(path)] != expected:
            raise ValueError(f"{path}: differs from the B31 manifest")
    if not manifest["gates"]["ok"]:
        raise ValueError("B31 mix gates must pass before BTW")
    source_files[str(manifest_path)] = mix.sha256(manifest_path)
    with (frozen_export / "repairs.jsonl").open("rb") as stream:
        originals = list(stream)
    repairs = unique_index(map(json.loads, originals))
    receipts = unique_index(mix.rows(frozen_export / "selection_ids.jsonl"))
    if len(repairs) != manifest["counts"]["dagger"] or repairs.keys() != receipts.keys():
        raise ValueError("B31 repair membership is inconsistent")
    labels, _ = label_cache(storage, [label_path], threshold=.5)
    ids = Ids.of(tok)
    by_dump = defaultdict(list)
    for row in repairs.values():
        by_dump[row["provenance"]["source_dump"]].append(row)
    available, families, openings, text_counts = {}, {}, {}, {}
    for dump, rows in sorted(by_dump.items()):
        source_files[dump] = mix.sha256(dump)
        if source_files[dump] != manifest["sources"].get(dump):
            raise ValueError(f"{dump}: differs from the B31 manifest")
        by_spec = {row["provenance"]["spec_id"]: row for row in rows}
        for trace in cal.rows(dump):
            spec = trace["spec"]
            if spec["id"] in by_spec:
                row = by_spec.pop(spec["id"])
                sid = row["id"]
                available[sid], openings[sid], text_counts[sid] = btw_positions(row, trace, labels, ids)
                families[sid] = "wait" if policy.wait_rule(spec) else family(spec)
        if by_spec:
            raise ValueError(f"{dump}: missing {len(by_spec)} BTW source traces")
    if available.keys() != repairs.keys():
        raise ValueError("BTW source trace membership is inconsistent")
    total = sum(map(len, openings.values()))
    selected, cap = select_btw_positions(available, families, total)
    if sum(map(len, selected.values())) != total or max(map(len, selected.values())) > cap:
        raise ValueError("BTW N/R wake balance failed")

    def counts(members):
        dense = [len(available[sid]) for sid in members]
        sampled = [len(selected[sid]) for sid in members]
        return dict(rows=len(members), available=sum(dense), available_per_row=mix.distribution(dense),
                    selected=sum(sampled), selected_per_row=mix.distribution(sampled),
                    selected_per_row_histogram=Counter(sampled), masked_text=sum(text_counts[sid] for sid in members),
                    r_wake=sum(len(openings[sid]) for sid in members),
                    r_wake_at_cut=sum(repairs[sid]["provenance"]["cut_position"] in openings[sid] for sid in members))

    groups = defaultdict(list)
    for sid, group in families.items():
        groups[group].append(sid)
    summary = dict(cap=cap, seed=0, label_threshold=.5, overall=counts(list(repairs)),
                   by_family={group: counts(members) for group, members in groups.items()})
    export = out / BTW_EXPORT
    with TemporaryDirectory(dir=out / "scratch") as stage:
        stage = Path(stage)
        pairs = [gate_btw_row(row, receipts[sid], selected[sid], available[sid], original, tok, ids)
                 for (sid, row), original in zip(repairs.items(), originals, strict=True)]
        staged = stage / "repairs.jsonl"
        mix.write_rows(staged, (row for row, _ in pairs))
        loader = verify_sft_loader(storage, staged, len(repairs))
        mix.write_rows(stage / "selection_ids.jsonl", (receipt for _, receipt in pairs))
        mix.write_rows(stage / "wake_positions.jsonl",
                       (dict(id=sid, family=families[sid], available=len(available[sid]),
                             selected=selected[sid], r_wake=openings[sid]) for sid in repairs))
        export.mkdir(exist_ok=True)
        outputs = {path.name: mix.sha256(path) for path in stage.iterdir()}
        for name in outputs:
            (stage / name).replace(export / name)
    write_status(out / "repair_report.json", dict(gates=dict(ok=True), accepted=len(repairs),
                 accepted_by_type={"late": len(repairs)}, wake_balance=summary, sources=source_files,
                 outputs=outputs, loader=loader))
    return run_mix(source, out, storage, bt=True, btw=True)


def run_mix(source, out, storage, *, round1_repairs=None, exclude_wait=False, bt=False, btw=False):
    report_path = out / "repair_report.json"
    report = json.loads(report_path.read_text())
    if not report["gates"]["ok"]:
        raise ValueError(f"Repair gates must pass before mix. See {report_path}")
    export = out / (BTW_EXPORT if btw else BT_EXPORT if bt else "export_dagger2" if round1_repairs else "export_dagger1")
    if any(mix.sha256(export / path) != digest for path, digest in report["outputs"].items()):
        raise ValueError("Repair files changed since the gate report")
    repairs = unique_index(mix.rows(export / "repairs.jsonl"))
    if len(repairs) != report["accepted"]:
        raise ValueError("DAgger repair membership is inconsistent")
    round_counts, prior_hashes = {}, {}
    if round1_repairs:
        prior_manifest = round1_repairs.with_name("manifest.json")
        frozen = json.loads(prior_manifest.read_text())
        digest = mix.sha256(round1_repairs)
        if not frozen["gates"]["ok"] or frozen["outputs"][round1_repairs.name] != digest:
            raise ValueError("Round-1 repairs differ from their gated manifest")
        prior = unique_index(mix.rows(round1_repairs))
        if len(prior) != frozen["counts"]["dagger"] or repairs.keys() & prior.keys():
            raise ValueError("Round-1 and round-2 repair membership is inconsistent")
        round_counts = dict(dagger_round1=len(prior), dagger_round2=len(repairs))
        prior_hashes = {str(round1_repairs): digest, str(prior_manifest): mix.sha256(prior_manifest)}
        repairs = prior | repairs
    excluded_wait = 0
    if exclude_wait:
        kept = {k: v for k, v in repairs.items() if not v["provenance"]["spec_id"].startswith(WAIT_ID_PREFIXES)}
        excluded_wait, repairs = len(repairs) - len(kept), kept
        round_counts["excluded_wait"] = excluded_wait
    train = source / "train.jsonl"
    source_paths = [source / filename for filename in (*mix.KINDS.values(), "train.jsonl", "manifest.json",
                                                      "selection_ids.jsonl")]
    frozen_manifest = json.loads((source / "manifest.json").read_text())
    hashes = {str(path): mix.sha256(path) for path in source_paths}
    if any(frozen_manifest["outputs"][path.name] != hashes[str(path)] for path in source_paths
           if path.name != "manifest.json"):
        raise ValueError(f"{'BT' if bt else 'W2'} source files differ from their gated manifest")
    refs, *_ = cal.episode_sources(source / "streaming.jsonl", only_tasks={"dolly"})
    dolly = {sid: family(ep["spec"]) for sid, ep, _ in cal.selected_episodes(refs)}
    replay = unique_index(mix.rows(train))
    teacher = "bt" if bt else "w2"
    if repairs.keys() & replay.keys():
        raise ValueError(f"DAgger and {teacher.upper()} membership is inconsistent")
    if (bt or round1_repairs) and any(row["provenance"]["source"] == "p3_wait" for row in replay.values()):
        raise ValueError(f"{teacher.upper()} replay must exclude wait export rows")
    picked, counts = stratified_sample(replay.values(), dolly, 3 * len(repairs))
    rows = list(chain(repairs.values(), picked))
    random.Random(0).shuffle(rows)
    with TemporaryDirectory(dir=out / "scratch") as stage:
        staged = Path(stage) / "train.jsonl"
        mix.write_rows(staged, rows)
        loader = verify_sft_loader(storage, staged, len(rows))
        staged.replace(export / "train.jsonl")
    manifest = dict(gates=dict(ok=True), seed=0,
                    counts=dict(dagger=len(repairs), **{teacher: len(picked)}, total=len(rows), **round_counts),
                    **{f"{teacher}_strata": counts}, loader=loader,
                    sources=dict(report["sources"], **hashes, **prior_hashes, **{str(report_path): mix.sha256(report_path)},
                                 **{path: mix.sha256(path) for path in sorted(refs) if path not in report["sources"]}),
                    outputs=dict(report["outputs"], **{"train.jsonl": mix.sha256(export / "train.jsonl")}))
    if btw:
        manifest["wake_balance"] = report["wake_balance"]
    write_status(export / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("slice", "slice2", "preflight", "verify", "profile", "repair", "mix", "mix2"))
    parser.add_argument("--round", type=lambda value: value if value in {"bt", "btw", "jh"} else int(value),
                        choices=(1, 2, "bt", "btw", "jh"), default=1, dest="round_number")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--wait-source", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--out", type=Path, help="output directory (defaults to the run’s repair directory, or the run itself for BT and JH)")
    parser.add_argument("--round1-repairs", type=Path, help="mix2: round-1 repairs (default b25 export_dagger1)")
    parser.add_argument("--exclude-wait", action="store_true", help="mix2: drop repairs of wait specs (fix round)")
    args = parser.parse_args()
    storage = Path(rtpaths.root())
    timing = storage / "runs/timing"
    if args.round_number == "btw":
        if args.phase != "mix":
            parser.error("BTW uses the frozen B31 repairs and supports the mix phase")
        from rtstream.stub_check import load_tokenizer

        out = args.out or args.run or timing / "b32"
        (out / "scratch").mkdir(parents=True, exist_ok=True)
        result = run_btw(args.source or timing / "b30/export_bt4/arm_S", timing / "b31" / BT_EXPORT,
                         args.labels or timing / "b18/strict.json", out, storage, load_tokenizer(storage))
        print(json.dumps({key: result[key] for key in ("counts", "wake_balance")}), flush=True)
        return
    bt = args.round_number == "bt"
    jh = args.round_number == "jh"
    if jh and args.phase not in {"slice", "preflight", "verify", "profile"}:
        parser.error(f"Phase {args.phase} is disabled for ROUND=jh. Supported: slice, preflight, verify, profile.")
    if (args.phase == "slice" and not (bt or jh)) or (bt and args.phase in {"slice2", "mix2"}):
        parser.error("BT uses slice and mix. Rounds 1 and 2 use their existing phases.")
    round_number = 2 if args.phase in {"slice2", "mix2"} else args.round_number
    run = args.run or timing / {1: "b25", 2: "b26", "bt": "b31", "jh": "b35/roll"}[round_number]
    repair_dir = "dagger_repairs"
    default_out = run if bt or jh else run / repair_dir
    out = args.out or default_out
    source = args.source or timing / ("b30/export_bt4/arm_S" if bt or jh else "b21/export_w2/arm_S")
    wait = args.wait_source or timing / "b19/export/arm_S"
    round1_specs = timing / "b24/slice/specs_dagger_slice.jsonl"
    round2_specs = "slice/specs_round2.jsonl"
    specs_path = {1: round1_specs, 2: run / round2_specs,
                  "bt": run / "slice/specs_bt.jsonl", "jh": run / "slice/specs_jh.jsonl"}[round_number]
    out.mkdir(parents=True, exist_ok=True)
    (out / "scratch").mkdir(exist_ok=True)
    if args.phase == "slice":
        options = {}
        if jh:
            from rtstream.stub_check import load_tokenizer

            options = dict(b31=timing / "b31/slice/specs_bt.jsonl", b34=timing / "b34", tok=load_tokenizer(storage))
        result = run_slice_bt(timing / "b22/pool/pool.jsonl", round1_specs, timing / "b26" / round2_specs,
                              source, specs_path, **options)
        print(json.dumps({key: value for key, value in result.items() if key != "sources"}), flush=True)
        return
    if args.phase == "slice2":
        from analysis.exp02.timing_prepare import eval_paths

        evals = eval_paths(storage)
        result = run_slice2(timing / "b22/pool/pool.jsonl", round1_specs, source, wait,
                            {name: evals[name] for name in ("wait_a", "wait_b")}, specs_path, out, storage)
        print(json.dumps({key: result[key] for key in ("seed", "total", "round1_overlap", "pool", "wait")}), flush=True)
        return
    if args.phase in {"mix", "mix2"}:
        round1_repairs = (args.round1_repairs or timing / "b25" / repair_dir / "export_dagger1/repairs.jsonl"
                          if round_number == 2 else None)
        print(json.dumps(run_mix(source, out, storage, round1_repairs=round1_repairs,
                                 exclude_wait=args.exclude_wait, bt=bt)["counts"]), flush=True)
        return
    specs = unique_index(mix.rows(specs_path))
    from rtstream.stub_check import load_tokenizer

    tok = load_tokenizer(storage)
    rollout, seed = {1: ("roll_w2x", 0), 2: ("roll_d1", 1), "bt": ("roll_bt", 2), "jh": ("roll_bt", 3)}[round_number]
    paths = rollout_paths(run / rollout, seed=seed) if args.phase != "preflight" else []
    exports = (source, wait) if round_number == 2 else (source,)
    records, skipped = resolve_export_records(exports, set(specs), Ids.of(tok), tok=tok), {}
    if args.phase == "preflight":
        result = preflight(specs, records, skipped, tok)
        write_status(out / "arrival_preflight.json", result)
        print(json.dumps(result), flush=True)
        if result["differences"] or result["plans_built"] != len(specs) or not specs:
            raise SystemExit(2)
        return
    verification = verify_main_dumps(paths, records, skipped, tok)
    write_status(out / "arrival_verification.json", verification)
    if args.phase == "verify" or verification["differences"]:
        print(json.dumps({k: v if not isinstance(v, dict) else len(v) for k, v in verification.items()}), flush=True)
        if verification["differences"]:
            raise SystemExit(2)
        return
    label_path = args.labels or timing / "b18/strict.json"
    labels, _ = label_cache(storage, [label_path], threshold=.5)
    inputs = {str(p): mix.sha256(p) for p in (specs_path, label_path, *(d / "manifest.json" for d in exports))}
    expected = records.keys()
    if args.phase == "profile":
        result = profile(paths, expected, labels, tok, out, inputs=inputs)
        print(json.dumps(result["counts"]), flush=True)
        return
    profile_path = default_out / "profile.json"
    result = json.loads(profile_path.read_text())
    if result["disagreements"] or result["episodes"].keys() != expected:
        raise ValueError("Profile membership or timing_eval agreement failed")
    if result["inputs"] != inputs or result["dumps"] != {str(p): mix.sha256(p) for p in paths}:
        raise ValueError("Slice, labels or rollout dumps changed since profile")
    sources = dict(result["dumps"], **inputs, **{str(profile_path): mix.sha256(profile_path)})
    assignments = defaultdict(set)
    for sid, record in records.items():
        assignments[record["export"]].add(sid)
    report = run_repair(paths, expected, result, assignments, out, storage, tok, sources, round_number=round_number)
    keys = ("accepted", "accepted_by_cut_and_family", "guard_skipped", "reasons", "wait_by_type",
            "arrival_mismatch", "mismatch_stop", "padded_rows", "gates")
    if bt:
        keys += ("skips_by_type", "thought_discontinuity")
    print(json.dumps({key: report[key] for key in keys}), flush=True)
    if report["mismatch_stop"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
