"""Read-only replay of teacher CE vs native survival conflicts in the B38 epochs."""
from rtstream import paths as rtpaths

from collections import Counter, defaultdict
from itertools import groupby
import os
from pathlib import Path

import numpy as np

from analysis.exp02 import decision_head as h0, decision_head_h1 as h1, timing_policy as policy
from analysis.exp02.timing_b38_labels import AFTER, BEFORE, conflicts
from analysis.exp02.rl_eot_calibration import rows
from rtstream.format import BASE_VOCAB
from smodel import joint_head_data as data, joint_head_native as native, joint_head_restricted as rq

RATE = policy.RATE
CAUSES = {
    "mid-sentence": "An R timer exists, but the main input prefix is mid-sentence.",
    "short silence": "The prefix passes the mid-sentence check, but the R timer has run for less than 0.50 s.",
    "correction not final": "The latest response unit is not the final delivered unit. This clears the R timer.",
    "wait window": "A wait suppresses R and no check-in fires.",
    "remark / null context": "A null remark has no effective R timer and no check-in fires.",
    "no active R state": "No active R remains and no response or remark rule applies.",
    "native mid-thought": "H1 assigned WINDOW or OVERDUE. Native conversion sets SURVIVE because "
                           "the preceding thought token is not a boundary.",
    "within-turn": "No arrival follows the previous opening. H1 skips the new-input block.",
}


def explain(trace, p, markers, labels, context):
    """Recover H1's local timer. The stored p['r_start'] refers to the final main R."""
    spec, clock, end = trace["spec"], p["clock"], trace["clock"]
    arrivals = trace["arrivals"]
    delivered = sorted((a[0], a[1], a[2]) for a in arrivals if a[0] <= end)
    step, event, unit = max((a for a in delivered if a[0] <= clock), default=(-1, -1, -1))
    last_open = next((trace["clock_at"][i] for i in range(p["index"] - 1, trace["prompt_len"] - 1, -1)
                      if trace["roles"][i] == "model" and trace["ids"][i] == markers.r), None)
    states = list(policy.states(spec, arrivals, labels, end=end, threshold=.5))
    active = next((s for s in reversed(states) if s.start <= clock
                   and (last_open is None or s.start > last_open)), None)
    wait = policy.wait_window(spec)
    in_wait = bool(wait and wait[0] <= clock < wait[1])
    remark = any(start <= clock < stop for _, start, stop in
                 policy.null_windows(spec, arrivals, end, post_reply_only=False))
    r_start = (active.start if active and active.kind == "R" and not in_wait
               and (not remark or last_open is None) else -1)
    raw = spec["events"][event - 1] if event > 0 else {}
    response = raw.get("response_needed") or raw.get("label") == "correction"
    pending = False
    if response and not in_wait and (last_open is None or step > last_open):
        pending = unit != max(u for _, e, u in delivered if event == e)
        r_start = -1 if pending else step
    elapsed = clock - r_start if r_start >= 0 else -1
    silence = clock - step if step >= 0 else -1
    new_input = last_open is None or step > last_open
    if (elapsed != p["r_elapsed"] or silence != p["silence"] or new_input != (context != "within")
            or not p["is_opening"]):
        raise ValueError(f"Timer or opening mismatch at {spec['id']}@{p['index']}")

    # Give the H1 branch priority when conversion leaves an existing SURVIVE unchanged.
    causal = h1.POSITION_TYPES[p["position_type"]]
    if p["target"] in (h1.WINDOW, h1.OVERDUE) and causal == "mid_thought":
        cause = "native mid-thought"
    elif p["target"] != h1.SURVIVE:
        raise ValueError("Expected a native conflict")
    elif not new_input:
        cause = "within-turn"
    elif in_wait:
        cause = "wait window"
    elif pending:
        cause = "correction not final"
    elif elapsed < 0:
        cause = "remark / null context" if remark or spec.get("null_remark") else "no active R state"
    elif p["mid_sentence"]:
        cause = "mid-sentence"
    elif elapsed < RATE // 2:
        cause = "short silence"
    else:
        raise ValueError(f"Unexplained H1 SURVIVE at {spec['id']}@{p['index']}")

    return dict(cause=cause, clock=clock, silence_s=silence / RATE if silence >= 0 else None,
                h1_target=h1.TARGETS[p["target"]].upper(), position_type=causal, r_start=r_start,
                mid_sentence=p["mid_sentence"], active_state=active.kind if active else None,
                in_wait=in_wait, remark=remark, event=event, unit=unit, event_label=raw.get("label"))


def later_window(points, opening):
    """Strictly later WINDOW in this recorded listening episode only."""
    clock = opening["clock"]
    return next(((p["clock"] - clock) / RATE for p in points
                 if p["episode"] == opening["episode"] and p["clock"] > clock and p["target"] == h1.WINDOW), None)


def if_listening(trace, opening, event, markers, positions_for):
    """Sensitivity check only. Keep the episode open for the rest of the same input."""
    i, clock = opening["index"], opening["clock"]
    # A new event could be anchored to the reply we are withholding. Never borrow its window.
    stop = min((a[0] for a in trace["arrivals"] if a[0] > clock and a[1] != event),
               default=trace["clock"] + 1)
    # H1 can enter WINDOW on an arrival, an R/check-in deadline or a wait transition.
    candidates = set()
    for a in trace["arrivals"]:
        candidates.update((a[0], a[0] + RATE // 2, a[0] + 8 * RATE))
    wait = policy.wait_window(trace["spec"])
    if wait:
        candidates.update((*wait, wait[0] + 8 * RATE))
    clocks = [clock] + sorted(c for c in candidates if clock < c < stop and c <= trace["clock"])
    if len(clocks) == 1:
        return None
    # Probe the policy at possible starts, keeping the real prefix and arrival schedule.
    # [t] never opens a reply. This deliberately does not predict future thought boundaries.
    probe = dict(trace, ids=trace["ids"][:i] + [markers.t] * len(clocks),
                 roles=trace["roles"][:i] + ["model"] * len(clocks),
                 clock_at=trace["clock_at"][:i] + clocks)
    for p in positions_for(probe):
        if p["index"] > i and p["target"] == h1.WINDOW and p["window"] != opening["window"]:
            return (p["clock"] - clock) / RATE
    return None


def excerpts(trace, index, tok):
    # Exclude prompt, thought and timing markers. Stop the teacher text at the next model marker.
    ids, roles = trace["ids"], trace["roles"]
    inputs = [ids[i] for i in range(trace["prompt_len"], index) if roles[i] == "env" and ids[i] < BASE_VOCAB]
    events = [a[1] for a in trace["arrivals"] for _ in range(a[3])]
    chunks = groupby(zip(events[:len(inputs)][-30:], inputs[-30:], strict=True), key=lambda pair: pair[0])
    text = " / ".join(tok.decode([tid for _, tid in group]).lstrip("�").strip() for _, group in chunks)
    reply = []
    for i in range(index + 1, len(ids)):
        if roles[i] == "model":
            if ids[i] >= BASE_VOCAB or len(reply) == 16:
                break
            reply.append(ids[i])
    return dict(input_text=text, teacher_opening="[r] " + tok.decode(reply).rstrip("�").strip())


def replay(timing, report):
    # B35 supplies the teachers once each in both parent arms. Rollouts have no CE, chat has no H1.
    source = timing / "b30/export_bt4/arm_S"
    for arm in ("N1", "N1c"):
        info = h0.read_json(timing / f"b38/{arm}/run_info.json")
        if any(info[k] != v for k, v in report["training"]["parent"].items()):
            raise ValueError(f"{arm} differs from the verified parent epoch")
    tok, markers, labels, positions_for, _ = rq.position_inputs(timing)
    data.verify_mix(timing / "b35")
    teachers = {r["id"]: r for r in rows(timing / "b35/mix.jsonl.gz")
                if r["kind"] in ("streaming", "branch") and r["positions"]}
    examples = [ex for ex in rows(source / "train.jsonl") if ex["id"] in teachers]
    tasks = {ex["id"]: ex["task"] for ex in examples}
    cases = {AFTER: [], BEFORE: []}
    held = report["heldout"]["rows"]
    for sid, trace in data.teacher_positions(source, examples, tok, markers, lambda t: t):
        row = teachers.pop(sid)
        kind, task = row["kind"], tasks[sid]
        points = positions_for(trace)
        if (row["input_ids"] != trace["ids"] or row["positions"] !=
                [[p[k] for k in data.POSITION_FIELDS] for p in points]):
            raise ValueError(f"Replayed decisions differ from B35 for {sid}")
        lookup = h1.contexts(trace, markers, points)
        parent, _, _ = native.native_targets(points)
        by_index = {p["index"]: p for p in points if p["is_opening"]}
        found = {}
        for ctx, episode, i in conflicts(parent, lookup, row["labels"], markers.r):
            p = by_index[i]
            group = task if task in ("lmath", "gsm8k") else "other"
            case = dict(row=sid, index=i, episode=episode, draws=1, context=ctx, group=f"{kind}/{group}",
                        family=kind, task=group, export_task=task, source=sid.split("/")[0], heldout=sid in held,
                        time_to_window_s=later_window(points, p), **explain(trace, p, markers, labels, ctx),
                        **excerpts(trace, i, tok))
            case["if_listening_s"] = if_listening(trace, p, case["event"], markers, positions_for)
            found[ctx, episode, i] = case
            cases[BEFORE].append(case)
        if sid not in held:
            # This call edits only the transient points, after recording the raw H1 branch above.
            current, _, _ = native.native_targets(points, within_turn="teacher_event", lookup=lookup,
                                                   kind=kind, truncated=trace.get("truncated", False))
            for key in conflicts(current, lookup, row["labels"], markers.r):
                cases[AFTER].append(found[key])
        if len(teachers) % 1000 == 0:
            print("Remaining teachers", len(teachers), flush=True)
    if teachers:
        raise ValueError(f"Missing {len(teachers)} teacher traces")
    return cases


def verify(cases, report):
    def identities(items):
        return Counter((c["row"], c["index"], c["episode"], c["group"], c["context"], c["draws"])
                       for c in items)

    current, parent = identities(cases[AFTER]), identities(cases[BEFORE])
    if len(current) != 644 or current.total() != 644 or current != identities(report["n1d_conflicts"]):
        raise ValueError("N1d identities differ from the 644 n1d_conflicts")
    if len(parent) != 1067 or parent.total() != 1067 or current - parent:
        raise ValueError("Expected 1,067 distinct parent conflicts including all N1d identities")
    for name, items in cases.items():
        counts = Counter((c["group"], c["context"]) for c in items)
        expected = Counter({(group, ctx): record[ctx]["ce_survive"]
                            for group, record in report["counts"][name].items()
                            for ctx in ("initial", "new_input", "within")})
        if counts != expected or any(c["cause"] not in CAUSES or c["draws"] != 1 for c in items):
            raise ValueError(f"{name} group counts, cause or draw mismatch")
    extra = parent - current
    initial = [key for key in extra if key[4] != "within"]
    if (len(initial) != 1 or initial[0][3:5] != ("streaming/lmath", "initial")
            or initial[0][0] not in report["heldout"]["rows"]):
        raise ValueError("Expected 422 within-turn openings and one held-out lmath initial opening")
    sid, index, episode = initial[0][:3]
    return dict(row=sid, index=index, episode=episode)


def quantiles(group, field):
    values = [c[field] for c in group if c[field] is not None]
    if not values:
        return dict(n=0, none=len(group))
    qs = np.quantile(values, [0, .1, .5, .9, 1])
    return dict(n=len(values), none=len(group) - len(values),
                **dict(zip(("min", "p10", "p50", "p90", "max"), qs.round(4).tolist(), strict=True)))


def summarize(items):
    counts = Counter((c["cause"], c["context"], c["source"]) for c in items)
    groups = defaultdict(list)
    for c in items:
        groups[c["cause"]].append(c)
    stats = {}
    for cause in CAUSES:
        group = groups[cause]
        stats[cause] = dict(n=len(group), h1_targets=Counter(c["h1_target"] for c in group),
                            **{k: quantiles(group, k) for k in ("silence_s", "time_to_window_s", "if_listening_s")})
    return dict(total=len(items), by_cause=stats,
                counts=[dict(cause=k, context=ctx, source=source, n=n)
                        for (k, ctx, source), n in sorted(counts.items())])


def build(timing):
    report = h0.read_json(timing / "b38/N1d/labels_report.json")
    cases = replay(timing, report)
    extra = verify(cases, report)
    return dict(rate=RATE, heldout_initial=extra, definitions=CAUSES,
                summary={name: summarize(group) for name, group in cases.items()}, cases=cases)


def examples(cases):
    """Prefer a mix of contexts and policy targets, with different rows and readable excerpts."""
    for cause in CAUSES:
        pool = [c for c in cases if c["cause"] == cause]
        seen = set()
        for _ in range(min(3, len(pool))):
            def priority(c):
                return (c["row"] in seen, not c["input_text"] or len(c["teacher_opening"]) < 9,
                        (c["context"], c["h1_target"]) in seen, c["source"] in seen, c["event_label"] in seen,
                        -len(c["teacher_opening"]), c["row"], c["index"])
            case = min(pool, key=priority)
            pool.remove(case)
            seen.update([case["row"], case["source"], case["event_label"], (case["context"], case["h1_target"])])
            yield case


def markdown(result):
    stats = result["summary"]
    extra = result["heldout_initial"]
    current = stats[AFTER]["by_cause"]
    converted = current["native mid-thought"]
    lines = ["# Teacher openings with CE and SURVIVE", "",
             f"**N1d has 644 conflicts.** H1 left {644 - converted['n']} at SURVIVE. The native mid-thought "
             f"rule converted {converted['n']} more ({converted['h1_targets']['WINDOW']} WINDOW and "
             f"{converted['h1_targets']['OVERDUE']} OVERDUE). The largest groups are "
             f"short silence ({current['short silence']['n']}) and null remarks "
             f"({current['remark / null context']['n']}).", "",
             "All 644 match `n1d_conflicts` by row, token index, episode, context, family/task and draw count. "
             "N1 and N1c share the same epoch. Each has exactly those 644 plus 422 within-turn openings "
             f"and one held-out initial opening at `{extra['row']}@{extra['index']}` (episode {extra['episode']}). "
             "The 422 include the held-out re-opens.", "",
             "## Why the opening received SURVIVE", "",
             "| Cause | N1d | N1 / N1c each | Decision |", "|---|---:|---:|---|"]
    for cause, text in result["definitions"].items():
        lines.append(f"| {cause} | {current[cause]['n']} | {stats[BEFORE]['by_cause'][cause]['n']} | {text} |")
    lines += ["| **Total** | **644** | **1,067** | |", "",
              "Each opening counts once. When H1 already assigned SURVIVE, its reason takes precedence. "
              "Mid-sentence describes the input. Mid-thought describes the teacher’s preceding model token. "
              "The R timer uses the active state or final response unit. Silence uses the latest arrival of any kind.", "",
              "## Counts by context and source", ""]
    sources = sorted({c["source"] for c in stats[BEFORE]["counts"]})
    for name in (AFTER, BEFORE):
        counts = defaultdict(Counter)
        for c in stats[name]["counts"]:
            counts[c["context"], c["cause"]][c["source"]] += c["n"]
        lines += [f"### {name}", "", "| Context | Cause | " + " | ".join(sources) + " | Total |",
                  "|---|---|" + "---:|" * (len(sources) + 1)]
        for ctx in ("initial", "new_input", "within"):
            for cause in CAUSES:
                values = counts.get((ctx, cause))
                if values:
                    cells = " | ".join(str(values[s]) for s in sources)
                    lines.append(f"| {ctx} | {cause} | {cells} | {values.total()} |")
        totals = sum(counts.values(), Counter())
        lines += ["| **All** | | " + " | ".join(str(totals[s]) for s in sources) + f" | **{totals.total():,}** |", ""]
    lines += ["## Timing in seconds", "",
              "A recorded `[r]` ends its listening episode. The scan found **no later WINDOW in the same "
              "recorded episode**. A WINDOW at the opening itself does not count. Missing times are shown as "
              "none (JSON null) and excluded from quantiles.", "",
              "The last column separately estimates when policy WINDOW could start if listening continued. "
              "It replays H1 on the remaining units of the same input up to the trace end or a different event, "
              "whichever comes first. It tests policy clocks without predicting future model decisions. "
              "Values give n and min / p10 / median / p90 / max in seconds, with linear interpolation.", "",
              "| Epoch | Cause | Cases | Silence | Later recorded WINDOW | If still listening |",
              "|---|---|---:|---|---|---|"]

    def times(q):
        if not q["n"]:
            return "none"
        return f"{q['n']} · " + " / ".join(f"{q[k]:.3f}".rstrip("0").rstrip(".")
                                            for k in ("min", "p10", "p50", "p90", "max"))

    for name in (AFTER, BEFORE):
        for cause, record in stats[name]["by_cause"].items():
            if record["n"]:
                lines.append(f"| {name} | {cause} | {record['n']} | {times(record['silence_s'])} | "
                             f"{times(record['time_to_window_s'])} | {times(record['if_listening_s'])} |")
    lines += ["", "## Example openings", "",
              "Examples are shared by all three arms except within-turn, which applies to N1 and N1c only. "
              "Each shows up to 30 delivered input tokens and 16 reply tokens. A slash separates input events. "
              "Identifiers use zero-based token indices.", "",
              "| Cause | Row@index | Context | Input before opening | Teacher opening |",
              "|---|---|---|---|---|"]

    def cell(text):
        return " ".join(text.split()).replace("|", "&#124;").replace("<", "&lt;")

    cases = result["cases"]
    for case in examples(cases[AFTER] + [c for c in cases[BEFORE] if c["context"] == "within"]):
        lines.append(f"| {case['cause']} | `{case['row']}@{case['index']}` | {case['context']} | "
                     f"{cell(case['input_text'])} | {cell(case['teacher_opening'])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    timing = Path(rtpaths.root()) / "runs/timing"
    out = timing / "b38/N1d"
    result = build(timing)
    text = markdown(result)
    h0.save_json(out / "conflict_causes.json", result)
    (out / "conflict_causes.md").write_text(text)
    print({name: s["total"] for name, s in result["summary"].items()})
