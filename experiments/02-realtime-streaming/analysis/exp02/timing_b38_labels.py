"""Rebuild N1 and prepare the N1d epoch, held-out rows and before/after R1e audit."""
from rtstream import paths as rtpaths

from collections import Counter, defaultdict
import os
from pathlib import Path

from analysis.exp02 import decision_head as h0, decision_head_h1 as h1, r1e_label_audit as audit
from smodel import joint_head_data as data, joint_head_native as native, joint_head_n1d as n1d
from smodel import joint_head_restricted as rq

BEFORE, AFTER = "N1/N1c", "N1d"


def conflicts(positions, lookup, labels, reply_id):
    """CE at slot i-1 predicts token i. Overdue capping never changes SURVIVE."""
    for i, episode, target, _, _ in positions:
        if target == h1.SURVIVE and labels[i - 1] == reply_id:
            yield lookup[i][0], episode, i


def build(timing):
    out = timing / "b38/N1d"
    out.mkdir(exist_ok=True)
    batches, _, stats = native.checked_mix(timing, "A_mixu")
    tok, markers, _, positions_for, collection = rq.position_inputs(timing)
    teachers = [r for b in batches for r in b if r["kind"] != "rollout"]
    problems = n1d.problem_ids(timing / "b30/export_bt4/arm_S")
    held = n1d.heldout_slice(teachers, problems)
    print("Held out", len(held["ids"]), "of", held["population"], "problems", held["row_counts"], flush=True)
    pending, repeats = {}, Counter()
    for batch in batches:
        for row in batch:
            key = row["kind"], row["id"]
            if pending.setdefault(key, row) is not row:
                raise ValueError(f"Unexpected repeat for {key}")
            repeats[key] += 1
    counts = {name: {f"{k}/{t}": dict(rows=0, **{c: Counter() for c in audit.CONTEXTS})
                     for k in audit.KINDS for t in audit.TASKS} for name in (BEFORE, AFTER)}
    windows = {name: {g: dict(length=Counter(), members=Counter(), boundary=0, mid_thought=0,
                              masked_reopens=0, masked_positions=0) for g in counts[BEFORE]}
               for name in (AFTER, "heldout")}
    cases = []
    held_rows, changed = [], {}
    conversions = {name: Counter() for name in counts}
    for key, task, trace in data.source_traces(timing, set(pending), tok, markers, collection):
        row, n = pending.pop(key), repeats[key]
        kind, sid = key
        group = kind + "/" + (task if task in audit.TASKS else "other")
        excluded = kind != "rollout" and sid in held["rows"]
        if (task == "lmath") != (kind in ("streaming", "branch") and row["item"] in problems):
            raise ValueError(f"Missing or inconsistent lmath source for {sid}")
        lookup, events = {}, []
        if trace is not None:
            points = positions_for(trace)
            if (trace["ids"] != row["input_ids"] or [tuple(p[k] for k in data.POSITION_FIELDS)
                    for p in points] != list(map(tuple, row["positions"]))):
                raise ValueError(f"Source decisions differ from prepared mix at {key}")
            lookup = h1.contexts(trace, markers, points)
            row["positions"], before_counts, _ = native.native_targets(points)
            conversions[BEFORE].update({k: v * n for k, v in before_counts.items()})
            after, after_counts, events = native.native_targets(
                points, within_turn="teacher_event", lookup=lookup, kind=kind, truncated=trace.get("truncated", False),
                for_scoring=excluded)
            if not excluded:
                conversions[AFTER].update({k: v * n for k, v in after_counts.items()})
            if after != row["positions"]:
                changed[key] = after
            if excluded:
                positions = [dict(index=i, clock=p["clock"], target=t) for p, (i, _, t, _, _) in
                             zip(points, after, strict=True)]
                held_rows.append(dict(item=sid, source=kind, split="heldout", ids=trace["ids"],
                                      positions=positions, events=events))
            hist = windows["heldout" if excluded else AFTER][group]
            openings = {p["index"]: p for p in points if p["is_opening"]}
            for event in events:
                opening = openings[event["end"]]
                hist["mid_thought"] += (h1.POSITION_TYPES[opening["position_type"]] == "mid_thought") * n
                if opening["target"] == h1.MASKED:
                    hist["masked_reopens"] += n
                    hist["masked_positions"] += event["length"] * n
                for field in ("length", "members"):
                    hist[field][event[field]] += n
                hist["boundary"] += event["boundary"] * n
        for name in counts:
            if name == AFTER and excluded:
                continue
            record = counts[name][group]
            record["rows"] += n
            positions = changed.get(key, row["positions"]) if name == AFTER else row["positions"]
            for ctx, values in audit.count_row(positions, lookup, row["labels"], markers.r).items():
                record[ctx].update({k: v * n for k, v in values.items()})
            for ctx, episode, i in conflicts(positions, lookup, row["labels"], markers.r):
                record[ctx]["ce_survive"] += n
                if name == AFTER:
                    cases.append(dict(group=group, context=ctx, row=sid, episode=episode, index=i, draws=n))
        if len(pending) % 2000 == 0:
            print("Remaining source rows", len(pending), flush=True)
    if pending or {r["item"] for r in held_rows} != set(held["rows"]):
        raise ValueError("Incomplete source traces or held-out rows")
    parent = n1d.epoch_stats(batches, stats, conversions[BEFORE])
    for arm in ("N1", "N1c"):
        info = h0.read_json(timing / f"b38/{arm}/run_info.json")
        for field in (*n1d.PARENT_KEYS, "first_50_batch_order_sha256"):
            if parent[field] != info[field]:
                raise ValueError(f"Rebuilt {field} differs from {arm}")
    batches = n1d.exclude_heldout(batches, held["rows"])
    for batch in batches:
        for row in batch:
            key = row["kind"], row["id"]
            if key in changed:
                row["positions"] = changed[key]
    training = n1d.epoch_stats(batches, stats, conversions[AFTER])
    totals = {}
    for name, groups in counts.items():
        totals[name] = {ctx: sum((g[ctx] for g in groups.values()), Counter()) for ctx in audit.CONTEXTS}
        for group in [*groups.values(), totals[name]]:
            for ctx in audit.CONTEXTS:
                c = group[ctx]
                for field in (*audit.FIELDS, "raw_window", "raw_overdue", "raw_survive", "raw_masked", "ce_survive"):
                    c.setdefault(field, 0)
                if c["positions"] != c["survive"] + c["event"] + c["masked"]:
                    raise ValueError("Incomplete position accounting")
    for name, epoch in ((BEFORE, parent), (AFTER, training)):
        for target, total in epoch["positions"].items():
            if sum(c["raw_" + target] for c in totals[name].values()) != total:
                raise ValueError(f"Wrong {target} total in {name}")
    h0.save_positions_manifest(out / "mix.jsonl.gz", batches)
    h0.save_positions_manifest(out / "heldout_positions.jsonl.gz", sorted(held_rows, key=lambda r: r["item"]))
    h0.save_json(out / "heldout_lmath.json", held)
    training.update(data_sha256=h0.sha256(out / "mix.jsonl.gz"), within_turn="teacher_event",
                    heldout_sha256=held["sha256"], parent={k: parent[k] for k in n1d.PARENT_KEYS})
    result = dict(training=training, counts=counts, totals=totals, windows=windows, heldout=held,
                  n1d_conflicts=cases,
                  heldout_positions_sha256=h0.sha256(out / "heldout_positions.jsonl.gz"),
                  b34_sha256=collection["manifest_sha256"])
    h0.save_json(out / "labels_report.json", result)
    return result


def conflict_table(result):
    totals = result["totals"]
    cases = result["n1d_conflicts"]
    lines = ["## SURVIVE and [r] CE conflicts", "",
             "A conflict requires both targets at the same decision. Each cell gives conflicts / recorded "
             "openings, including rollouts in the denominator. N1 and N1c share the verified epoch.", "",
             "| Context | Family/task | N1 | N1c | N1d |", "|---|---|---:|---:|---:|"]

    def cell(c):
        return f"{c['ce_survive']:,} / {c['opens']:,}"

    before, after = result["counts"][BEFORE], result["counts"][AFTER]
    for ctx in audit.CONTEXTS:
        for group in before:
            base = cell(before[group][ctx])
            lines.append(f"| {ctx} | {group} | {base} | {base} | {cell(after[group][ctx])} |")
        base = cell(totals[BEFORE][ctx])
        lines.append(f"| **{ctx}** | **Total** | {base} | {base} | {cell(totals[AFTER][ctx])} |")
    base = cell(sum(map(Counter, totals[BEFORE].values()), Counter()))
    current = sum(map(Counter, totals[AFTER].values()), Counter())
    lines.append(f"| **All** | **Total** | {base} | {base} | {cell(current)} |")
    if cases:
        lines += ["", "### Remaining N1d cases", "",
                  f"N1d has {totals[AFTER]['within']['ce_survive']:,} within-turn conflicts and "
                  f"{current['ce_survive']:,} across all contexts. Initial and new-input labels are unchanged "
                  "on retained rows. Each entry gives the row ID and zero-based token index. "
                  "The JSON also records episode and draw count.", ""]
        groups = defaultdict(list)
        for case in cases:
            groups[case["context"], case["group"]].append(f"`{case['row']}@{case['index']}`")
        for (ctx, group), entries in sorted(groups.items()):
            lines += [f"#### {ctx} · {group} ({len(entries)})", ""]
            lines.extend("- " + ", ".join(chunk) for chunk in h0.chunks(sorted(entries), 6))
            lines.append("")
    return lines


def markdown(result):
    train = result["training"]
    parent, held = train["parent"], result["heldout"]
    lines = ["# N1d survival labels", "",
             "The N1/N1c epoch matches both saved receipts. N1d removes only the held-out teacher rows "
             "and keeps all rollout draws in their original batches. The CE guard is separate.", "",
             "| Epoch | Positions | SURVIVE | WINDOW | OVERDUE | Explicitly masked |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, stats in ((BEFORE, parent), (AFTER, train)):
        counts = stats["positions"]
        lines.append(f"| {name} | {sum(counts.values()):,} | {counts['survive']:,} | {counts['window']:,} "
                     f"| {counts['overdue']:,} | {counts.get('masked', 0):,} |")
    scoring = result["windows"]["heldout"].values()
    denominator = sum(sum(g["length"].values()) for g in scoring)
    mid = sum(g["mid_thought"] for g in scoring)
    masked = sum(g["masked_positions"] for g in result["windows"][AFTER].values())
    lines += ["", f"- N1/N1c data SHA-256 `{parent['data_sha256']}`",
              f"- N1/N1c positions SHA-256 `{parent['positions_sha256']}`",
              f"- N1d data SHA-256 (`mix.jsonl.gz`) `{train['data_sha256']}`",
              f"- N1d positions SHA-256 `{train['positions_sha256']}`",
              f"- Held-out slice SHA-256 `{held['sha256']}`",
              f"- Held-out positions SHA-256 `{result['heldout_positions_sha256']}`", "",
              "## Held-out lmath", "",
              f"Ranked {held['population']} distinct source problem IDs by SHA-256 of "
              f"`{held['seed']}/<source ID>` and selected the first {len(held['ids'])} "
              f"(15% rounded to the nearest problem). Held out {held['row_counts']['streaming']} streaming "
              f"and {held['row_counts']['branch']} branch rows. The slice digest covers sorted compact JSON "
              "without its own sha256 field.", "",
              f"R_progress retains all {denominator} teacher re-opens, including {mid} causal mid-thought "
              "openings. The training mask does not change scoring. Hazard uses the original non-mid-thought "
              "members of each span. An empty window has zero hazard. Early hazard uses all decisions before "
              "the span.", "", "## Within-turn teacher re-opens", "",
              "| Epoch | Teacher re-opens | [r] with EVENT | [r] with SURVIVE | Masked mid-thought [r] "
              "| Nonempty windows |", "|---|---:|---:|---:|---:|---:|"]
    for name, groups in result["counts"].items():
        c = sum((Counter(g["within"]) for k, g in groups.items()
                 if k.startswith(("streaming/", "branch/"))), Counter())
        reached = sum(v for g in result["windows"].get(name, {}).values()
                      for k, v in g["members"].items() if int(k))
        masked_opens = sum(g["masked_reopens"] for g in result["windows"].get(name, {}).values())
        lines.append(f"| {name} | {c['opens']} | {c['open_event']} | {c['open_survive']} | "
                     f"{masked_opens} | {reached} |")
    lines += ["", "All teacher re-opens anchor a span in the corrected labels. The last thought boundary "
              "in the final 32 decisions starts it, with an eight-decision fallback clipped to the episode. "
              f"When [r] is causal mid-thought, N1d masks the full training span ({masked:,} positions "
              "including the openings) and keeps [r] CE. Other mid-thought decisions stay SURVIVE. "
              "Boundary and fallback describe how the span starts.", "",
              "| Slice | Family/task | Re-opens | Boundary | Fallback | Span length × count | WINDOW members × count |",
              "|---|---|---:|---:|---:|---|---|"]
    for name, groups in result["windows"].items():
        for group, hist in groups.items():
            n = sum(hist["length"].values())
            if n:
                cells = [" ".join(f"{k}×{v}" for k, v in sorted(hist[field].items(), key=lambda p: int(p[0])))
                         for field in ("length", "members")]
                lines.append(f"| {name} | {group} | {n} | {hist['boundary']} | {n - hist['boundary']} "
                             f"| {cells[0]} | {cells[1]} |")
    lines += ["", *conflict_table(result), "## Counting rules", "",
              "Within covers steps after a previous opening with no later arrival. New input starts at an "
              "arrival after the opening, including input during speech. Initial runs through the first opening. "
              "An episode spanning an arrival counts once in each context. Probes use the closing token’s clock.",
              "", "Positions = SURVIVE + EVENT + masked. EVENT includes WINDOW members and positive-weight "
              "overdue steps. Masked includes explicit exclusions from survival and zero-weight overdue steps. "
              "Open S/E/M/X counts recorded listening-mode [r] by survival, event, masked or excluded target. "
              "Open CE counts token-level [r] targets. Raw S/W/O/M gives survival, window, overdue and explicit "
              "masks before capping. Rows count epoch draws.", ""]
    return "\n".join([*lines, *audit.tables(result, raw=True)])


if __name__ == "__main__":
    root = Path(rtpaths.root()) / "runs/timing"
    result = build(root)
    (root / "b38/N1d/labels_report.md").write_text(markdown(result))
    print(result["training"], result["totals"][AFTER]["within"], flush=True)
