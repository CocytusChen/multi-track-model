"""B35c CPU comparison of unrestricted and non-mid-thought opening schedules."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from analysis.exp02 import decision_head as h0, decision_head_arrival as arrival
from analysis.exp02 import decision_head_floor as floor, decision_head_h1b as h1b
from analysis.exp02 import decision_head_joint as joint, decision_head_trace as b33
from analysis.exp02.decision_head_h1 import QUERY_TYPES as TYPES, query_points

ARMS = ("A_cap_rb", "B_cap_rb")
MODES = ("unrestricted", "restricted")
COHORTS = {"rollout": "BT rollout", "export": "Teacher"}


def count_types(types):
    counts = Counter(types)
    return {t: counts[t] for t in TYPES}


def type_table(result):
    return ["| B34 position type | BT rollout count | Teacher count |",
            "|---|---:|---:|",
            *(f"| `{typ}` | {result['rollout'][typ]:,} | {result['export'][typ]:,} |" for typ in TYPES)]


def floor_markdown(result):
    lines = ["# B35c perfect-head floor", "",
             "The floor uses the B34d listening segments and opening rules. Its B34d gap measure "
             "ends at the first hypothetical opening. The full observed gap measure uses every "
             "recorded query point in [R, R + 2 s].", "",
             "| Cohort | Query schedule | Too late % | R with no query in window % | R without query / candidates | "
             "Observed gap p50 / p90 (s) | Observed gaps | B34d gap p50 / p90 (s) | B34d gaps |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for source in joint.SOURCES:
        for mode in MODES:
            metrics = result["schedules"][mode][source]
            observed, b34d = metrics["full_observed_gaps"], metrics["gaps"]["all"]
            show = h1b.cell
            lines.append(f"| {COHORTS[source]} | {mode} | {show(metrics['too_late_pct'])} | "
                         f"{show(metrics['r_no_physical_window_pct'])} | "
                         f"{metrics['r_no_physical_window']} / {metrics['r_candidates']} | "
                         f"{show(observed['median_s'])} / {show(observed['p90_s'])} | {observed['n']:,} | "
                         f"{show(b34d['median_s'])} / {show(b34d['p90_s'])} | {b34d['n']:,} |")
    lines += ["", "## Held-out position counts", "", *type_table(result["position_types"]),
              "", f"Wall time {result['wall_seconds']:.1f} s."]
    return "\n".join(lines) + "\n"


def evaluate_floor(storage, out):
    start = time.monotonic()
    scores, candidates = defaultdict(list), defaultdict(list)
    gaps, observed = (defaultdict(lambda: defaultdict(list)) for _ in range(2))
    types = defaultdict(Counter)
    for row, trace, context, labels, markers in floor.heldout_traces(storage):
        source = row["source"]
        position_types = [p["type"] for p in row["positions"]]
        query = query_points(position_types)
        types[source].update(position_types)
        for mode, mask in zip(MODES, (None, query), strict=True):
            key = mode, source
            score, per_r, per_action = floor.score_trace(row, trace, context, labels, markers, query=mask,
                                                        full_gaps=observed[key])
            scores[key].append(score)
            candidates[key].extend(per_r)
            for action, values in per_action.items():
                gaps[key][action].extend(values)
    baseline = h0.read_json(storage / "runs/timing/b34/h1b/floor/floor.json")
    schedules = defaultdict(dict)
    for key in scores:
        mode, source = key
        metrics = floor.summarize(scores[key], candidates[key], gaps[key])
        if mode == "unrestricted" and metrics != baseline[source]:
            raise ValueError(f"Unrestricted {source} floor differs from B34d")
        metrics["full_observed_gaps"] = floor.percentiles(
            [gap for values in observed[key].values() for gap in values])
        schedules[mode][source] = metrics
    result = dict(position_types={s: count_types(types[s]) for s in joint.SOURCES}, schedules=schedules,
                  wall_seconds=time.monotonic() - start)
    h0.save_json(out / "floor.json", result)
    (out / "floor.md").write_text(floor_markdown(result))
    print(f"Floor finished in {result['wall_seconds']:.1f} s", flush=True)


def assert_unrestricted_summary(reports, reference):
    """Compare every metric cell for the five recomputed heads at B35's published precision."""
    rendered = joint.summary_text(reports, {}, ARMS)
    expected = reference.splitlines()
    for label in reports:
        prefix = f"| {label} |"
        got = [line for line in rendered.splitlines() if line.startswith(prefix)]
        want = [line for line in expected if line.startswith(prefix)]
        if len(got) != 1 or got != want:
            raise ValueError(f"Unrestricted {label} differs from the published B35 summary\n"
                             f"Expected: {want}\nActual: {got}")


def sweep(cohorts, items_by_source, logits, paths, jobs, *, causal=None):
    modes = MODES if causal is None else ("restricted", "causal_restricted")
    reports = {mode: {} for mode in modes}
    for label, z in logits.items():
        path = paths[label]
        tap = jobs[path.parent.name]["tap"] if label.startswith("Trained ") else (
            "L21" if label == "Frozen BT B" else "last")
        points = {mode: [] for mode in modes}
        for source, (keep, data, query) in cohorts.items():
            zv, items = z[keep], items_by_source[source]
            masks = (None, query) if causal is None else (query, causal[source])
            for bias in b33.BIAS_GRID:
                for mode, mask in zip(modes, masks, strict=True):
                    points[mode].append(dict(row=label, arm=label, layer=tap, source=source,
                                             **arrival.score(data, zv, items, bias, query=mask)))
        digest = h0.sha256(path)
        for mode, entries in points.items():
            best, wake = joint.operating_points(entries)
            reports[mode][label] = dict(head=str(path), head_sha256=digest, thresholds=arrival.GATES,
                                       selected_bias=best["bias"], passed=best["passed"], first_post_r_bias=wake,
                                       operating_points=entries)
        print(f"Swept both schedules for {label}", flush=True)
    return reports


def gate_pair(points, bias, key):
    if bias is None:
        return "—"
    metrics = {p["source"]: p["metrics"][key] for p in points if p["bias"] == bias}
    return " / ".join(h1b.cell(metrics[source]) for source in joint.SOURCES)


def display_fields(raw_mid):
    if raw_mid:
        return (joint.METRICS[0], "mid_uncorrected", *joint.METRICS[1:]), "Raw mid % | ", "---:|"
    return joint.METRICS, "", ""


def summary_markdown(reports, *, title="B35c restricted query points", raw_mid=False):
    keys, mid_header, mid_align = display_fields(raw_mid)
    schedules = ("The causal schedule uses only the prefix. The restricted schedule uses recorded actions."
                 if "causal_restricted" in reports else "This comparison uses the recorded query schedule.")
    lines = [f"# {title}", "",
             "Pairs are held-out BT rollout / teacher. Each head and schedule uses its own rollout bias sweep. "
             "The selected bias is the lowest one that passes all gates, or the best fallback by gate count "
             "and normalized miss.", "",
             f"The recorded `thought_end` label can depend on the action token. {schedules}", "",
             f"| Head | Operating point | Schedule | Bias | Too early % | {mid_header}Mid ×1.6 % | Post-R wake | "
             "Short-silence AUC | Reopen % | Too late % | Rollout gates |",
             f"|---|---|---|---:|---:|{mid_align}---:|---:|---:|---:|---:|---:|"]
    for label in reports["restricted"]:
        for bias_key, point in (("selected_bias", "Selected"), ("first_post_r_bias", "First wake ≥ 0.7")):
            for mode in reports:
                report = reports[mode][label]
                bias, points = report[bias_key], report["operating_points"]
                fields = " | ".join(gate_pair(points, bias, k) for k in keys)
                rollout = next((p for p in points if p["bias"] == bias and p["source"] == "rollout"), None)
                bias_label = "—" if bias is None else f"{bias:+g}"
                count = "—" if rollout is None else f"{sum(rollout['gates'].values())}/{len(arrival.GATES)}"
                lines.append(f"| {label} | {point} | {mode} | {bias_label} | {fields} | {count} |")
    return "\n".join(lines) + "\n"


def gates_markdown(result, *, title="B35c gate sweeps", raw_mid=False):
    keys, mid_header, mid_align = display_fields(raw_mid)
    lines = [f"# {title}", "", *type_table(result["position_types"]), "",
             "Mid-thought steps contribute zero hazard on the restricted schedule. "
             "Short-silence AUC uses query points. The reopening gate is ≤ 1%.", ""]
    for mode in result["schedules"]:
        lines += [f"## {mode.title()}", "",
                  f"| Head | Cohort | Bias | Too early % | {mid_header}Mid ×1.6 % | Post-R wake | Short-silence AUC | "
                  "Reopen % | Too late % | Gates |", f"|---|---|---:|---:|{mid_align}---:|---:|---:|---:|---:|---:|"]
        for label, report in result["schedules"][mode].items():
            for point in report["operating_points"]:
                metrics = " | ".join(h1b.cell(point["metrics"][k]) for k in keys)
                count = sum(point["gates"].values())
                lines.append(f"| {label} | {COHORTS[point['source']]} | {point['bias']:+g} | {metrics} | "
                             f"{count}/{len(arrival.GATES)} |")
        lines.append("")
    lines.append(f"Wall time {result['wall_seconds']:.1f} s.")
    return "\n".join(lines) + "\n"


def query_cohorts(run, data):
    items = h0.read_json(run / "collect.json")["heldout_items"]
    cohorts, types = {}, {}
    for source in joint.SOURCES:
        keep = data["source"] == source
        if set(data["item"][keep]) != set(items[source]) or len(items[source]) != joint.COHORT_SIZES[source]:
            raise ValueError(f"Held-out score join differs for {source}")
        local = {k: v[keep] for k, v in data.items() if k != "type"}
        position_types = data["type"][keep]
        types[source] = count_types(position_types)
        cohorts[source] = keep, local, query_points(position_types)
    return cohorts, items, types


def evaluate_gates(storage, out):
    start = time.monotonic()
    timing = storage / "runs/timing"
    args = SimpleNamespace(out=timing / "b35", run=timing / "b34", base=timing / "b30/sft_bt_s0/final")
    features = arrival.Features(args)
    jobs = {arm: joint.completed_extraction(args, features.job, arm) for arm in ARMS}
    if any(job is None for job in jobs.values()):
        raise ValueError("Check R requires completed held-out features for both trained arms")
    data, logits, paths = joint.score_logits(args, features, jobs, position_manifest=args.run / "positions.jsonl.gz")
    cohorts, items, types = query_cohorts(args.run, data)
    reports = sweep(cohorts, items, logits, paths, jobs)
    assert_unrestricted_summary(reports["unrestricted"], (args.out / "summary.md").read_text())
    floor_path = out / "floor.json"
    if floor_path.is_file() and h0.read_json(floor_path)["position_types"] != types:
        raise ValueError("Floor and gates used different position-type counts")
    result = dict(position_types=types, schedules=reports, matches_published_b35_summary=True,
                  manifest_sha256=features.job["manifest_sha256"], wall_seconds=time.monotonic() - start)
    h0.save_json(out / "gates.json", result)
    (out / "gates.md").write_text(gates_markdown(result))
    (out / "summary.md").write_text(summary_markdown(reports))
    print(f"Gates finished in {result['wall_seconds']:.1f} s and matched the unrestricted B35 summary", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("floor", "gates", "all"))
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--arm", choices=joint.RESTRICTED_GATE_ARMS, help="Score a run on both query schedules")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    storage = Path(rtpaths.root())
    if args.arm:
        if args.phase != "gates":
            parser.error("--arm applies to the gates phase")
        from analysis.exp02.decision_head_restricted import evaluate_gates as restricted_gates

        restricted_gates(storage / "runs/timing", args.arm)
        return
    out = storage / "runs/timing/b35/checkR"
    out.mkdir(parents=True, exist_ok=True)
    if args.phase in ("floor", "all"):
        evaluate_floor(storage, out)
    if args.phase in ("gates", "all"):
        evaluate_gates(storage, out)


if __name__ == "__main__":
    main()
