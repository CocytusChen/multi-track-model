"""B38 matched post-R diagnostics and the pre-registered bias-zero read rule."""

from decimal import Decimal
from itertools import combinations
import math
from pathlib import Path

from analysis.exp02 import decision_head as h0, decision_head_arrival as arrival
from analysis.exp02 import decision_head_check_r as check, decision_head_joint as joint
from analysis.exp02 import timing_b38_reopen as reopen
from analysis.exp02.decision_head_h1b import cell
from smodel.joint_head_native import N1D_CANDIDATES, QUERIES

HEADS = (("A_rqb", "restricted"), ("A_mixu", "unrestricted"))
FIELDS = {"auc": "AUC", "post_r_wake": "Post-R", "too_early": "Too early %",
          "mid_uncorrected": "Raw mid %", "mid_x1_64": "Mid ×1.64 %", "too_late": "Too late %",
          "reopen_pct": "Reopen %", "gates_passed": "Gates passed"}
DIAGNOSTIC_FIELDS = {k: v for k, v in FIELDS.items() if k != "gates_passed"}
N1_ARMS = ("N1m", "N1c", "N1")
N2_ARMS = ("N2m", "N2c", "N2")


def bias_grid(low, high, step):
    """Include both endpoints and always score the registered zero."""
    if not all(map(math.isfinite, (low, high, step))) or not (low <= 0 <= high and low < high and step > 0):
        raise ValueError("Bias grid must span zero with a positive step")
    low, high, step = (Decimal(str(v)) for v in (low, high, step))
    count = (high - low) / step
    if count != int(count):
        raise ValueError("Bias step must divide the grid interval")
    biases = {float(low + i * step) for i in range(int(count) + 1)}
    return tuple(sorted(biases | {0.}))


# BT reaches only 0.635 at +6. Include the first integer bias that clears 0.7.
BIAS_GRID = bias_grid(-4., 7., .25)


def extraction_arm(args, directory):
    if directory.resolve() == args.base.resolve():
        return "BT"
    for arm in ("BT", *QUERIES):
        if directory == Path(arm) or directory.resolve() == (args.out / arm).resolve():
            return arm
    raise ValueError("Expected a B38 native run directory or the frozen BT final/")


def n1_arm(jobs):
    return next((arm for arm in N1_ARMS if arm in jobs), "N1")


def registered_arms(jobs):
    n2 = next((arm for arm in N2_ARMS if arm in jobs), "N2")
    arms = [n1_arm(jobs)]
    arms.extend(arm for arm in N1D_CANDIDATES if arm in jobs)
    return [(arm, QUERIES[arm]) for arm in (*arms, n2)]


def arm_label(arm, jobs):
    job = jobs.get(arm, {})
    return f"{arm}@step{job['checkpoint_step']}" if "checkpoint_step" in job else arm


def failed_read_gates(metrics, *, spurious=None):
    """Use unrounded rollout rates. The registered mid cutoff applies to raw mid."""
    flags = arrival.gate_flags(dict(metrics, mid=None))
    del flags["mid"]
    if spurious is not None:
        del flags["reopen_pct"]
        flags["r_spurious"] = reopen.spurious_gate(spurious)
    mid = metrics["mid_uncorrected"]
    flags["mid_uncorrected"] = mid is not None and mid <= 7.5
    return [name for name, passed in flags.items() if not passed]


def qualifies(metrics):
    return not failed_read_gates(metrics)


def display(point):
    m = point["metrics"]
    row = {k: m[k] for k in FIELDS if k in m}
    row.update(bias=point["bias"], mid_x1_64=1.64 * m["mid_uncorrected"], gates_passed=sum(point["gates"].values()))
    return row


def sweep(data, z, items, query, grid=BIAS_GRID):
    points = []
    for bias in grid:
        p = arrival.score(data, z, items, bias, query=query)
        p["metrics"]["mid_x1_64"] = 1.64 * p["metrics"]["mid_uncorrected"]
        points.append(p)
    zero = next(p for p in points if p["bias"] == 0)
    first = next((p for p in points if p["gates"]["post_r_wake"]), None)
    return dict(operating_points=points, bias_zero=zero, first_post_r=first,
                first_post_r_bias=first["bias"] if first else None, qualifies=qualifies(zero["metrics"]))


def reference(timing, arm, mode, digest):
    table = h0.read_json(timing / "b35/b35e" / arm / "gates.json")
    report = table["schedules"][mode][f"Trained {arm}"]
    if table["manifest_sha256"] != digest or report["head_sha256"] != h0.sha256(timing / "b35" / arm / "head.pt"):
        raise ValueError(f"{arm} B35e gates differ from the frozen manifest or head")
    points = {p["bias"]: p for p in report["operating_points"] if p["source"] == "rollout"}
    first = report["first_post_r_bias"]
    return dict(operating_points=[display(points[b]) for b in sorted(points)],
                first_post_r_bias=display(points[first]) if first is not None else None,
                selected_bias=display(points[report["selected_bias"]]))


def frozen_references(timing, digest):
    return {f"{arm} ({mode})": reference(timing, arm, mode, digest)
            for mode in check.MODES for arm, _ in HEADS}


def interpolate(curve, target):
    """Invert a bias-ordered monotone curve, taking the first bias on a plateau."""
    rates = [row["post_r_wake"] for row in curve]
    if target is None or not rates or any(r is None for r in rates):
        return None
    if any(b < a for a, b in zip(rates, rates[1:])):
        raise ValueError("Post-R must be nondecreasing with bias")
    if target < rates[0] or target > rates[-1]:
        return None
    i = next(i for i, rate in enumerate(rates) if rate >= target)
    keys = ("bias", *DIAGNOSTIC_FIELDS)
    if rates[i] == target:
        return {k: curve[i][k] for k in keys}
    lo, hi = curve[i - 1], curve[i]
    # Work in the recorded decimal values so an exact tie (e.g. halfway
    # between 0.7 and 0.9) cannot become a strict improvement by one ULP.
    left, right, goal = (Decimal(str(v)) for v in (rates[i - 1], rates[i], target))
    weight = (goal - left) / (right - left)

    def linear(a, b):
        if a is None or b is None:
            return None
        x, y = Decimal(str(a)), Decimal(str(b))
        return float(x + weight * (y - x))

    return {k: linear(lo[k], hi[k]) for k in keys}


def matched_pair(candidate, comparator, curves, references):
    """Match the native pair first. Frozen heads never constrain the common target."""
    pair = (comparator, candidate)
    maxima = [max((p["post_r_wake"] for p in curves[name] if p["post_r_wake"] is not None), default=None)
              for name in pair]
    common = min(maxima) if None not in maxima else None

    def at(target):
        rows = {name: interpolate(curves[name], target) for name in pair}
        fallback = []
        for name, ref in references.items():
            rows[name] = interpolate(ref["operating_points"], target)
            if target is not None and rows[name] is None and ref["first_post_r_bias"] is not None:
                rows[name] = ref["first_post_r_bias"]
                fallback.append(name)
        return dict(target=target, rows=rows, first_crossing_fallback=fallback,
                    unreachable=[name for name, row in rows.items() if row is None])

    highest = at(common)
    a, b = (highest["rows"][name] for name in (candidate, comparator))
    moved = None
    if a and b and all(row[k] is not None for row in (a, b) for k in ("auc", "too_early", "mid_uncorrected")):
        moved = (a["auc"] > b["auc"] and a["too_early"] < b["too_early"]
                 and a["mid_uncorrected"] < b["mid_uncorrected"])
    return dict(candidate=candidate, comparator=comparator, at_0_7=at(.7), highest_common=highest,
                diagnostic=True, moved=moved)


def matched_schedules(sweeps, references):
    matched = {}
    for mode, reports in sweeps.items():
        curves = {name: [display(p) for p in report["operating_points"]] for name, report in reports.items()}
        refs = {arm: references[f"{arm} ({mode})"] for arm, _ in HEADS}
        matched[mode] = [matched_pair(candidate, comparator, curves, refs)
                         for comparator, candidate in combinations(curves, 2)]
    return matched


def n1d_selection(result):
    """Rank qualifying final extractions on the unrestricted B38e interpolation."""
    reports = result["schedules"]["unrestricted"]
    progress = result["r_progress"]["arms"]
    matched = {p["candidate"]: p["at_0_7"]["rows"][p["candidate"]]
               for p in result["matched"]["unrestricted"] if p["comparator"] == "BT"}
    candidates = {}
    for arm in N1D_CANDIDATES:
        if arm not in reports:
            continue
        report = reports[arm]
        zero = report["bias_zero"]
        metrics = {k: zero["metrics"][k] for k in ("auc", "post_r_wake", "too_early", "mid_uncorrected")}
        rate = progress[arm]["r_progress"]
        metrics.update(r_spurious=zero["r_spurious"], r_progress=rate,
                       r_progress_gain=rate - progress["N1c"]["r_progress"])
        candidates[arm] = dict(eligible=report["qualifies"], failed_gates=report["failed_gates"],
                               bias_zero=metrics, matched_post_r_0_7=matched[arm])

    def rank(arm):
        row = matched[arm]
        if row is None or row["mid_uncorrected"] is None or row["too_early"] is None:
            raise ValueError(f"Cannot compare {arm} at post-R 0.7. Widen --bias-grid.")
        return row["mid_uncorrected"], row["too_early"]

    eligible = [arm for arm, row in candidates.items() if row["eligible"]]
    selected = min(eligible, key=rank) if len(eligible) > 1 else next(iter(eligible), None)
    return dict(candidates=candidates, selected=selected)


def selection_markdown(selection):
    lines = ["## N1d selection", "",
             "Eligibility uses the unrestricted bias-zero rule. At matched post-R 0.7, lower raw mid wins, "
             "with lower too early breaking a tie.", "",
             "| Candidate | Eligible | Failed gates | Matched raw mid % | Matched too early % |",
             "|---|---|---|---:|---:|"]
    for arm, values in selection["candidates"].items():
        point = values["matched_post_r_0_7"] or {}
        failures = ", ".join(values["failed_gates"]) or "—"
        lines.append(f"| {arm} | {'yes' if values['eligible'] else 'no'} | {failures} | "
                     f"{cell(point.get('mid_uncorrected'))} | {cell(point.get('too_early'))} |")
    return [*lines, "", f"Selected arm — **{selection['selected'] or 'NONE'}**", ""]


def matched_markdown(matched):
    if not any(matched.values()):
        return ["## Matched post-R", "", "Awaiting a second native extraction.", ""]
    lines = ["## Matched post-R", "",
             "Moved (diagnostic) requires higher AUC, lower too early and lower raw mid at the highest common "
             "post-R. Frozen B35e heads are references. A labelled first crossing is outside the match.", ""]
    for mode, pairs in matched.items():
        for pair in pairs:
            moved = pair["moved"]
            status = "not reachable" if moved is None else ("yes" if moved else "no")
            lines += [f"### {mode.capitalize()} · {pair['candidate']} vs {pair['comparator']}", "",
                      f"Moved (diagnostic) — {status}", "",
                      "| Target | Model | Bias | " + " | ".join(DIAGNOSTIC_FIELDS.values()) + " |",
                      "|---|---|---:|" + "---:|" * len(DIAGNOSTIC_FIELDS)]
            for key, label in (("at_0_7", "0.7"), ("highest_common", "Highest common")):
                point = pair[key]
                for name, row in point["rows"].items():
                    model = "BT native" if name == "BT" else name
                    if name in point["first_crossing_fallback"]:
                        model += " (first post-R ≥ 0.7)"
                    bias = cell(row["bias"]) if row else "not reachable"
                    metrics = " | ".join(cell(row[k]) if row else "—" for k in DIAGNOSTIC_FIELDS)
                    lines.append(f"| {label} | {model} | {bias} | {metrics} |")
            lines.append("")
    return lines


def reopen_markdown(result):
    if "r_progress" not in result:
        return []
    report = result["r_progress"]
    lines = ["## Within-turn re-opening at bias zero", "",
             "R_spurious uses the after-close probes without a within-turn reference re-open. "
             "The ratio uses BT native at zero bias. R_progress and early re-open use held-out teacher "
             "lmath episodes at cumulative hazard ≥ 0.5. N1c trained on these problems.", "",
             "| Arm | Eligible probes | Traces | R_spurious % | × BT | R_progress | Early re-open |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, prog in report["arms"].items():
        sp = result["schedules"]["unrestricted"][arm]["bias_zero"]["r_spurious"]
        label = arm_label(arm, result["jobs"])
        lines.append(f"| {label} | {sp['n_probes']} | {sp['n_traces']} | {sp['pct']:.8g} | {cell(sp['ratio'])} "
                     f"| {prog['hits']}/{prog['n']} ({prog['r_progress']:.2%}) "
                     f"| {prog['early_hits']}/{prog['n']} ({prog['early_reopen']:.2%}) |")
    lines += ["", "Candidates require R_spurious ≤ 1% and ≤ 2× BT, plus ≥ 20 points of R_progress gain vs N1c.", ""]
    for arm in N1D_CANDIDATES:
        if arm in report["arms"]:
            gain = report["arms"][arm]["r_progress"] - report["arms"]["N1c"]["r_progress"]
            status = "PASS" if reopen.progress_gate(report["arms"], arm) else "FAIL"
            lines.append(f"- {arm_label(arm, result['jobs'])} R_progress gain {gain:+.2%} ({status})")
    return [*lines, ""]


def markdown(result):
    columns = result["columns"]
    lines = ["# B38 held-out BT rollout gates", ""]
    if "n1d_selection" in result:
        lines += selection_markdown(result["n1d_selection"])
    lines += [*reopen_markdown(result), *matched_markdown(result["matched"]), "## read rule (bias 0)", "",
             "Native columns use bias zero. Head references use the first B35e post-R crossing. "
             "Restricted gates use recorded types. Gate counts retain the B35e mid ×1.6 test. "
             "The ×1.64 estimate is diagnostic.", "",
             "| Metric | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    for key, label in {"bias": "Bias", **FIELDS}.items():
        values = [cell(c[key]) if c else "—" for c in columns.values()]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    lines += ["", "## B35e reference rows", "",
              "A_mixu trained unrestricted. The B35e ledger reported it on the restricted schedule.", "",
              "| Head and schedule | Point | Bias | " + " | ".join(FIELDS.values()) + " |",
              "|---|---|---:|" + "---:|" * len(FIELDS)]
    for label, rows in result["references"].items():
        for key, name in (("first_post_r_bias", "First post-R ≥ 0.7"), ("selected_bias", "Selected")):
            row = rows[key]
            if row is None:
                continue
            lines.append(f"| {label} | {name} | {row['bias']:+g} | " + " | ".join(cell(row[k]) for k in FIELDS) + " |")
    lines += ["", "## Read qualification at bias zero", "",
              "AUC ≥ 0.95, post-R ≥ 0.7, reopen ≤ 1%, too early ≤ 14%, raw mid ≤ 7.5%.", ""]
    if "r_progress" in result:
        lines += ["The N1d candidates use the R_spurious and R_progress gates above in place of reopen. "
                  "Their matched rows retain the B38e reopen statistic for comparison.", ""]
    for arm, mode in registered_arms(result["jobs"]):
        report = result["schedules"][mode].get(arm)
        status = ("QUALIFIES" if report["qualifies"] else "DOES NOT QUALIFY") if report else "Awaiting extraction"
        lines.append(f"- {arm_label(arm, result['jobs'])} {status}")
    for mode, reports in result["schedules"].items():
        for arm, report in reports.items():
            lines += ["", f"## {arm_label(arm, result['jobs'])} {mode}", "", "First post-R ≥ 0.7 at bias "
                      + cell(report["first_post_r_bias"]) + ".",
                      "", "| Bias | " + " | ".join(FIELDS.values()) + " |", "|---:|" + "---:|" * len(FIELDS)]
            for p in report["operating_points"]:
                row = display(p)
                lines.append(f"| {p['bias']:+g} | " + " | ".join(cell(row[k]) for k in FIELDS) + " |")
    return "\n".join(lines) + "\n"


def score_schedules(args, features, jobs, *, native_dirs=None):
    data, logits, _ = joint.score_logits(args, features, jobs, references={}, native=True, native_dirs=native_dirs,
                                         position_manifest=args.run / "positions.jsonl.gz")
    cohorts, items, types = check.query_cohorts(args.run, data)
    keep, rollout, recorded = cohorts["rollout"]
    schedules = {mode: {} for mode in check.MODES}
    grid = getattr(args, "bias_grid", BIAS_GRID)
    candidates = jobs.keys() & N1D_CANDIDATES
    probes = reopen.spurious_mask(args, rollout) if candidates and native_dirs is None else None
    for arm in jobs:
        z = logits[arm][keep]
        for mode, query in (("unrestricted", None), ("restricted", recorded)):
            report = sweep(rollout, z, items["rollout"], query, grid)
            schedules[mode][arm] = report
            if probes is not None and arm in reopen.ARMS:
                # After-reply probes are query points on both schedules.
                bt = logits["BT"][keep]
                for point in report["operating_points"]:
                    sp = reopen.spurious_metrics(rollout, probes, z + point["bias"], bt, items["rollout"])
                    point["r_spurious"] = sp
                    if arm in candidates:
                        del point["gates"]["reopen_pct"]
                        point["gates"]["r_spurious"] = reopen.spurious_gate(sp)
                        point["passed"] = all(point["gates"].values())
    return schedules, types


def gates(args):
    features = arrival.Features(args)
    suffix = joint.b38_suffix()
    jobs = {}
    candidates = {}
    for arm in N1D_CANDIDATES:
        job = joint.completed_extraction(args, features.job, arm, native=True)
        if job is not None:
            candidates[arm] = job
    groups = (("BT",), ("N1c",), ("N2c",)) if candidates else (("BT",), N1_ARMS, N2_ARMS)
    for alternatives in groups:
        for arm in alternatives:
            job = joint.completed_extraction(args, features.job, arm, native=True)
            if suffix and candidates and arm == "N1c" and job is None:
                # The historical N1c comparator may only have a final checkpoint.
                job = joint.completed_extraction(args, features.job, arm, native=True, final=True)
            if job is not None:
                jobs[arm] = job
                break
    progress = None
    if candidates:
        if not {"BT", "N1c"} <= jobs.keys():
            raise ValueError("N1d gates require completed BT and N1c extractions")
        jobs.update(candidates)
        progress = reopen.heldout_results(args.out, jobs)
    if not jobs or (suffix and not any("checkpoint_step" in j for j in jobs.values())):
        raise ValueError("No complete native extraction")
    schedules, types = score_schedules(args, features, jobs)
    if progress:
        for arm in candidates:
            passed = reopen.progress_gate(progress["arms"], arm)
            for reports in schedules.values():
                report = reports[arm]
                zero = report["bias_zero"]
                failed = failed_read_gates(zero["metrics"], spurious=zero["r_spurious"])
                report["read_rule_passed"] = not failed
                if not passed:
                    failed.append("r_progress")
                report.update(qualifies=not failed, failed_gates=failed)
    digest = features.job["manifest_sha256"]
    references = frozen_references(args.timing, digest)
    labels = {"N1m": "N1m (decision CE masked)", "N2m": "N2m (decision CE masked)",
              "N1c": "N1c (cap 0.5)", "N2c": "N2c (cap 0.5)"}
    columns = {}
    for arm, mode in (("BT", "unrestricted"), ("BT", "restricted"), *registered_arms(jobs), *HEADS):
        label = labels.get(arm, f"{arm} ({mode})")
        if "checkpoint_step" in jobs.get(arm, {}):
            label = arm_label(arm, jobs)
        columns[label] = None
        if arm in jobs:
            columns[label] = display(schedules[mode][arm]["bias_zero"])
        elif label in references:
            columns[label] = references[label]["first_post_r_bias"]
    labelled = {mode: {arm_label(arm, jobs): report for arm, report in reports.items()}
                for mode, reports in schedules.items()}
    result = dict(manifest_sha256=digest, jobs=jobs, thresholds=arrival.GATES, position_types=types,
                  schedules=schedules, columns=columns, references=references,
                  matched=matched_schedules(labelled, references))
    if progress:
        result["r_progress"] = progress
        result["n1d_thresholds"] = dict(auc=.95, post_r_wake=.7, too_early=14., mid_uncorrected=7.5,
                                        r_spurious_pct=1., r_spurious_ratio=2., r_progress_gain=.2)
        if not suffix:
            result["n1d_selection"] = n1d_selection(result)
    text = markdown(result)
    h0.save_json(args.out / f"b38gates{suffix}.json", result)
    (args.out / f"b38gates{suffix}.md").write_text(text)
    print(text)


def diagnostic_schedule(candidate, bt):
    points = [dict(BT=display(baseline), candidate=display(arm))
              for baseline, arm in zip(bt["operating_points"], candidate["operating_points"], strict=True)]
    zero = next(p for p in points if p["candidate"]["bias"] == 0)
    row, baseline = zero["candidate"], zero["BT"]
    delta = {k: row[k] - baseline[k] if row[k] is not None and baseline[k] is not None else None
             for k in DIAGNOSTIC_FIELDS}
    return dict(operating_points=points, bias_zero=dict(zero, delta=delta))


def diagnostic_markdown(result):
    arm = result["arm"]
    lines = [f"# {arm} step {result['stopped_step']} — {result['label']}", "",
             *matched_markdown(result["matched"]), "## read rule (bias 0)", "",
             "| Metric | " + " | ".join(f"BT {mode} | {arm} {mode} | Δ {mode}" for mode in result["schedules"])
             + " |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, label in DIAGNOSTIC_FIELDS.items():
        values = [cell(report["bias_zero"][key][k]) for report in result["schedules"].values()
                  for key in ("BT", "candidate", "delta")]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    for mode, report in result["schedules"].items():
        lines += ["", f"## {mode} sweep", "", "| Bias | Row | " + " | ".join(DIAGNOSTIC_FIELDS.values()) + " |",
                  "|---:|---|" + "---:|" * len(DIAGNOSTIC_FIELDS)]
        for point in report["operating_points"]:
            for key, label in (("BT", "BT"), ("candidate", arm)):
                values = " | ".join(cell(point[key][k]) for k in DIAGNOSTIC_FIELDS)
                lines.append(f"| {point[key]['bias']:+g} | {label} | {values} |")
    return "\n".join(lines) + "\n"


def diagnostic_gates(args, directory):
    directory = joint.diagnostic_directory(args, directory)
    out = joint.diagnostic_directory(args, directory.parent)
    features = arrival.Features(args)
    receipt = h0.read_json(directory / "extraction.json")
    arm = receipt["native"]
    if arm not in QUERIES:
        raise ValueError("Expected a stopped native training arm")
    job = joint.stopped_job(args, features.job, arm)
    if (any(receipt.get(k) != v for k, v in job.items())
            or any(h0.read_json(directory / f"{name}.json") != job for name in ("manifest", "complete"))):
        raise ValueError("Stopped extraction differs from the diagnostic checkpoint")
    bt = joint.completed_extraction(args, features.job, "BT", native=True)
    if bt is None:
        raise ValueError("Diagnostic gates require completed native BT extraction")
    jobs = {"BT": bt, arm: job}
    sweeps, types = score_schedules(args, features, jobs, native_dirs={arm: directory})
    primary = QUERIES[arm]
    sweeps = {mode: sweeps[mode] for mode in sorted(sweeps, key=lambda mode: mode != primary)}
    schedules = {mode: diagnostic_schedule(reports[arm], reports["BT"]) for mode, reports in sweeps.items()}
    references = frozen_references(args.timing, features.job["manifest_sha256"])
    result = dict(diagnostic=True, label=joint.DIAGNOSTIC_LABEL, arm=arm, stopped_step=job["stopped_step"],
                  jobs=jobs, position_types=types, primary_schedule=primary, schedules=schedules,
                  matched=matched_schedules(sweeps, references), references=references)
    text = diagnostic_markdown(result)
    if any((out / name).is_symlink() for name in ("diag_gates_matched.md", "diag_gates_matched.json.tmp")):
        raise ValueError("Unexpected symlink in diagnostic report output")
    h0.save_json(out / "diag_gates_matched.json", result)
    (out / "diag_gates_matched.md").write_text(text)
    print(text)


def trajectory_comparison(original, repeat):
    """Compare like steps at bias zero and a fixed post-R, never at two different maxima."""
    def values(row, arm, mode):
        pair = row["schedules"].get(mode)
        zero = pair["bias_zero"][arm] if pair else {}
        matched = (pair["at_0_7"]["rows"][arm] or {}) if pair else {}
        return dict(heldout_ce_content=row["heldout_ce_content"], heldout_ce_decision=row["heldout_ce_decision"],
                    heldout_ce_total=row["heldout_ce_total"], auc=zero.get("auc"), post_r_wake=zero.get("post_r_wake"),
                    too_early=zero.get("too_early"), mid_uncorrected=zero.get("mid_uncorrected"),
                    matched_bias=matched.get("bias"), matched_too_early=matched.get("too_early"),
                    matched_mid_uncorrected=matched.get("mid_uncorrected"))

    left, right = ({r["step"]: r for r in run["steps"]} for run in (original, repeat))
    comparison = {}
    for mode in repeat["schedules"]:
        rows = []
        for step in sorted(left.keys() & right.keys()):
            a, b = values(left[step], "N1d", mode), values(right[step], "N1d160", mode)
            delta = {k: b[k] - a[k] if a[k] is not None and b[k] is not None else None for k in a}
            rows.append(dict(step=step, N1d=a, N1d160=b, delta=delta))
        comparison[mode] = rows
    return comparison


def trajectory_markdown(result):
    arm, stop = result["arm"], result["first_stopped_step"]
    lines = [f"# {arm} training trajectory — {joint.DIAGNOSTIC_LABEL}", "",
             "First CE guard trip — " + (f"step {stop}" if stop is not None else "none"), ""]
    check_zero = result["step_zero_check"]
    if check_zero:
        verdict = "match" if check_zero["matched"] else "MISMATCH"
        lines += [f"Step 0 vs BT — {verdict}. Max absolute logit difference {cell(check_zero['max_abs_diff'])}, "
                  f"unrestricted AUC difference {cell(check_zero['auc_diff'])}. " + check_zero.get("error", ""), ""]
    else:
        lines += ["Step 0 comparison unavailable.", ""]
    lines += ["Each gate cell lists bias, AUC, too early % and raw mid %. "
              f"The first line is {arm} and the second is BT. Bias zero also shows post-R first. "
              "CE columns use target classes. The guard compares the guarded CE to 1.03 × reference.", ""]
    for mode in result["schedules"]:
        lines += [f"## {mode.capitalize()}", "",
                  "| Step | Content | Decision | Total | Guarded | Reference | Post-R 0.7 | Highest common post-R | "
                  "At highest common | Read rule (bias 0) |",
                  "|---:|---:|---:|---:|---:|---:|---|---:|---|---|"]
        for row in result["steps"]:
            ce = " | ".join(cell(row[k]) for k in ("heldout_ce_content", "heldout_ce_decision", "heldout_ce_total",
                                                  "heldout_ce", "guard_reference_ce"))
            prefix = f"| {row['step']} | {ce} |"
            if mode not in row["schedules"]:
                lines.append(f"{prefix} skipped (low disk) | — | — | — |")
                continue
            pair = row["schedules"][mode]

            def values(rows, zero=False):
                keys = ("bias", "auc", "too_early", "mid_uncorrected")
                if zero:
                    keys = ("post_r_wake", *keys)
                return "<br>".join(" / ".join(cell(rows[name][k]) for k in keys) if rows[name] else "not reachable"
                                   for name in (arm, "BT"))

            highest = pair["highest_common"]
            lines.append(f"{prefix} {values(pair['at_0_7']['rows'])} | {cell(highest['target'])} | "
                         f"{values(highest['rows'])} | {values(pair['bias_zero'], True)} |")
        lines.append("")
    if "comparison" in result:
        lines += ["## Run-to-run variation at shared steps", "",
                  "Δ is N1d160 minus N1d. The first four gate metrics use bias zero. Matched values use post-R 0.7. "
                  "Missing values indicate skipped snapshots or unreachable targets. These rows are diagnostic.", ""]
        for mode, rows in result["comparison"].items():
            lines += [f"### {mode.capitalize()}", "",
                      "| Step | Run | Content CE | Decision CE | Total CE | AUC | Post-R | Too early % | Raw mid % | "
                      "Matched bias | Matched too early % | Matched raw mid % |",
                      "|---:|---|" + "---:|" * 10]
            for row in rows:
                for name in (*N1D_CANDIDATES, "delta"):
                    cells = " | ".join(cell(v) for v in row[name].values())
                    lines.append(f"| {row['step']} | {'Δ' if name == 'delta' else name} | {cells} |")
            lines.append("")
    return "\n".join(lines)


def trajectory_result(args, arm):
    """Join all steps in one pass over the frozen cohort and sweep BT only once."""
    from analysis.exp02.rl_eot_calibration import rows
    from smodel.joint_head_trajectory import trajectory_job

    root = args.out / arm
    out = root / "trajectory"
    log = list(rows(root / "train_log.jsonl"))
    stop = next((r["step"] for r in log if r.get("stopped_ce")), None)
    records = {r["step"]: r for r in log if "heldout_ce_content" in r}
    if not records:
        raise ValueError(f"No trajectory CE checks for {arm}")
    directories = {int(p.parent.name[4:]): p for p in out.glob("step*/native_feats")}
    if directories.keys() - records.keys():
        raise ValueError("Native trajectory has steps without logged CE")
    modes = sorted(check.MODES, key=lambda mode: mode != QUERIES[arm])
    if directories:
        features = arrival.Features(args)
        bt = joint.completed_extraction(args, features.job, "BT", native=True)
        if bt is None:
            raise ValueError("Trajectory gates require complete native BT extraction")
        jobs, paths = {"BT": bt}, {}
        for step, directory in sorted(directories.items()):
            job = trajectory_job(features.job, arm, step)
            if any(h0.read_json(directory / f"{name}.json") != job for name in ("manifest", "complete")):
                raise ValueError(f"Incompatible {arm} trajectory extraction at step {step}")
            jobs[directory.parent.name] = job
            paths[directory.parent.name] = directory
        sweeps, _ = score_schedules(args, features, jobs, native_dirs=paths)

    steps = []
    for step, record in sorted(records.items()):
        row = {k: v for k, v in record.items() if k.startswith(("heldout_ce", "trajectory_", "guard_reference_ce"))}
        row.update(step=step, stopped_ce=record.get("stopped_ce", False), schedules={})
        if step in directories:
            key = directories[step].parent.name
            for mode in modes:
                reports = {"BT": sweeps[mode]["BT"], arm: sweeps[mode][key]}
                curves = {k: [display(p) for p in report["operating_points"]] for k, report in reports.items()}
                pair = matched_pair(arm, "BT", curves, {})
                pair["bias_zero"] = {k: display(report["bias_zero"]) for k, report in reports.items()}
                row["schedules"][mode] = pair
        elif record.get("trajectory_features") != "skipped_low_disk":
            raise ValueError(f"Missing trajectory features at step {step}")
        steps.append(row)
    check_path = out / "step000/check.json"
    return dict(arm=arm, diagnostic=True, first_stopped_step=stop, schedules=modes, steps=steps,
                step_zero_check=h0.read_json(check_path) if check_path.exists() else None)


def trajectory_gates(args, arm):
    result = trajectory_result(args, arm)
    out = args.out / arm / "trajectory"
    if arm == "N1d160":
        prior = args.out / "N1d/trajectory/trajectory.json"
        if prior.is_file() and getattr(args, "bias_grid", BIAS_GRID) == BIAS_GRID:
            original = h0.read_json(prior)
        else:
            # Use the same custom grid for both draws without rewriting N1d.
            original = trajectory_result(args, "N1d")
        result["comparison"] = trajectory_comparison(original, result)
    text = trajectory_markdown(result)
    out.mkdir(exist_ok=True)
    h0.save_json(out / "trajectory.json", result)
    (out / "trajectory.md").write_text(text)
    print(text)
