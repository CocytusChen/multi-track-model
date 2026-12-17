"""Fresh-engine reads, immutable item/key pairing, and four preregistered looks."""
import copy
import json
import random
import time

from . import rl_gate, rl_native as rl, rl_native_monitor as monitor, rl_native_null_seeds as seeds
from . import rl_v2_data as data, rl_v2_reward as reward, rl_v2_stats as stats

PARITY_RULE = "20261213"
# Build-3 pre-registration Amendment 4 (15 Dec): candidate reads take no gradient, so parity is report-only there,
# with hard stops for a real engine or head fault. Never for RL: RL keeps PARITY_RULE and the gate tolerances.
READ_PARITY_RULE = "20261215_read"
READ_HARD = dict(mean=0.002, max=0.5)        # split head
LENGTH_RULE = "20261213"
LOOKS = (5, 10, 15, 20)
WAITS = ("explicit_wait", "explicit_wait_after_reply")
REPEATED = ("after_reply", *WAITS)
LIMITS = dict.fromkeys(REPEATED, 4.2) | dict(too_early=2., mid_sentence=1.5)


def schedule(panel, waits, args):
    timing = [s for s in panel if "B" not in s["streams"]]
    if len(timing) != 1159 or len(waits) != 100:
        raise ValueError("Unexpected monitor size")
    # Keep original non-B indices. Reserve slots above them for the additional waits.
    null_plan = seeds.schedule(panel, args)
    plan = {"after_reply": {s["id"]: null_plan[s["id"]] for s in seeds.select_specs(panel, "after_reply")}}
    for offset, (key, specs) in enumerate(zip(WAITS, (waits, map(data.after_wait, waits)), strict=True)):
        plan[key] = {
            s["id"]: [dict(seed=seed, content_seed=400160 + j, slot=i, content_slot=i)
                      for j, seed in enumerate(seeds.SEEDS)]
            for i, s in enumerate(specs, len(timing) + offset * len(waits))}
    plan["timing_0"] = {s["id"]: [dict(seed=500160, content_seed=600160, slot=i, content_slot=i)]
                        for i, s in enumerate(timing)}
    return plan


def read(sampler, specs, plan, *, full=True):
    """Use the existing explicit split/content key protocol, with no decoder changes."""
    wrapped = seeds.SeededDraw(sampler.engine, plan)
    reader = rl.Sampler(sampler.args, wrapped, sampler.tok, sampler.weights)
    k = len(next(iter(plan.values())))
    batch = sampler.args.eval_batch // k
    items, episodes = {}, []
    ordered = [specs[sid] for sid in plan]
    for start in range(0, len(plan), batch):
        chunk = ordered[start:start + batch]
        rows = reader.draw(chunk, "null_seeds", plan[chunk[0]["id"]][0]["seed"], n=k)
        for j, row in enumerate(rows):
            sid = row["spec"]["id"]
            record = reward.score(row, sampler.tok, sampler.args.wait_ack_exempt)
            outcome = monitor.outcomes(row)
            if k == 1 and full:
                episodes.append(monitor.episode(row, sampler.parser, sampler.tok))
            elif k > 1 and record is None:
                raise ValueError("Missing monitored null")
            items.setdefault(sid, []).append(dict(keys=seeds.keys(plan[sid][j % k]),
                too_early=outcome["too_early"], mid_sentence=outcome["mid_sentence"],
                v1=record and record["v1"], v2=record and record["v2"],
                v2_strict=record and record["v2_strict"], v2_exempt=record and record["v2_exempt"],
                exposed=bool(record and record["windows"])))
    return items, episodes


def metric(draws, key, field="v2"):
    if key in REPEATED:
        return {sid: [x[field] for x in group] for sid, group in draws[key].items()}
    return {sid: [group[0][key]] for sid, group in draws["timing_0"].items()}


def validate(draws, plan):
    if draws.keys() != plan.keys():
        raise ValueError("Mismatched reads")
    for group, items in draws.items():
        keys = {sid: [x["keys"] for x in v] for sid, v in items.items()}
        if keys != {sid: list(map(seeds.keys, v)) for sid, v in plan[group].items()}:
            raise ValueError("Mismatched split or content keys")


def registration(draws, baseline, wait_ack_exempt):
    metrics = {}
    for key, fixed in LIMITS.items():
        m = stats.planning(metric(draws, key), len(LOOKS))
        limit = max(fixed, m["bonferroni_mde_pp"]) if key in REPEATED else fixed
        metrics[key] = dict(m, limit_pp=limit)
    reading = "exempt" if wait_ack_exempt else "strict"
    return dict(baseline_sha=rl.data.digest(baseline), looks={str(i): metrics for i in LOOKS},
                reward_reading=reading, stop_reading=reading, immediate_steps=reward.IMMEDIATE,
                independent_draws=True, L=reward.L, detector_sha256=reward.SHA, bootstrap_draws=10000, seed=160)


def registered_baseline(out, plan, wait_ack_exempt):
    baseline = out / "monitor_0/draws.json"
    limits = json.loads((out / "prereg_limits.json").read_bytes())
    if limits["baseline_sha"] != rl.data.digest(baseline):
        raise ValueError("Changed baseline")
    base = json.loads(baseline.read_bytes())
    validate(base, plan)
    if limits != registration(base, baseline, wait_ack_exempt):
        raise ValueError("Changed preregistered limits")
    return base, limits


def evaluate(out, step, draws, plan, wait_ack_exempt=False):
    # Fresh loads are not bit-reproducible (19/62 identical in repro.json).
    # Pair by item and key but budget independent noise on the two reads.
    validate(draws, plan)
    active = "v2_exempt" if wait_ack_exempt else "v2_strict"
    for key in WAITS:
        if metric(draws, key) != metric(draws, key, active):
            raise ValueError("Inconsistent active wait reading")
    path = out / f"monitor_{step}/draws.json"
    baseline = out / "monitor_0/draws.json"
    prereg = out / "prereg_limits.json"
    if path.exists() or (step == 0 and prereg.exists()):
        raise FileExistsError("Refusing to overwrite paired reads")
    rl.write(path, draws)
    if step == 0:
        preregistration = registration(draws, baseline, wait_ack_exempt)
        rl.write(prereg, preregistration)
        limits = preregistration["looks"]
        return dict(limits=limits, failed=[])
    base, limits = registered_baseline(out, plan, wait_ack_exempt)
    results = {}
    for key, m in limits["looks"][str(step)].items():
        results[key] = stats.compare(metric(base, key), metric(draws, key), m)
        if key in WAITS:
            for field in ("v2_strict", "v2_exempt"):
                report = results[key] if field == active else stats.paired_read(
                    metric(base, key, field), metric(draws, key, field), m)
                results[key][field] = {k: report[k] for k in ("baseline", "current", "delta_pp", "ci95_pp")}
    return dict(metrics=results, failed=[k for k, r in results.items() if r["failed"]])


def look(run):
    run.engine.close()
    phase = copy.copy(run.args)
    phase.out = run.out / f"monitor_{run.step}"
    phase.out.mkdir()
    engine = rl.Engine(phase)
    try:
        reader = rl.Sampler(phase, engine, run.tok, run.weights)
        return measure(run, reader)
    finally:
        engine.close()


def amended_failures(stats, deltas, limits):
    """Rule 20261213: every tolerance except max, plus max > 3 and >= 2 deltas > 1.4 (adds n_gt_1p4 to stats)."""
    original = rl_gate.violations(stats, limits)
    failures = [key for key in original if not key.endswith(".max")]
    for term in rl_gate.TERMS:
        count = sum(abs(v) > 1.4 for row in deltas for v in row[term])
        stats[term]["n_gt_1p4"] = count
        if stats[term]["max"] > 3.0:
            failures.append(f"{term}.max_gt_3")
        if count >= 2:
            failures.append(f"{term}.n_gt_1p4")
    return original, failures


def p_r_difference(rows, deltas):
    """|p_trainer - p_sampler| of the sampled decision at each listening step (= |delta p([r])|, binary split)."""
    import math
    diffs = []
    for row, d in zip(rows, deltas, strict=True):
        sampled = [terms[0] for terms in row["policy_terms"] if terms[0] is not None]
        if len(sampled) != len(d["split"]):
            raise ValueError("Split deltas do not align with the sampled decisions")
        diffs += [abs(math.exp(w + x) - math.exp(w)) for w, x in zip(sampled, d["split"])]
    return dict(n=len(diffs), mean=sum(diffs) / len(diffs), max=max(diffs))


def check_parity(rows, model, tok, device, limits, rule=None):
    if rule is None:
        return monitor.parity(rows, model, tok, device, limits)
    if rule not in (PARITY_RULE, READ_PARITY_RULE):
        raise ValueError("Unknown parity amendment")
    # Keep the frozen monitor's input checks. The amendment needs the deltas
    # before reduction, so reuse the same forward and measure exactly once.
    if len(rows) != 8 or any(not r.get("exact_r") or r["content_draw"] != "full" for r in rows):
        raise ValueError("Expected eight fresh exact/full rollouts")
    c3 = monitor.c3_stats(rows)
    if c3["mean"] is None:
        raise ValueError("Missing parity top-20 membership")
    deltas = rl_gate.recompute(rows, model, tok, device)
    stats = rl_gate.measure(deltas)
    original, failures = amended_failures(stats, deltas, limits)
    if rule == PARITY_RULE:
        return dict(stats=stats, c3=c3, failures=failures, amended=True, rule=rule,
                    original_failures=original, amended_failures=failures)
    hard = [f"split.{key}_gt_{bar}" for key, bar in READ_HARD.items() if stats["split"][key] > bar]
    hard += [key for key in failures if key.startswith("content.")]
    return dict(stats=stats, c3=c3, failures=hard, amended=True, rule=rule, read_hard=READ_HARD,
                original_failures=original, amended_failures=failures, p_r=p_r_difference(rows, deltas))


def full_stops(run, summary):
    a = run.args
    reasons = monitor.stops(summary, run.base, a, run.previous_gap, run.previous_delta)
    if not hasattr(a, "length_amend"):
        return reasons

    import numpy as np
    from analysis.exp02 import rl_p95_bootstrap as p95

    paths = [run.out / f"monitor_{step}/episodes.jsonl" for step in (0, run.step)]
    tasks, values = p95.pair(*(p95.lines(path) for path in paths))
    points = np.array([p95.p95(items) for items in values])
    keys = ["p95_" + k for k in p95.METRICS]
    if not np.array_equal(points, [[record[k] for k in keys] for record in (run.base, summary)]):
        raise ValueError("Monitor p95 differs from episodes")
    draws, seed = 10000, int(LENGTH_RULE)
    primary = p95.bootstrap(tasks, values, points, True, np.random.default_rng(seed), draws)
    # A fresh step-zero summary also goes into weights_only resume files.
    # Convert NumPy scalars to the same plain numbers that the monitor logs.
    primary = json.loads(json.dumps(primary, allow_nan=False))
    summary["original_length_reasons"] = [r for r in reasons if r in keys]
    summary["length_amend"] = dict(rule=a.length_amend, draws=draws, seed=seed,
                                   stratified_by="task", primary=primary)
    amended = [r for r in reasons if r not in keys]
    amended.extend("p95_" + k for k in p95.METRICS if primary[k]["lower95"] > 0)
    if summary["p95_seconds"] > 1.10 * run.base["p95_seconds"]:
        amended.append("p95_seconds_cap")
    return amended


def measure(run, reader):
    """Only the three full looks run parity, B, greedy, judge and selection."""
    a, step = reader.args, run.step
    full = step in rl.FULL
    elapsed = {}
    if full:
        start = time.monotonic()
        seed = a.seed + 200000 + step
        fresh = random.Random(seed).sample(run.buckets["timing"], 8)
        parity = check_parity(reader.draw(fresh, "parity", seed), run.policy, run.tok, run.device,
                              run.limits, getattr(a, "parity_amend", None))
        if parity["failures"]:
            run.log("parity_failure", parity=parity)
            return ["parity " + k for k in parity["failures"]]
        b = [s for s in run.panel if "B" in s["streams"]]
        items = list(reader.sample(b, "judge"))
        questions = [r.pop("judge") for r in items]
        greedy = list(reader.sample(run.greedy, "greedy"))
        if step == 0:
            run.baseline_greedy = greedy
        summary = monitor.greedy_stats(greedy, run.baseline_greedy)
        elapsed["common"] = time.monotonic() - start
    specs = {s["id"]: s for s in run.panel + run.waits}
    draws = {}
    for key, group in run.plan.items():
        start = time.monotonic()
        draws[key], episodes = read(reader, specs, group, full=full)
        elapsed[key] = time.monotonic() - start
        if full and key == "timing_0":
            items.extend(episodes)
    paired = evaluate(run.out, step, draws, run.plan, a.wait_ack_exempt)
    rl.write(a.out / "paired.json", paired)
    exposure = {}
    for key in REPEATED:
        group = [x for item in draws[key].values() for x in item]
        fields = ("v1", "v2", "v2_strict", "v2_exempt", "exposed")
        exposure[key] = dict(n=len(group), **{k: sum(x[k] for x in group) for k in fields})
    shared = dict(paired_stop=paired, exposure=exposure, elapsed_s=elapsed, wait_ack_exempt=a.wait_ack_exempt)
    if not full:
        run.log("monitor", **shared, stops=paired["failed"])
        return paired["failed"]

    summary.update(monitor.summarize(items))
    if step == 0:
        run.baseline_items = items
    summary["paired"] = monitor.repetition(items, run.baseline_items)
    for name, rows in (("episodes", items), ("greedy", greedy), ("questions", questions)):
        with (a.out / (name + ".jsonl")).open("x") as f:
            for r in rows:
                print(json.dumps(r), file=f)
    startup = reader.engine.startup_s
    start = time.monotonic()
    report = rl.judge.analyze(questions, reader.engine.evaluate(a.out))
    elapsed["judge"] = time.monotonic() - start
    # Keep one cold engine load even in the two paired-only projections.
    summary.update(parity=parity, gap=report["disagreement"], judge=report, **shared,
                   full_only_s=elapsed["common"] - startup + elapsed["judge"])
    if step == 0:
        run.base = summary
    reasons = full_stops(run, summary) + paired["failed"]
    run.previous_delta, run.previous_gap = summary["greedy_delta_pp"], summary["gap"]
    run.log("monitor", **summary, stops=reasons)
    if step:
        run.candidates.append(monitor.candidate(step, summary, a))
        rl.write(run.out / "selection.json", monitor.selection(run.candidates))
    return reasons
