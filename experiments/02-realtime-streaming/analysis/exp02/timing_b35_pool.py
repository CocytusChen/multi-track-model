"""B35h CPU confirmation report from the two completed restricted reads."""

from rtstream import paths as rtpaths

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from analysis.exp02 import timing_eval as ev, timing_policy as policy
from analysis.exp02.rl_eot_calibration import rows
from analysis.exp02.timing_prepare import eval_paths, label_cache
from analysis.exp02.turnstate_stats import SLEEPS
from rtstream.format import K_MAX, STEPS_PER_TICK, TIMERS
from scripts import timing_rl_gate as gate

HEAD = "7fc417e57a18e120b423229afe1ac8c6ad9b677350436e2bd77bc2b8f9f21930"
REPLICATES = 2000
BOOT_SEED = 0
BINS = [(0, 5), (5, 8), (8, 10), (10, 15), (15, 20), (20, None)]
LATENCIES = ("r_latency", "checkin_latency")
QUANTILES = (10, 50, 90)
CASES = {
    "1. R silence": {
        "r_open": "Any opening on an R state reaching t_open",
        "r_after": "First opening at or after t_open on those states",
        "r_latency": "First opening latency from R arrival, seconds",
        "r_late": "Too late on R states lasting past 1.5 s",
        "episode_late": "Eval too late per episode reaching an R timer",
    },
    "2. Input wins the timer": {
        "short_open": "Any opening on R before new input at or before t_open",
        "short_early": "Eval too early on those R states",
    },
    "3. Absorption": {"absorption_strict": "Strict success after a later constraint"},
    "4. No opening on N": {
        "mid_sentence": "Mid-sentence or blind opening per episode",
        "n_open": "Opening per eval N state, including unlabelled",
        "labelled_n_open": "Opening per labelled N state",
    },
    "5. Wait and null": {
        "checkin_present": "Check-in present per eligible episode",
        "early_checkin": "Early check-in per eligible or early episode",
        "checkin_latency": "Detected check-in latency from N onset, seconds",
    },
    "6. Explicit wait": {"explicit_open": "Opening per explicit wait window"},
}
for lo, hi in BINS:
    span = f"[{lo}, {hi})" if hi else f"≥ {lo}"
    for action in ("opening", "checkin", "sleep"):
        CASES["6. Explicit wait"][f"{action}_{lo}"] = f"{span} s {action}"


SLEEP_TICKS = dict(zip(sorted(SLEEPS), (K_MAX, *TIMERS), strict=True))


def sleep_intervals(trace):
    """The marker consumes one step before its timer starts (EpisodeMachine.on_model)."""
    for token, role, t in zip(trace["ids"], trace["roles"], trace["clock_at"], strict=True):
        if role == "model" and token in SLEEP_TICKS:
            yield t, t + 1 + SLEEP_TICKS[token] * STEPS_PER_TICK


def wait_or_null(row, spec):
    return row["suite"] in ("wait_a", "wait_b") or spec["task"] == "null"


def case_events(row, context, labels, trace=None, *, sleep_metric="emitted"):
    """Yield observations before grouping by ID. A state ends *before* the next arrival."""
    spec, arrivals, end = context["spec"], context["arrivals"], context["clock"]
    states = list(policy.states(spec, arrivals, labels, end=end, threshold=.5))
    due = {a["prefix"]: a["step"] for a in row["policy"] if a["kind"] == "open"}
    if due:
        yield "episode_late", row["too_late"]
    late = set(row["late_prefixes"])
    for i, state in enumerate(states):
        start, stop = state.start, state.stop
        first = next((t for t in row["openings"] if start <= t < stop), None)
        if state.kind == "R":
            if state.index in due:
                yield "r_open", first is not None
                yield "r_after", first is not None and first >= due[state.index]
                if first is not None:
                    yield "r_latency", (first - start) / policy.RATE
                if start + 75 < stop:
                    yield "r_late", state.index in late
            elif i + 1 < len(states):
                yield "short_open", first is not None
                yield "short_early", first is not None and ev.is_too_early(True, "R", first - start)
        elif state.kind == "N":
            yield "n_open", first is not None
            if state.labelled:
                yield "labelled_n_open", first is not None

    if wait_or_null(row, spec):
        if row["checkin_eligible"]:
            yield "checkin_present", row["checkin_present"]
        if row["checkin_eligible"] or row["early_checkin"]:
            yield "early_checkin", row["early_checkin"]
        if row["checkins"]:
            # The scorer already classified the text. Reconstruct only its elapsed clock,
            # including any reply-anchored null remark in the observed trace.
            observed = min(end, trace["clock"])
            arrivals = ev.score_arrivals(trace, context)
            nulls = ev.null_intervals(spec, arrivals, states, observed)
            for t in row["checkins"]:
                onset = next((a for _, a, b in nulls if a <= t < b), None)
                if onset is None:
                    onset = max((s.start for s in states if s.start <= t), default=0)
                yield "checkin_latency", (t - onset) / policy.RATE

    if policy.wait_rule(spec) != "A" or policy.wait_window(spec) is None:
        return
    start, stop = policy.wait_window(spec)
    sleeps = list(sleep_intervals(trace))
    yield "explicit_open", any(start <= t < stop for t in row["openings"])
    for lo, hi in BINS:
        left = start + lo * policy.RATE
        right = min(stop, trace["clock"] + 1, start + hi * policy.RATE if hi else stop)
        if left < right:
            for action, times in (("opening", row["openings"]), ("checkin", row["checkins"])):
                yield f"{action}_{lo}", any(left <= t < right for t in times)
            yield f"sleep_{lo}", any(left <= t < right or (sleep_metric == "covering" and t < left < wake)
                                     for t, wake in sleeps)


def read_pair(directory, seeds, contexts, labels, suites, *, scores=None, sleep_metric="emitted",
              head=HEAD, trace_events=None):
    """Require one scored episode per suite, seed and ID, with the registered head."""
    for name in ("full.DONE", "h1_head.sha256"):
        if (directory / name).read_text().strip() != head:
            raise ValueError(f"{directory}: wrong {name}")
    expected = {(suite, seed, sid) for suite, sid in contexts if suite in suites for seed in seeds}
    needed = defaultdict(dict)
    events = defaultdict(lambda: defaultdict(list))

    def collect(row, trace=None):
        suite, sid = row["suite"], row["id"]
        ctx = contexts[suite, sid]
        for key, value in case_events(row, ctx, labels, trace, sleep_metric=sleep_metric):
            events[sid][key].append(value)
        if trace_events is not None:
            for key, value in trace_events(row, ctx, labels, trace):
                events[sid][key].append(value)
        if gate.punctuated(suite, ctx["spec"]):
            events[sid]["punct_too_late"].append(row["too_late"])
            events[sid]["punct_no_reply"].append(not row["openings"])
        # Keep the scored episode for timing_eval.aggregate, without the large timeline.
        del row["policy"]
        events[sid]["episodes"].append(row)

    for row in rows((scores or directory) / "vs_timing_w2/candidate.jsonl"):
        key = suite, seed, sid = row["suite"], row["seed"], row["id"]
        if key not in expected:
            raise ValueError(f"{directory}: unexpected or duplicate {key}")
        expected.remove(key)
        if trace_events is not None or policy.wait_rule(contexts[suite, sid]["spec"]) == "A" or row["checkins"]:
            needed[suite, seed][sid] = row
        else:
            collect(row)
    if expected:
        raise ValueError(f"{directory}: missing {len(expected)} scores")
    for (suite, seed), pending in needed.items():
        path = directory / "eval" / suite / suites[suite].stem / "dump" / f"tsample_c0_r1.0_seed{seed}.jsonl.gz"
        for trace in rows(path):
            sid = trace["spec"]["id"]
            if sid in pending:
                collect(pending.pop(sid), trace)
            elif trace_events is not None:
                raise ValueError(f"{path}: unexpected or duplicate trace {sid}")
        if pending:
            raise ValueError(f"{path}: missing traces for {len(pending)} cases")
    return events


def interval(samples):
    valid = samples[np.isfinite(samples)]
    return dict(ci=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
                valid_replicates=len(valid))


def summarize(*pairs, replicates=REPLICATES, extra_rates=()):
    """Each bootstrap draw selects whole IDs across suites, seeds and all event types."""
    ids = sorted(pairs[0])
    if not ids or any(pair.keys() != pairs[0].keys() for pair in pairs):
        raise ValueError("Need the same nonempty set of spec IDs in each pair")
    names = list(dict.fromkeys([*gate.FULL_RULES, *extra_rates,
                                *(k for case in CASES.values() for k in case if k not in LATENCIES)]))
    counts = np.zeros((len(ids), len(names), 2))
    latencies = {k: [] for k in LATENCIES}
    for i, sid in enumerate(ids):
        item = defaultdict(list)
        for pair in pairs:
            for k, values in pair[sid].items():
                item[k].extend(values)
        rates = ev.aggregate(item["episodes"])
        for j, k in enumerate(names):
            if k in gate.FULL_RULES and k in rates:
                n = rates[k]["n"]
                counts[i, j] = round(n * (rates[k]["rate"] or 0)), n
            else:
                counts[i, j] = sum(item[k]), len(item[k])
        for k in LATENCIES:
            latencies[k].extend((i, t) for t in item[k])

    rng = np.random.default_rng(BOOT_SEED)
    weights = np.empty((replicates, len(ids)), dtype=np.int32)
    for w in weights:
        w[:] = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
    draws = (weights @ counts.reshape(len(ids), -1)).reshape(replicates, len(names), 2)
    result = {}
    for j, (k, (hits, n)) in enumerate(zip(names, counts.sum(axis=0).astype(int))):
        hits, n = int(hits), int(n)
        num, den = draws[:, j].T
        samples = np.divide(100 * num, den, out=np.full(replicates, np.nan), where=den > 0)
        # Match the order of operations of the gate even at rounding boundaries.
        value = (100 * hits / n if k.startswith("punct_") else 100 * (hits / n)) if n else None
        result[k] = dict(n=n, hits=hits, value=value, **interval(samples))
    for k, observations in latencies.items():
        data = np.array([t for _, t in observations])
        owners = np.array([i for i, _ in observations], dtype=int)
        samples = np.full((replicates, len(QUANTILES)), np.nan)
        if len(data):
            for i, w in enumerate(weights):
                sample = np.repeat(data, w[owners])
                if len(sample):
                    samples[i] = np.percentile(sample, QUANTILES)
        for j, q in enumerate(QUANTILES):
            value = float(np.percentile(data, q)) if len(data) else None
            result[f"{k}_p{q}"] = dict(n=len(data), value=value, **interval(samples[:, j]))
    return result


def gate_values(metrics):
    return {k: metrics[k]["value"] for k in gate.FULL_RULES}


def claim(fresh, pooled_mid):
    failed = gate.failures(fresh)
    bar = gate.FULL_RULES["mid_sentence"][1]
    if not failed:
        mid = pooled_mid["value"]
        if mid <= bar:
            return "CLAIM STANDS", f"s2 + s3 pass and pooled mid {mid:.4f}% ≤ {bar}%."
        return "CLAIM FAILS", f"s2 + s3 pass but pooled mid {mid:.4f}% > {bar}%."
    if failed == ["mid_sentence"]:
        low, high = pooled_mid["ci"]
        half = (high - low) / 2
        excess = fresh["mid_sentence"] - bar
        reason = f"Only fresh mid fails. Excess {excess:.4f} pp, pooled CI half-width {half:.4f} pp."
        return ("AT THE BAR" if excess < half else "CLAIM FAILS"), reason
    return "CLAIM FAILS", "s2 + s3 fail " + ", ".join(failed) + "."


def markdown(report):
    columns = report["columns"]
    title = "# B35h restricted A_rqb, bias 0"
    if "detector" in report:
        title = f"# A_rqb restricted, bias 0, detector {report['detector']}, {report['sleep_metric']} sleep"
    sleep_note = ("Sleep includes earlier tokens with scheduled wake after bin start."
                  if report.get("sleep_metric") == "covering" else "Sleep uses emitted model sleep tokens.")
    lines = [title, "", f"**{report['decision']}** {report['reason']}", "",
             f"Percentages unless marked seconds. Each cell gives the estimate, 95% CI and denominator. "
             f"Resampled {report['items']} spec IDs with replacement {REPLICATES:,} times with seed {BOOT_SEED}. "
             "Each ID includes all suites, seeds and events. Percentiles exclude draws with zero denominator.",
             "", "## Full keep rule", ""]

    def table(labels):
        lines.extend(["| Metric | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)])
        for k, label in labels.items():
            keys = [f"{k}_p{q}" for q in QUANTILES] if k in LATENCIES else [k]
            for key in keys:
                title = label + (f" p{key.split('_p')[-1]}" if key != k else "")
                cells = []
                for metrics in columns.values():
                    m = metrics[key]
                    if not m["n"]:
                        cells.append("No suitable observations (n=0)")
                    else:
                        ci = "[%.2f, %.2f]" % tuple(m["ci"]) if m["ci"] else "CI unavailable"
                        cells.append(f"{m['value']:.4f} {ci} (n={m['n']})")
                lines.append("| " + " | ".join([title, *cells]) + " |")
        lines.append("")

    table({k: f"{k} {op} {limit:.1f}" for k, (op, limit) in gate.FULL_RULES.items()})
    lines.extend([f'rule_comparison: "{gate.comparison()}". Pooled mid, fresh excess and CI use unrounded rates.',
                  "", "## Six cases", ""])
    for case, labels in CASES.items():
        lines.extend(["### " + case, ""])
        table(labels)
    lines.extend([
        "R and N denominators count prefix states per seed. The seeded timer uses the eval policy seed. "
        "Arrival wins ties. Eval flags R openings before 0.5 s as too early. R latency uses first openings only.",
        "Strict absorption requires an actual opening before a later constraint and a scorable final outcome. "
        "Mid includes blind openings. Eval N includes prefixes with no strict label.",
        "Wait and null use eval check-in eligibility at the seeded 8–10 s timer, presence at 8–12 s and "
        "early before 8 s. Latency uses all detected check-ins in those suites.",
        "Explicit windows cover ask_wait and will_continue. Bins count episodes observed in the bin with at "
        "least one marker of the indicated kind, relative to window start and clipped at window end. "
        f"{sleep_note} Eval recognizes check-ins only on N, so a reply during an "
        "explicit wait counts as an opening even if its wording resembles a check-in.", "",
    ])
    for key, text in report["gates"].items():
        lines.extend([f"## {key} gate", "", "```", text.rstrip(), "```", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="s0 + s1 only, no claim")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scores-root", type=Path, help="Rescored s01/ and s23/ reads with keep_rule.txt")
    parser.add_argument("--detector", choices=ev.DETECTORS, default="v1")
    parser.add_argument("--sleep-metric", choices=("emitted", "covering"), default="emitted")
    args = parser.parse_args()
    variant = args.sleep_metric != "emitted" or args.detector != "v1"
    if (variant or args.scores_root) and not args.out:
        parser.error("Use --out for alternate reports")
    if args.detector != "v1" and not args.scores_root:
        parser.error("Use --scores-root for v2 scores")
    storage = Path(rtpaths.root())
    timing = storage / "runs/timing"
    checks = timing / "b35/b35h_checks"
    out = args.out or checks / ("dry_run/pool" if args.dry_run else "pool")
    suites = eval_paths(storage)
    contexts = {(x["dataset"], x["spec"]["id"]): x for x in rows(timing / "b18/replanned/eval_context.jsonl")}
    labels, _ = label_cache(storage, [timing / "b18/strict.json"], threshold=.5)
    sources = [(timing / "b35/A_rqb/read_restricted", (0, 1))]
    if not args.dry_run:
        sources.append((checks / "read_restricted_s23", (2, 3)))
    pairs, columns, gates = [], {}, {}
    for directory, seeds in sources:
        name = f"s{seeds[0]} + s{seeds[1]}"
        scores = args.scores_root / f"s{seeds[0]}{seeds[1]}" if args.scores_root else directory
        receipt = json.loads((scores / "vs_timing_w2/report.json").read_bytes())
        if receipt.get("detector", "v1") != args.detector:
            raise ValueError(f"{scores}: detector mismatch")
        pairs.append(read_pair(directory, seeds, contexts, labels, suites,
                               scores=scores, sleep_metric=args.sleep_metric))
        metrics = columns[name] = summarize(pairs[-1])
        gates[name] = gate.render(gate_values(metrics), metrics["punct_too_late"]["n"])
        if not gate.matches_receipt(scores / "keep_rule.txt", gate_values(metrics), metrics["punct_too_late"]["n"]):
            raise ValueError(f"{scores}: recomputed gate differs from keep_rule.txt")
    if args.dry_run:
        decision, reason = "DRY RUN", "s0 + s1 only. No confirmation decision."
    else:
        columns["pooled"] = summarize(*pairs)
        decision, reason = claim(gate_values(columns["s2 + s3"]), columns["pooled"]["mid_sentence"])
    report = dict(rule_comparison=gate.comparison(), decision=decision, reason=reason, items=len(pairs[0]), head_sha256=HEAD,
                  bootstrap=dict(replicates=REPLICATES, seed=BOOT_SEED, unit="spec ID", percentiles=[2.5, 97.5]),
                  columns=columns, gates=gates, cases=CASES)
    if variant:
        report.update(detector=args.detector, sleep_metric=args.sleep_metric)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pooled.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    text = markdown(report)
    (out / "pooled.md").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
