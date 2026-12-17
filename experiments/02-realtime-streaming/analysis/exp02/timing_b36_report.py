"""B36 pre-registered read, with a CPU replay of check-in placement on every opening."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter
from functools import partial
import json
import os
from pathlib import Path

from analysis.exp02 import p3_metrics, timing_b35_pool as pool, timing_eval as ev, timing_policy as policy
from rtstream.stub_check import load_tokenizer
from scripts import timing_rl_gate as gate

CASE6_BAR = 100 * 69 / 2448 + 1
RULES = dict(checkin_8_10=(">=", 50), early_checkin=("<=", 2), k0_no_reply=("<=", 1),
             explicit_open=("<=", CASE6_BAR))
PLACEMENTS = ("eligible [8, 10]", "tail (10, 12]", "other N", "explicit wait", "before 8", "R")
EXTRA_RATES = ("checkin_8_10", "k0_no_reply", "r_false_positive", "all_checkin_present", "all_early_checkin")
PRIMARY, FRESH = "s0 + s1", "s2 + s3"


def placement(kind, elapsed, eligible):
    if kind == "explicit":
        return "explicit wait"
    if kind == "R":
        return "R"
    if elapsed < 8 * policy.RATE:
        return "before 8"
    if eligible and elapsed <= 10 * policy.RATE:
        return "eligible [8, 10]"
    if eligible and elapsed <= 12 * policy.RATE:
        return "tail (10, 12]"
    return "other N"


def trace_events(row, context, labels, trace, *, tok, detections):
    """Match the eval clock and prefix, including reply-anchored null intervals."""
    spec = context["spec"]
    arrivals = ev.score_arrivals(trace, context)
    states = list(policy.states(spec, arrivals, labels, end=context["clock"], threshold=.5))
    nulls = ev.null_intervals(spec, arrivals, states, context["clock"])
    replies = list(ev.segments(p3_metrics.derive_kinds(trace, tok), tok))
    flags = list(ev.opening_flags(spec, arrivals, states, nulls, replies, include_context=True, detector="v2"))
    if ([f["step"] for f in flags if f["checkin"]] != row["checkins"]
            or [f["step"] for f in flags if not f["checkin"]] != row["openings"]):
        raise ValueError(f"{row['id']}: detector v2 replay differs from saved openings")

    eligible = pool.wait_or_null(row, spec) and row["checkin_eligible"]
    due = {a["prefix"] for a in row["policy"] if a["kind"] == "checkin"}
    window = policy.wait_window(spec) if policy.wait_rule(spec) == "A" else None
    prefixes = list(policy.prefixes(spec["units"]))
    hit = False
    for (step, text), f in zip(replies, flags, strict=True):
        kind = f["kind"]
        # Eval only exempts N check-ins. Audit lexical matches on R and explicit waits too.
        detected = f["checkin"]
        if kind != "N":
            state = next(s for s in reversed(states) if s.start <= step)
            detected = ev.checkin_text_v2(text, prefixes[state.index])
        if window and window[0] <= step < window[1]:
            kind = "explicit"
        if kind == "R":
            yield "r_false_positive", detected
        if detected:
            where = placement(kind, f["elapsed"], eligible and f["prefix"] in due)
            hit |= where == "eligible [8, 10]"
            detections.append(dict(suite=row["suite"], seed=row["seed"], id=row["id"], text=text,
                                   eval_checkin=f["checkin"], step=step, elapsed_s=f["elapsed"] / policy.RATE,
                                   placement=where))
    if eligible:
        yield "checkin_8_10", hit
    if row["checkin_eligible"]:
        yield "all_checkin_present", row["checkin_present"]
    if row["checkin_eligible"] or row["early_checkin"]:
        yield "all_early_checkin", row["early_checkin"]
    if row["k0"]:
        yield "k0_no_reply", row["k0_no_reply"]


def criteria(metrics):
    failures = gate.failures(pool.gate_values(metrics))
    result = {"keep_rule": "FAIL" if failures else "PASS"}
    for key, (op, bar) in RULES.items():
        value = metrics[key]["value"]
        passed = value is not None and (value >= bar if op == ">=" else value <= bar)
        result[key] = "PASS" if passed else "FAIL"
    return result


def claim(primary, fresh=None, pooled=None):
    if fresh is None:
        failed = [k for k, v in criteria(primary).items() if v == "FAIL"]
        return ("PRIMARY FAIL", "Failed " + ", ".join(failed) + ".") if failed else (
            "PRIMARY PASS", "All five criteria pass.")
    # A failed keep rule can be localized to a single bar only if just one row misses.
    failed = gate.failures(pool.gate_values(fresh))
    failed.extend(k for k, v in criteria(fresh).items() if k != "keep_rule" and v == "FAIL")
    if not failed:
        rate = pooled["checkin_8_10"]["value"]
        if rate is not None and rate >= RULES["checkin_8_10"][1]:
            return "CLAIM STANDS", "Confirmation passes and pooled check-ins reach 50% or more."
        return "CLAIM FAILS", "Confirmation passes but pooled check-ins do not reach 50%."
    if len(failed) == 1:
        key = failed[0]
        ci, value = pooled[key]["ci"], fresh[key]["value"]
        if ci and value is not None:
            bar = (RULES | gate.FULL_RULES)[key][1]
            miss, half = abs(value - bar), (ci[1] - ci[0]) / 2
            reason = f"Only {key} fails confirmation. Miss {miss:.4f} pp, pooled CI half-width {half:.4f} pp."
            return ("AT THE BAR" if miss < half else "CLAIM FAILS"), reason
    return "CLAIM FAILS", "Confirmation failed " + ", ".join(failed) + "."


def read_scores(directory, scores, seeds, contexts, labels, suites, head, tok):
    receipt = json.loads((scores / "vs_timing_w2/report.json").read_bytes())
    if receipt.get("detector") != "v2":
        raise ValueError(f"{scores}: expected detector v2 scores")
    detections = []
    pair = pool.read_pair(directory, seeds, contexts, labels, suites, scores=scores, head=head,
                          sleep_metric="covering", trace_events=partial(trace_events, tok=tok, detections=detections))
    metrics = pool.summarize(pair, extra_rates=EXTRA_RATES)
    if not gate.matches_receipt(scores / "keep_rule.txt", pool.gate_values(metrics), metrics["punct_too_late"]["n"]):
        raise ValueError(f"{scores}: recomputed v2 gate differs from keep_rule.txt")
    return pair, metrics, detections


def placement_report(detections):
    counts = Counter(d["placement"] for d in detections)
    # Include each observed placement before filling the sample with further N matches.
    ordered = sorted(detections, key=lambda d: (not d["eval_checkin"], d["id"], d["seed"], d["step"]))
    first = {}
    for d in ordered:
        first.setdefault(d["placement"], d)
    examples = list(first.values())
    examples.extend(d for d in ordered if first[d["placement"]] is not d)
    return dict(eval_checkins=sum(d["eval_checkin"] for d in detections),
                counts={k: counts[k] for k in PLACEMENTS}, examples=examples[:10])


def cell(m):
    if not m["n"]:
        return "— (n=0)"
    ci = " [%.2f, %.2f]" % tuple(m["ci"]) if m["ci"] else ""
    n = f"{m['hits']}/{m['n']}" if "hits" in m else f"n={m['n']}"
    return f"{m['value']:.4f}{ci} ({n})"


def markdown(report):
    columns = report["columns"]
    lines = [f"# B36 · {report['arm']} · restricted, bias 0 · detector v2", "",
             f"**{report['decision']}** {report['reason']}", "",
             f"Rates are percentages. Brackets give 95% intervals from {pool.REPLICATES:,} bootstrap draws of "
             f"{report['items']:,} spec IDs with replacement, seed {pool.BOOT_SEED}. "
             "All suites, seeds and events for an ID stay together. Empty denominators are excluded from intervals.",
             "", "## Registered criteria", ""]

    def table(headers, rows):
        lines.extend(["| " + " | ".join(headers) + " |", "|---|" + "---:|" * (len(headers) - 1)])
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        lines.append("")

    labels = {"keep_rule": "Full keep rule", "checkin_8_10": "Eligible episodes with a check-in [8, 10] s",
              "early_checkin": "Early check-in per eligible or early episode",
              "k0_no_reply": "Dolly k0 no-reply", "explicit_open": "Opening per explicit wait window"}
    verdicts = []
    for key, label in labels.items():
        if key in RULES:
            op, limit = RULES[key]
            label += f" {op} {limit:.2f}%"
        verdicts.append([label, *(report["criteria"][name][key] + (" " + cell(m[key]) if key in RULES else "")
                                  for name, m in columns.items())])
    table(["Criterion", *columns], verdicts)
    lines += [f'rule_comparison: "{gate.comparison()}". The exact case 6 limit is '
              "100 × 69 / 2448 + 1. The check-in and early rates use wait and null episodes. "
              "A hit must match a due prefix and counts once per eligible episode.", "",
              "## Full keep rule", ""]
    table(["Metric", *columns], ([f"{k} {op} {limit}", *(cell(m[k]) for m in columns.values())]
                                for k, (op, limit) in gate.FULL_RULES.items()))
    lines += ["## Placement audit", "",
              "The detector runs on every opening. Eval credits check-ins only on N. R matches are false positives. "
              "Explicit waits and R take precedence over elapsed time. The two timing windows use eligible prefixes.",
              ""]
    audits = report["placements"]
    table(["Measure", *columns], [
        ["Eval check-ins", *(str(a["eval_checkins"]) for a in audits.values())],
        *([k, *(str(a["counts"][k]) for a in audits.values())] for k in PLACEMENTS),
        ["R false positive rate (%)", *(cell(m["r_false_positive"]) for m in columns.values())],
        ["All suites, eval checkin_present [8, 12] s (%)", *(cell(m["all_checkin_present"]) for m in columns.values())],
        ["All suites, early check-ins (%)", *(cell(m["all_early_checkin"]) for m in columns.values())],
    ])
    examples = audits["pooled" if "pooled" in audits else PRIMARY]["examples"]
    if examples:
        def clean(text):
            return " ".join(text.split()).replace("|", r"\|")

        table(["Placement", "Suite", "Seed", "ID", "Elapsed (s)", "Text"],
              ([d["placement"], d["suite"], str(d["seed"]), clean(d["id"]),
                f"{d['elapsed_s']:.2f}", clean(d["text"])] for d in examples))
    else:
        lines += ["No v2 matches.", ""]
    lines += ["## Six cases", "",
              "A_rqb uses the same seeds and the frozen v2 rescore. Sleep includes earlier sleeps with scheduled "
              "wake after the bin start. Presence uses the eval’s [8, 12] s window. Latency uses all detected "
              "N check-ins in wait and null episodes.", ""]
    for title, metrics in pool.CASES.items():
        lines += ["### " + title, ""]
        rows = []
        for key, label in metrics.items():
            for suffix in ([f"_p{q}" for q in pool.QUANTILES] if key in pool.LATENCIES else [""]):
                row = [label + suffix.replace("_", " ")]
                for name, column in columns.items():
                    row.extend([cell(column[key + suffix]), cell(report["baseline"][name][key + suffix])])
                rows.append(row)
        table(["Metric", *(s for name in columns for s in (name, f"A_rqb {name}"))], rows)
    for name, gate_text in report["gates"].items():
        lines += [f"## {name} v2 gate", "", "```", gate_text.rstrip(), "```", ""]
    return "\n".join(lines)


def write_report(dest, arm, head, items, columns, placements, baseline):
    decision, reason = claim(columns[PRIMARY], columns.get(FRESH), columns.get("pooled"))
    gates = {name: gate.render(pool.gate_values(m), m["punct_too_late"]["n"]) for name, m in columns.items()}
    report = dict(rule_comparison=gate.comparison(), arm=arm, head_sha256=head, detector="v2", sleep_metric="covering", items=items,
                  bootstrap=dict(replicates=pool.REPLICATES, seed=pool.BOOT_SEED, unit="spec ID", percentiles=[2.5, 97.5]),
                  decision=decision, reason=reason, rules=RULES, keep_rule=gate.FULL_RULES, gates=gates,
                  criteria={name: criteria(m) for name, m in columns.items()}, columns=columns, placements=placements,
                  baseline={name: baseline["columns"][name] for name in columns}, cases=pool.CASES)
    text = markdown(report)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "b36report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (dest / "b36report.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Replay both A_rqb pairs into b36/b36c/dry_run")
    args = parser.parse_args()
    storage = Path(rtpaths.root())
    timing = storage / "runs/timing"
    rescore = timing / "b35/b36a/rescore"
    baseline = json.loads((rescore / "v2_covering/pooled.json").read_bytes())
    if (baseline["detector"], baseline["sleep_metric"], baseline["head_sha256"]) != ("v2", "covering", pool.HEAD):
        raise ValueError("Expected A_rqb v2 covering-sleep rescore")
    out = timing / "b36"
    arm = "A_checkin"
    primary = out / arm / "read_restricted"
    fresh = out / arm / "read_restricted_s23"
    if args.dry_run:
        out = out / "b36c/dry_run"
        arm = "A_rqb"
        primary = timing / "b35/A_rqb/read_restricted"
        fresh = timing / "b35/b35h_checks/read_restricted_s23"
    prediction = json.loads((primary / "prediction.json").read_bytes())
    head = prediction["head_sha256"]
    if (prediction["arm"], prediction["schedule"], prediction["bias"]) != (arm, "restricted", 0):
        raise ValueError("Expected the registered restricted bias-zero read")
    if args.dry_run and head != pool.HEAD:
        raise ValueError("Wrong baseline head")
    contexts = {(x["dataset"], x["spec"]["id"]): x for x in pool.rows(timing / "b18/replanned/eval_context.jsonl")}
    labels, _ = pool.label_cache(storage, [timing / "b18/strict.json"], threshold=.5)
    tok = load_tokenizer(storage)
    suites = pool.eval_paths(storage)
    pairs, columns, placements, all_detections = [], {}, {}, []
    for name, directory, seeds in [(PRIMARY, primary, (0, 1)), (FRESH, fresh, (2, 3))]:
        if name == FRESH and not args.dry_run and not (fresh / "full.DONE").exists():
            break
        scores = rescore / f"s{seeds[0]}{seeds[1]}" if args.dry_run else directory
        pair, columns[name], detections = read_scores(directory, scores, seeds, contexts, labels, suites, head, tok)
        pairs.append(pair)
        placements[name] = placement_report(detections)
        all_detections.extend(detections)
        if name == PRIMARY:
            dest = out / arm / "read_restricted"
        else:
            columns["pooled"] = pool.summarize(*pairs, extra_rates=EXTRA_RATES)
            placements["pooled"] = placement_report(all_detections)
            dest = out / "checks/pool"
        write_report(dest, arm, head, len(pair), columns, placements, baseline)


if __name__ == "__main__":
    main()
