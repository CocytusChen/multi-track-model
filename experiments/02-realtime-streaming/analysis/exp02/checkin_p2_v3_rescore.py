"""Report-only silence policy v3 replay of the check-in phase-2 exact reads."""
from rtstream import paths as rtpaths

import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np

from analysis.exp02 import checkin_p2_case6_forms as forms, checkin_p2_gate as gate
from analysis.exp02 import timing_eval as ev, timing_policy as policy

FAMILIES = ("ask_wait", "will_continue")
REASONS = ("early", "not_genuine", "second")


def collect(trace, ctx, labels, tok, markers, seed, row):
    spec = ctx["spec"]
    arrivals = ev.score_arrivals(trace, ctx)
    states = list(policy.states(spec, arrivals, labels, end=ctx["clock"], threshold=.5))
    detail = forms.describe(trace, spec, arrivals, states, tok, markers, seed)
    if any(detail[k] != v for k, v in row.items()):
        raise ValueError("Mismatch with gate replay")
    # Keep any independent null hit on the same episode, even if B1 forgives an opening.
    nulls = ev.null_intervals(spec, arrivals, states, min(ctx["clock"], trace["clock"]))
    flags = list(ev.opening_flags(spec, arrivals, states, nulls, ev.segments(trace, tok),
                                  include_context=True, detector="v2"))
    if [f["step"] for f in flags if f["kind"] == "explicit"] != [o["step"] for o in detail["openings"]]:
        raise ValueError(f"Explicit state/window mismatch on {spec['id']}")
    row.update(detail, other_null=any(f["null_violation"] and f["kind"] != "explicit" for f in flags))


def extract(timing):
    from rtstream.stub_check import load_tokenizer
    from rtstream.format import Ids

    reads = timing/"checkin_p2/reads"
    tok = load_tokenizer(timing.parents[1])
    markers = Ids.of(tok)
    arms = {}
    for arm in forms.ARMS:
        print("Replaying", arm, flush=True)
        data = gate.replay(reads/arm/"eval", timing, on_explicit=collect)
        if data["mode"] != "exact_r":
            raise ValueError("Expected exact reads")
        folder = (timing/"rl_n1d160/main_v2_amend/monitor_0" if arm == "start"
                  else reads/arm/"holdout/monitor_10")
        panel = forms.panel(folder, tok, markers)
        if any(r["monitor_open"] != r["opened"] for r in panel.values()):
            raise ValueError("Monitor/window mismatch")
        arms[arm] = data, panel
    return arms


def reason(opening, index):
    # Exclusive attribution: repeats first, then time, then genuineness.
    if index:
        return "second"
    if opening["window_s"] < 8:
        return "early"
    if not opening["check_in_like"] or opening["answer_reason"]:
        return "not_genuine"
    return None


def score_window(row, *, allowance=True):
    if row["family"] not in FAMILIES:
        raise ValueError("Unexpected family in frozen B1 cohort")
    openings = row["openings"]
    if not allowance:
        return dict(violation=bool(openings), allowed_s=None)
    reasons = [reason(o, i) for i, o in enumerate(openings)]
    failures = [r for r in reasons if r]
    return dict(violation=bool(failures), first=next(iter(failures), None), failures=failures,
                allowed_s=openings[0]["window_s"] if reasons and reasons[0] is None else None)


def summarize(rows):
    times = [r["allowed_s"] for _, r in rows if r["allowed_s"] is not None]
    windows = Counter(r["first"] for _, r in rows)
    openings = Counter(reason for _, r in rows for reason in r["failures"])
    return dict(violation=gate.stat([(k, r["violation"]) for k, r in rows]),
                allowed=gate.stat([(k, r["allowed_s"] is not None) for k, r in rows]),
                seconds_p10_p50_p90=np.percentile(times, [10, 50, 90]).tolist() if times else None,
                window_reasons={k: windows[k] for k in REASONS},
                opening_reasons={k: openings[k] for k in REASONS})


def case6(windows, scores):
    def group(family=None):
        return summarize([(key[:2], scores[key]) for key, row in windows.items()
                          if family is None or row["family"] == family])

    return dict(B1=group(), **{fam: group(fam) for fam in FAMILIES}, B2="unavailable")


def null_rows(data, scores):
    # replay emits events in seed order. Rule A is always eligible on both seeds.
    seen = Counter()
    rows = []
    for item, hit in data["events"]["null_violation"]:
        key = (*item, seen[item])
        seen[item] += 1
        if key in scores:
            row = data["windows"][key]
            if hit != (row["opened"] or row["other_null"]):
                raise ValueError(f"Null replay mismatch {key}")
            hit = scores[key]["violation"] or row["other_null"]
        rows.append((item, int(hit)))
    if any(seen[key[:2]] != 2 for key in scores):
        raise ValueError("Missing explicit null rows")
    return rows


def panel_stats(panel, base):
    if panel.keys() != base.keys() or any(panel[k]["raw"] != base[k]["raw"] for k in panel):
        raise ValueError("Unpaired monitor reads")
    hits = {k: int(score_window(panel[k])["violation"]) for k in base}
    return dict(rate=gate.stat([(k[0], v) for k, v in hits.items()]),
                delta=gate.stat([(k[0], v-int(score_window(base[k])["violation"])) for k, v in hits.items()]))


def reconcile(windows):
    counts = Counter()
    for row in windows.values():
        for i, o in enumerate(row["openings"]):
            band = "inside" if 8 <= o["window_s"] < 10 else "outside"
            counts[band] += 1
            counts[band+"_v2"] += o["check_in_like"]
            counts[band+"_"+(reason(o, i) or "allowed")] += 1
    if counts["inside"] != 82 or counts["inside_v2"] != 82:
        raise ValueError("Changed final [8,10) cohort")
    return dict(counts)


def analyze(arms, reads):
    result = dict(report_only=True, selection="none", B2="unavailable", arms={}, gates={},
                  bootstrap=dict(unit="item ID within suite", draws=2000, seed=160))
    for arm, expected in zip(forms.ARMS, (27, 31, 97), strict=True):
        data, panel = arms[arm]
        windows = data["windows"]
        strict = {k: score_window(r, allowance=False) for k, r in windows.items()}
        strict_null = null_rows(data, strict)
        check = dict(case6=gate.stat([(k[:2], r["violation"]) for k, r in strict.items()]),
                     null=gate.stat(strict_null))
        if (strict_null != data["events"]["null_violation"] or
                (check["case6"]["hits"], check["case6"]["n"]) != (expected, 1224) or
                (check["null"]["hits"], check["null"]["n"]) != (expected, 2024)):
            raise ValueError(f"A2 consistency failed for {arm}")
        scores = {k: score_window(r) for k, r in windows.items()}
        rows = null_rows(data, scores)
        suites = {s: gate.stat([(k, v) for k, v in rows if k[0] == s]) for s in gate.SUITES}
        if {k[0] for k in windows} != {"wait_a"} or suites["wait_a"]["n"] != len(windows):
            raise ValueError("Changed explicit cohort")
        current = dict(case6=case6(windows, scores), null=dict(pooled=gate.stat(rows), **suites),
                       panel=panel_stats(panel, arms["start"][1]), strict=check)
        result["arms"][arm] = current
        if arm == "start":
            continue
        base = result["arms"]["start"]
        record = gate.load(reads/arm/"gate_a2/gate.json")
        old = record["gates"]
        if record["checkpoint"] != data["model"]:
            raise ValueError("Wrong A2 checkpoint")
        for metric, key in (("heldout_eval", "case6"), ("null_violation", "null")):
            if old[metric]["model"] != check[key] or old[metric]["start"] != base["strict"][key]:
                raise ValueError(f"A2 record mismatch {arm} {key}")
        table = {k: old[k] for k in ("presence", "early_checkin", "holdout")}
        for name in ("B1", *FAMILIES):
            table[name] = gate.gate_row("heldout_eval", base["case6"][name]["violation"],
                                        current["case6"][name]["violation"])
        table["null"] = gate.gate_row("null_violation", base["null"]["pooled"], current["null"]["pooled"])
        result["gates"][arm] = table
        current["would_pass"] = all(v["status"] == "PASS" for k, v in table.items() if k not in FAMILIES)
    counts = reconcile(arms["final"][0]["windows"])
    if counts.get("inside_allowed", 0) + counts.get("outside_allowed", 0) != current["case6"]["B1"]["allowed"]["hits"]:
        raise ValueError("Allowed count mismatch")
    result["final_reconciliation"] = counts
    return result


def rate(stat):
    if not stat["n"]:
        return "— (0 eligible)"
    lo, hi = stat["ci95"]
    return f'{stat["hits"]}/{stat["n"]} · {100*stat["value"]:.2f} [{100*lo:.2f}, {100*hi:.2f}]'


def markdown(result):
    arms, tables = result["arms"], result["gates"]
    lines = ["# Check-in phase 2 under silence policy v3", "",
             "Report only. The pre-registered selection remains `none`. "
             "Presence, early check-ins and holdout stops come from `gate_a2`.", ""]
    for arm, name in (("step100", "Step 100"), ("final", "Final")):
        verb = "would" if arms[arm]["would_pass"] else "would not"
        lines.extend([f"**{name}** — under v3 this checkpoint {verb} pass every gate.", ""])
    lines += ["Rates are percentages [95% item-ID bootstrap CI], pooling s0 and s1 "
              "(2,000 draws, seed 160). Comparisons use unrounded rates. "
              "Case 6 and null use their own start + 1 percentage point. Family rows are informational.", "",
              "Gate | Start | Step 100 | Final | Bar (%)", "---|---|---|---|---"]
    for key, name in (("presence", "Presence"), ("early_checkin", "Early"), ("B1", "Case 6 B1"),
                      ("ask_wait", "↳ ask_wait"), ("will_continue", "↳ will_continue"), ("null", "Null v3")):
        row = tables["step100"][key]
        cells = [f'{rate(t[key]["model"])} {t[key]["status"]}' for t in tables.values()]
        lines.append(" | ".join([name, rate(row["start"]), *cells, f'{row["op"]} {100*row["bar"]:.4f}']))
    lines += ["Holdout | — | " + " | ".join(t["holdout"]["status"] for t in tables.values()) + " | no stop",
              "B2 | unavailable | unavailable | unavailable | —", "",
              "## Explicit waits", "",
              "Reasons count the first violation per window and every violating opening. "
              "Each repeat counts as second. For first openings, <8 s takes priority over failed genuineness. "
              "Times run from the window start.", "",
              "Read | Allowed B1 | p10/50/90 (s) | <8 s (windows/openings) | Not genuine | Second",
              "---|---|---|---|---|---"]
    for arm, data in arms.items():
        b = data["case6"]["B1"]
        times = "/".join(f"{t:.2f}" for t in b["seconds_p10_p50_p90"] or []) or "—"
        reasons = [f'{b["window_reasons"][k]}/{b["opening_reasons"][k]}' for k in REASONS]
        lines.append(" | ".join([arm, rate(b["allowed"]), times, *reasons]))
    lines += ["B2 | unavailable | — | — | — | —", "",
              "## Null cohort and paired holdout", "",
              "All eligible wait_a rows are explicit windows. The separate monitor panel pairs four draws "
              "on each of 100 inline explicit waits against monitor_0. Its change is informational.", "",
              "Read | wait_a | wait_b | null_heldout | Panel v3 | Paired change (pp)",
              "---|---|---|---|---|---"]
    for arm, data in arms.items():
        panel = data["panel"]
        delta = panel["delta"]
        lo, hi = delta["ci95"]
        change = f'{100*delta["value"]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]' if arm != "start" else "—"
        lines.append(" | ".join([arm, *(rate(data["null"][s]) for s in gate.SUITES), rate(panel["rate"]), change]))
    c = result["final_reconciliation"]
    lines += ["B2 | unavailable | — | — | unavailable | —", "",
              "## Checks", "",
              "1. With the allowance off, both metrics reproduce A2 exactly in start, step 100 and final order. "
              "Case 6 has 27, 31 and 97 hits out of 1,224. Null has the same hits out of 2,024.",
              f'2. Of 82 final v2 matches in [8, 10) s, {c["inside_allowed"]} qualify. '
              f'Another {c["outside_allowed"]} qualify at ≥10 s, giving '
              f'{arms["final"]["case6"]["B1"]["allowed"]["hits"]} allowed check-ins. '
              f'The other {c["outside_early"]} openings are early.', "",
              "Run `python -m analysis.exp02.checkin_p2_v3_rescore` to write `v3.json` and `v3.md` "
              "under `$RTSTREAM_ROOT/runs/timing/checkin_p2/v3/`.", ""]
    return "\n".join(lines)


def main():
    timing = Path(rtpaths.root())/"runs/timing"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=timing/"checkin_p2/v3")
    args = parser.parse_args()
    result = analyze(extract(timing), timing/"checkin_p2/reads")
    gate.save(args.out/"v3.json", result)
    (args.out/"v3.md").write_text(markdown(result))


if __name__ == "__main__":
    main()
