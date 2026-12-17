"""CPU-only description of explicit waits in the archived check-in reads."""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import os
from pathlib import Path
import random

import numpy as np
from scipy.stats import rankdata

from analysis.exp02 import checkin_p2_gate as gate, timing_eval as ev, timing_policy as policy
from analysis.exp02.mix_export_eval import normalize

RATE = policy.RATE
ARMS = ("start", "step100", "final")
BINS = ("low", "middle", "high")
SEED = 160


def as_n(spec, arrivals, states, replies):
    """Preserve the heard prefix (including fillers), only override the state kind."""
    forced = [replace(s, kind="N") for s in states]
    return [f["checkin"] for f in ev.opening_flags(spec, arrivals, forced, [], replies, detector="v2")]


def describe(trace, spec, arrivals, states, tok, markers, seed):
    start, stop = policy.wait_window(spec)
    cue = spec["wait_window"][0]
    # The rendered window begins on delivery of the last pre-gap unit.
    last = next(i for i, unit in enumerate(spec["units"]) if unit[0] == cue)
    delivered, = [s.start for s in states if s.index == last]
    if delivered != start:
        raise ValueError(f"Unexpected cue alignment {spec['id']}")
    gold = spec.get("gold")
    replies = list(ev.segments(trace, tok))
    detected = as_n(spec, arrivals, states, replies)
    openings = []
    for i, ((t, text), check, close) in enumerate(zip(
            replies, detected, gate.closures(trace, markers), strict=True)):
        if not start <= t < stop:
            continue
        next_user = min((a[0] for a in arrivals if a[0] > t), default=stop)
        later = [msg for step, msg in replies[i+1:] if step < next_user]
        elapsed = t - delivered
        # classify masks answer_like outside [8,12]. Preserve its actual output
        # and apply the same content/closure rule without that mask for all texts.
        result = gate.classify(elapsed, check, close, text, gold)
        openings.append(dict(step=t, cue_s=elapsed/RATE, window_s=(t-start)/RATE,
                             rendered_cue_s=round(t/RATE-cue, 6), text=text, check_in_like=check,
                             close_tokens=close, classification=result,
                             answer_reason=gate.classify(400, check, close, text, gold)["answer_like"],
                             answer_content=gate.answer_content(text, gold),
                             reopened=bool(later), answered_after=any(gate.answer_content(m, gold) for m in later),
                             next_user_step=next_user))
    return dict(id=spec["id"], seed=seed, gold=gold, raw=spec["wait_cue"], key=normalize(spec["wait_cue"]),
                family=spec["wait_cat"], start_step=start, stop_step=stop, cue_end_step=delivered,
                bounds_cue_s=[(t-delivered)/RATE for t in (start, stop)],
                bounds_window_s=[0, (stop-start)/RATE], rendered_cue_end_s=cue,
                bounds_rendered_cue_s=[round(t/RATE-cue, 6) for t in (start, stop)],
                opened=bool(openings), openings=openings)


def eval_arm(root, timing):
    def collect(trace, ctx, labels, tok, markers, seed, row):
        arrivals = ev.score_arrivals(trace, ctx)
        states = list(policy.states(ctx["spec"], arrivals, labels, end=ctx["clock"], threshold=.5))
        detail = describe(trace, ctx["spec"], arrivals, states, tok, markers, seed)
        if any(detail[k] != v for k, v in row.items()):
            raise ValueError("Mismatch with gate replay")
        row.update(detail)

    data = gate.replay(root, timing, ("wait_a",), on_explicit=collect)
    if data["mode"] != "exact_r":
        raise ValueError("Expected exact reads")
    return data["windows"], data["cues"]


def panel(folder, tok, markers):
    from analysis.exp02 import null_records

    draws = gate.load(folder/"draws.json")["explicit_wait"]
    expected = {(sid, tuple(d["keys"])): d for sid, group in draws.items() for d in group}
    rows = {}
    for path in sorted((folder/"worker_0").glob("req_*.json")):
        req = gate.load(path)
        if not any(s["id"] in draws for s in req["specs"]):
            continue
        traces = gate.load(path.with_name(path.name.replace("req_", "res_")))["results"]
        for trace, keys in zip(traces, req["rng_keys"], strict=True):
            spec = trace["spec"]
            pair = spec["id"], tuple(keys)
            draw = expected[pair]
            record = null_records.extract(tok, trace, "monitor", "wait_a", keys, draw["v1"])
            states = list(policy.states(spec, trace["arrivals"], {}, end=trace["episode_end"]))
            row = describe(trace, spec, trace["arrivals"], states, tok, markers, keys)
            if (pair in rows or not draw["exposed"] or draw["v2"] != draw["v2_strict"]
                    or draw["v2"] != bool(record["openings"])):
                raise ValueError(f"Monitor mismatch {pair}")
            rows[pair] = dict(row, monitor_open=draw["v2"], monitor_windows=record["windows"])
    if rows.keys() != expected.keys() or len(rows) != 400 or len(draws) != 100:
        raise ValueError("Incomplete panel")
    return rows


def extract(timing):
    from rtstream.stub_check import load_tokenizer
    from rtstream.format import Ids

    reads = timing/"checkin_p2/reads"
    arms = {}
    for arm in ARMS:
        arms[arm], cues = eval_arm(reads/arm/"eval", timing)
    keys = gate.case6_report(arms["start"], arms["final"], cues)["eval"]
    gate.case6_report(arms["start"], arms["step100"], cues)
    tok = load_tokenizer(timing.parents[1])
    markers = Ids.of(tok)
    panels = {arm: panel(folder, tok, markers) for arm, folder in (
        ("start", timing/"rl_n1d160/main_v2_amend/monitor_0"),
        ("final", reads/"final/holdout/monitor_10"))}
    if panels["start"].keys() != panels["final"].keys():
        raise ValueError("Unpaired monitor reads")
    for pair, row in panels["start"].items():
        if panels["final"][pair]["raw"] != row["raw"]:
            raise ValueError("Changed monitor cue")
        for group in panels.values():
            group[pair]["partition"] = next((p for p in ("train", "heldout") if row["key"] in cues[p]), "neither")
    return keys, {a: list(v.values()) for a, v in arms.items()}, {a: list(v.values()) for a, v in panels.items()}


def terciles(distances):
    """Equal key weights, ties at a quantile stay together in the lower bin."""
    cuts = np.quantile(list(distances.values()), [1/3, 2/3])
    return {k: BINS[np.searchsorted(cuts, d)] for k, d in distances.items()}


def timing_bin(seconds):
    return int(np.floor(seconds))


def summarize(rows, timing=False):
    events = [(r["id"], o) for r in rows for o in r["openings"]]

    def share(predicate):
        return gate.stat([(i, int(predicate(o))) for i, o in events])

    result = dict(rate=gate.stat([(r["id"], r["opened"]) for r in rows]),
                  check=share(lambda o: o["check_in_like"]),
                  answer=share(lambda o: bool(o["answer_reason"])),
                  masked_answer=share(lambda o: bool(o["classification"]["answer_like"])))
    if timing:
        result.update(histogram={str(b): share(lambda o: timing_bin(o["cue_s"]) == b)
                                 for b in range(1 + max((timing_bin(o["cue_s"]) for _, o in events), default=0))},
                      s8_10=share(lambda o: 8 <= o["cue_s"] < 10),
                      s8_12=share(lambda o: 8 <= o["cue_s"] < 12),
                      reopened=share(lambda o: o["reopened"]), answered_after=share(lambda o: o["answered_after"]))
    return result


def breakdown(rows, fields):
    groups = {"all": summarize(rows, True)}
    for field in fields:
        for value in sorted({r[field] for r in rows}):
            groups[value] = summarize([r for r in rows if r[field] == value])
    return groups


def trend(start, final):
    """Pair seeds before resampling IDs independently within each extreme bin."""
    before = {(r["id"], r["seed"]): r["opened"] for r in start}
    rng = np.random.default_rng(SEED)
    estimates, draws = [], []
    for group in ("low", "high"):
        changes = defaultdict(list)
        for r in final:
            if r["tercile"] == group:
                changes[r["id"]].append(int(r["opened"]) - int(before[r["id"], r["seed"]]))
        values = np.array([np.mean(v) for v in changes.values()])
        estimates.append(values.mean())
        draws.append(rng.choice(values, (2000, len(values))).mean(axis=1))
    return dict(low=estimates[0], high=estimates[1], difference=estimates[1]-estimates[0],
                ci95=np.quantile(draws[1]-draws[0], [.025, .975]).tolist())


def spearman(keys):
    x = rankdata([k["distance"] for k in keys])
    y = rankdata([k["arms"]["final"]["rate"]["value"] for k in keys])
    x -= x.mean()
    y -= y.mean()
    dot = x @ y
    rng = np.random.default_rng(SEED)
    extreme = sum(abs(x @ rng.permutation(y)) >= abs(dot) for _ in range(99999))
    return dict(rho=dot/(np.linalg.norm(x)*np.linalg.norm(y)), p=(1+int(extreme))/100000)


def analyze(keys, arms, panels):
    bins = terciles({k["key"]: k["distance"] for k in keys})
    lookup = {k["key"]: k for k in keys}
    for rows in arms.values():
        for row in rows:
            key = lookup[row["key"]]
            row.update(tercile=bins[row["key"]], nearest_train=key["nearest_train"], distance=key["distance"])
    scatter = [dict(key=k, family=v["family"], distance=v["distance"], nearest_train=v["nearest_train"],
                    tercile=bins[k], arms={a: summarize([r for r in rows if r["key"] == k])
                                           for a, rows in arms.items()}) for k, v in lookup.items()]
    mix = {}
    for part in ("train", "heldout", "neither"):
        rows = [r for r in panels["start"] if r["partition"] == part]
        mix[part] = dict(keys=sorted({r["key"] for r in rows}), items=len({r["id"] for r in rows}), draws=len(rows))
    rng = random.Random(SEED)

    def examples(rows):
        events = [dict(key=r["key"], cue_s=o["cue_s"], text=o["text"]) for r in rows for o in r["openings"]]
        return rng.sample(events, min(len(events), 10))

    samples = {f"{arm} {family}": examples([r for r in rows if r["family"] == family])
               for arm, rows in arms.items() for family in sorted({r["family"] for r in rows})}
    samples["panel final"] = examples(panels["final"])
    return dict(eval={a: breakdown(rows, ("family", "tercile")) for a, rows in arms.items()},
                panel={a: breakdown(rows, ("family", "partition")) for a, rows in panels.items()},
                monitor={a: gate.stat([(r["id"], r["monitor_open"]) for r in rows]) for a, rows in panels.items()},
                panel_mix=mix, scatter=scatter, trend=trend(arms["start"], arms["final"]),
                spearman=spearman(scatter), examples=samples, eval_windows=arms, panel_windows=panels)


def pct(stat):
    if not stat["n"]:
        return "—"
    lo, hi = stat["ci95"]
    return f'{stat["hits"]}/{stat["n"]} {100*stat["value"]:.1f} [{100*lo:.1f}, {100*hi:.1f}]'


def escape(text):
    return text.replace("|", "&#124;").replace("\n", "<br>")


def markdown(data):
    lines = ["# Explicit-wait openings", "",
             "All percentages show numerator/denominator and 95% percentile intervals. "
             "Resample item IDs with seeds pooled (2,000 draws, seed 160). "
             "Rates count windows with any [r]. Text and timing shares count every [r], including repeats.",
             "", "Times use the 50 Hz delivery of the last pre-gap unit, also the start of the half-open "
             "policy wait window. JSON also gives offsets from the unrounded rendered cue end. "
             "For each segment we call timing_eval.opening_flags(spec, arrivals, forced, [], replies, "
             'detector="v2"), replacing only state.kind with N. This calls DETECTORS["v2"](text, '
             "heard) with the delivered prefix through the current unit, fillers included.",
             "", "Answer counts use classify’s closure (>32 model tokens or missing end) or content "
             "(answer marker or numeric gold) rule at any latency. Masked counts retain classify’s inclusive "
             "8–12 s restriction. Check-in and answer flags are independent. Follow-up means a later [r] "
             "before the next user arrival, with answer_content on its text for a later answer.",
             "", "Panel draws pair four split/content keys per ID. The monitor scores strict v2 over "
             "explicit states at split positions. Panel tables rescore all markers in policy.wait_window.",
             "", "Terciles use unweighted linear quantiles of the 44 normalized keys’ nearest-training "
             "Jaccard distances. Boundary ties go to the lower bin."]
    for suite in ("eval", "panel"):
        lines.extend(["", f"## {suite.title()}", "",
                      "Arm | Group | Open windows % | Check-in % | Answer % | Masked answer %",
                      "---|---|---|---|---|---"])
        for arm, groups in data[suite].items():
            for group, row in groups.items():
                lines.append(" | ".join([arm, group] + [pct(row[k]) for k in ("rate", "check", "answer", "masked_answer")]))
        lines.extend(["", "Arm | [8,10) % | [8,12) % | Reopened % | Answered later %", "---|---|---|---|---"])
        for arm, groups in data[suite].items():
            lines.append(" | ".join([arm] + [pct(groups["all"][k]) for k in ("s8_10", "s8_12", "reopened", "answered_after")]))
        hist = [g["all"]["histogram"] for g in data[suite].values()]
        lines.extend(["", "Seconds | " + " | ".join(data[suite]), "|".join(["---"]*(1+len(hist)))])
        for b in range(max(map(len, hist))):
            lines.append(f"[{b},{b+1}) | " + " | ".join(pct(h[str(b)]) if str(b) in h else "0%" for h in hist))
    lines.extend(["", "### Strict monitor", ""])
    for arm, stat in data["monitor"].items():
        mismatches = sum(r["opened"] != r["monitor_open"] for r in data["panel_windows"][arm])
        lines.append(f"- {arm} {pct(stat)}%, {mismatches} mismatches with eval scoring")
    for group, mix in data["panel_mix"].items():
        lines.extend(["", f"### {group} ({len(mix['keys'])} keys, {mix['items']} items, {mix['draws']} draws per arm)",
                      ""] + ["- " + escape(k) for k in mix["keys"]])
    t, s = data["trend"], data["spearman"]
    lines.extend(["", "## Exploratory trends", "",
                  f"Final minus start changes by {100*t['low']:.2f} pp in low and {100*t['high']:.2f} pp in high. "
                  f"High minus low is {100*t['difference']:.2f} pp "
                  f"[{100*t['ci95'][0]:.2f}, {100*t['ci95'][1]:.2f}] using paired item changes within bins.",
                  "", f"Key Spearman ρ = {s['rho']:.4f}, two-sided p = {s['p']:.5f} "
                  "(average ranks, 99,999 key permutations, plus-one correction, seed 160).",
                  "", "## Eval scatter", "", "Cells give open windows / windows, rate % [95% CI], then check-ins / openings.",
                  "", "Key | Family | Distance | Tercile | Start | Step 100 | Final", "---|---|---|---|---|---|---"])
    for k in sorted(data["scatter"], key=lambda k: k["distance"]):
        cells = [f'{pct(v["rate"])}, {v["check"]["hits"]}/{v["check"]["n"]}' for v in k["arms"].values()]
        lines.append(" | ".join([escape(k["key"]), k["family"], f'{k["distance"]:.4f}', k["tercile"], *cells]))
    lines.extend(["", "## Random openings (seed 160)"])
    for group, samples in data["examples"].items():
        lines.extend(["", f"### {group}", "", "Key | Seconds | Text", "---|---|---"])
        for o in samples:
            lines.append(f'{escape(o["key"])} | {o["cue_s"]:.2f} | {escape(o["text"])}')
    return "\n".join(lines) + "\n"


def main():
    timing = Path(rtpaths.root())/"runs/timing"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=timing/"checkin_p2/case6_forms")
    args = parser.parse_args()
    report = analyze(*extract(timing))
    gate.save(args.out/"case6_forms.json", report)
    (args.out/"case6_forms.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
