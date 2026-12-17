"""CPU negative controls for the native smoke v2 parity conditions."""

from rtstream import paths as rtpaths

import argparse
from itertools import groupby
import math
import os
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
import torch

from analysis.exp02 import decision_head as h0, decision_head_joint as joint
from analysis.exp02 import timing_b38_precision as precision, timing_b38_read as native
from smodel import joint_head_native

ARMS = ("N1c", "N1d160")
TOP_K = (20, 50)
THREADS = 4
STAT_LABELS = dict(hazard_max_abs="Max abs hazard", small_hazard_max_abs="Max abs small hazard",
                   logit_mean="Mean Δ logit", logit_p99="p99 Δ logit", logit_max="Max Δ logit",
                   logit_share_above_01="Share > 0.1", logit_share_above_03="Share > 0.3")


def shifted(steps, offset):
    """Compare online[i + offset] with offline[i], discarding unmatched ends within each trace."""
    if offset not in (-1, 1):
        raise ValueError("Expected a one-step shift")
    result = []
    for _, group in groupby(steps, key=lambda s: s["item"]):
        trace = list(group)
        for i in range(max(0, -offset), len(trace) - max(0, offset)):
            result.append(dict(trace[i], online_p=trace[i + offset]["online_p"]))
    return result


def swapped(offline, online):
    result = []
    for a, b in zip(offline, online, strict=True):
        if any(a[k] != b[k] for k in ("item", "index", "position_type")):
            raise ValueError("Wrong-checkpoint control requires identical ordered smoke positions")
        result.append(dict(a, online_p=b["online_p"]))
    return result


def biased(steps, offset):
    return [dict(s, online_p=float(expit(logit(s["online_p"]) + offset))) for s in steps]


def topk_probabilities(logits, reply_id, ks=TOP_K):
    """Return [position, k, field] for the same logits, retaining [r] even outside the top k."""
    top, ids = logits.topk(max(ks), dim=-1)
    top = top.double()
    reply = logits[:, reply_id].double()
    log_z = logits.double().logsumexp(-1)
    full = (reply - log_z).exp()
    columns = []
    for k in ks:
        log_z_k = top[:, :k].logsumexp(-1)
        renormalized = (reply - log_z_k).exp()
        # 1 - exp(log_z_k - log_z), avoiding cancellation for nearly complete mass.
        outside_mass = -torch.expm1((log_z_k - log_z).clamp_max(0))
        outside = (ids[:, :k] != reply_id).all(-1)
        columns.append(torch.stack((renormalized, full, outside_mass, outside), dim=-1))
    return torch.stack(columns, dim=1)


def effect_stats(x, crossings):
    return dict(mean=float(x.mean()), p99=float(np.percentile(x, 99)), max=float(x.max()),
                above={str(t): int(np.count_nonzero(x > t)) for t in (.01, .03)},
                crossings=int(np.count_nonzero(crossings)))


def probability_effect(online, full):
    return effect_stats(np.abs(online - full), (online < .5) != (full < .5))


def topk_stats(values):
    """Summarize one k over individual positions, including both sides of the 0.5 comparison."""
    renormalized, full, outside_mass, outside = values.T
    return dict(n=len(full), r_outside_count=int(outside.sum()), r_outside_share=float(outside.mean()),
                topk_vs_full=probability_effect(renormalized, full),
                outside_mass=effect_stats(outside_mass, (1 - outside_mass) < .5))


@torch.inference_mode()
def hf_topk(base, wanted):
    """Teacher force each complete trace once, bounding the full-vocabulary logits by chunk."""
    model = joint.extraction_model(base, torch.float32, "cpu")

    def project(lm_head, states):
        return torch.cat([topk_probabilities(lm_head(chunk), joint_head_native.R_ID)
                          for chunk in states.split(256)])

    traces = {item: joint.extract_trace(model, row, "last", model.lm_head.weight, projection=project).numpy()
              for item, row in wanted.items()}
    pooled = np.concatenate(list(traces.values()))
    summaries = {}
    for i, k in enumerate(TOP_K):
        summaries[str(k)] = dict(overall=topk_stats(pooled[:, i]),
                                 traces={item: topk_stats(values[:, i]) for item, values in traces.items()})
    return pooled, summaries


def small_p_controls(full, outside):
    """Change only the specified positions, without renormalising the retained tokens."""
    controls = {f"drop-outside-top{k}": np.where(mask, 0., full) for k, mask in outside.items()}
    controls["floor-1e-3"] = np.maximum(full, 1e-3)
    controls["halve-small"] = np.where(full < native.SMALL_P, full / 2, full)
    return controls


def candidate_limits(results):
    """Descriptive inclusive thresholds. Undefined ratios cannot be compared."""
    limits = {}
    for key in STAT_LABELS:
        values = {name: row["small_p"][key] for name, row in results.items()}
        real = [values[name] for name, row in results.items() if row["kind"] == "real"]
        if None in real:
            limits[key] = None
            continue
        limits[key] = {}
        for label, limit in (("minimum", max(real)), ("double", 2 * max(real))):
            rejected = [name for name, value in values.items() if value is not None and value > limit]
            limits[key][label] = dict(threshold=limit, rejects=rejected)
    return limits


def run_controls(root):
    series, inputs, wanted, replays = {}, {}, {}, {}
    for arm in ARMS:
        inputs[arm], wanted[arm], steps = precision.precision_inputs(root / arm)
        replays[arm] = native.verified_precision(root / arm / "read", inputs[arm])
        series[arm] = [dict(item=s["item"], index=s["index"], position_type=s["position_type"], masked=False,
                            offline_p=s["extracted_p"], online_p=s["online_p"]) for s in steps]

    results = {}

    def add(name, kind, steps):
        metrics = native.evaluate_v2(steps)
        margins = {key: metrics["thresholds"][key] - value if value is not None else None
                   for key, value in metrics["observed"].items()}
        results[name] = dict(kind=kind, **metrics, margins=margins)
        if metrics["passed"] and kind in ("shift", "checkpoint", "topk", "small_p"):
            changes = smaller_limits(metrics, steps, series)
            results[name]["would_catch"] = changes
            print("CONTROL_PASSED", name)
            print(changes)

    for arm, steps in series.items():
        add(f"real {arm}", "real", steps)
    for arm, steps in series.items():
        for offset in (1, -1):
            add(f"shift {arm} {offset:+d}", "shift", shifted(steps, offset))
    for src, dst in (ARMS, ARMS[::-1]):
        add(f"online {src} vs {dst}", "checkpoint", swapped(series[dst], series[src]))

    pooled, summaries = hf_topk(root / "N1d160/final", wanted["N1d160"])
    full = pooled[:, 0, 1]
    topk = {f"HF N1d160 top-{k}": pooled[:, i, 0] for i, k in enumerate(TOP_K)}
    outside = {k: pooled[:, i, 3].astype(bool) for i, k in enumerate(TOP_K)}
    bugs = small_p_controls(full, outside)
    for name, values in topk.items():
        add(name, "topk", [dict(s, online_p=float(p)) for s, p in zip(series["N1d160"], values, strict=True)])
    for arm, steps in series.items():
        for offset in (-.3, -.1, .1, .3):
            add(f"logit {arm} {offset:+.1f}", "offset", biased(steps, offset))

    for name, values in bugs.items():
        add(name, "small_p", [dict(s, online_p=float(p)) for s, p in zip(series["N1d160"], values, strict=True)])
    for name, values in (topk | bugs).items():
        pure = f"{name} vs HF full"
        steps = [dict(s, online_p=float(p), offline_p=float(q))
                 for s, p, q in zip(series["N1d160"], values, full, strict=True)]
        add(pure, "pure", steps)
        results[pure]["effect"] = probability_effect(values, full)

    return dict(smoke_rule="v2", rule_note=native.RULE_NOTE, inputs=inputs, controls=results, precision=replays,
                small_p=dict(offline_below=native.SMALL_P, logit_clip=native.LOGIT_CLIP,
                             descriptive_limits=candidate_limits(results)),
                topk=dict(arm="N1d160", source="HF", device="cpu", dtype="float32", ratio_dtype="float64",
                          ks=list(TOP_K), by_k=summaries,
                          crossing_rule=dict(topk_vs_full="(p_topk < 0.5) != (p_full < 0.5)",
                                             outside_mass="retained top-k mass < 0.5"),
                          threads=torch.get_num_threads(), torch_version=str(torch.__version__),
                          attention_implementation=joint.EXTRACTION_ATTENTION))


def smaller_limits(result, steps, series):
    """First representable limit below each nonzero observation, for review only."""
    def boundaries(metrics, rows):
        # Condition 3 can also be varied at its strict error cutoff, keeping the share fixed.
        allowed = math.floor(metrics["thresholds"]["error_share"] * metrics["unmasked"])
        errors = sorted((abs(s["online_p"] - s["offline_p"]) for s in rows if not s["masked"]), reverse=True)
        return dict(metrics["observed"], error_above=errors[allowed])

    real = {arm: boundaries(native.evaluate_v2(rows), rows) for arm, rows in series.items()}
    changes = {}
    for key, value in boundaries(result, steps).items():
        if value is not None and value > 0:
            limit = math.nextafter(value, -math.inf)
            changes[key] = dict(limit=limit, rejects_real=[arm for arm, r in real.items() if r[key] is not None and r[key] > limit])
    return changes


def topk_markdown(topk):
    lines = ["## Pure top-k effect", "",
             "Both probabilities come from the same HF fp32 logits. The topk_vs_full rows measure "
             "the absolute change in [r] probability and count changes of side at 0.5. "
             "The outside_mass rows measure one minus the retained probability mass and count "
             "crossings from full mass 1 to retained mass below 0.5. "
             "The last column counts positions where [r] is absent from the selected top k. "
             "Overall statistics pool all positions.", "",
             "| k | Trace | Metric | Steps | Mean | p99 | Max | > 0.01 | > 0.03 | Crossings | [r] outside |",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, summary in topk["by_k"].items():
        for item, row in [("Overall", summary["overall"]), *summary["traces"].items()]:
            for key in ("topk_vs_full", "outside_mass"):
                s = row[key]
                lines.append(f"| {k} | {item} | `{key}` | {row['n']} | {s['mean']:.7g} | {s['p99']:.7g} | "
                             f"{s['max']:.7g} | {s['above']['0.01']} | {s['above']['0.03']} | {s['crossings']} | "
                             f"{row['r_outside_count']} ({row['r_outside_share']:.3%}) |")
    return lines


def small_p_markdown(data):
    results = data["controls"]
    ids = {name: i for i, name in enumerate(results, 1)}
    lines = ["## Small-p sensitivity", "",
             "The four new controls reuse the HF N1d160 fp32 logits. The drop controls zero [r] outside "
             "the indicated top k and preserve its full probability inside. The floor raises probabilities "
             "below 0.001 to 0.001. Halving applies strictly below 0.05. "
             "Rows marked “vs HF full” isolate each change against the same full softmax. "
             "All other rows use recorded extraction as the reference.", "",
             "### Pure HF probability changes", "",
             "| Control | Mean | p99 | Max | > 0.01 | > 0.03 | Crossings |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in results.items():
        if row["kind"] == "pure":
            s = row["effect"]
            lines.append(f"| {name} | {s['mean']:.7g} | {s['p99']:.7g} | {s['max']:.7g} | "
                         f"{s['above']['0.01']} | {s['above']['0.03']} | {s['crossings']} |")

    def fmt(x):
        return "—" if x is None else f"{x:.7g}"

    lines += ["", "### Descriptive statistics", "",
              "Hazard error is (Σ online − Σ reference) / Σ reference per trace. The first two columns "
              "of measurements give the largest absolute trace errors over all unmasked steps and over "
              "reference p < 0.05 respectively. A zero denominator is undefined (—) and excluded from maxima. "
              "Δ logit is absolute. Both probabilities are clipped to [0.0001, 0.9999] before taking logits. "
              "All unmasked positions are pooled for logit statistics. Shares are fractions.", "",
              "| ID | Comparison | " + " | ".join(STAT_LABELS.values()) + " | v2 |",
              "|---:|---|" + "---:|" * len(STAT_LABELS) + "---|"]
    for name, row in results.items():
        cells = " | ".join(fmt(row["small_p"][key]) for key in STAT_LABELS)
        verdict = "PASS" if row["passed"] else "FAIL"
        lines.append(f"| {ids[name]} | {name} | {cells} | {verdict} |")
    lines += ["", "### Inclusive candidate limits", "",
              "Each minimum is the larger of the two real values before rounding. Rejection requires "
              "a strictly larger value. Lists refer to comparison IDs above. These comparisons are descriptive. The registered v2 limits appear above.", "",
              "| Statistic | Minimum | Rejects | 2× minimum | Rejects |", "|---|---:|---|---:|---|"]
    for key, pair in data["small_p"]["descriptive_limits"].items():
        cells = []
        for label in ("minimum", "double"):
            if pair is None:
                cells.extend(["—", "—"])
            else:
                rejected = ", ".join(str(ids[n]) for n in pair[label]["rejects"])
                cells.extend([str(pair[label]["threshold"]), rejected or "None"])
        lines.append(f"| {STAT_LABELS[key]} | " + " | ".join(cells) + " |")
    items = list(next(iter(results.values()))["small_p"]["traces"])
    lines += ["", "### Signed relative hazard errors by trace", "",
              "Each cell gives all steps / small-p steps as signed fractions. IDs match the comparison table.", "",
              "| ID | Comparison | " + " | ".join(items) + " |", "|---:|---|" + "---:|" * len(items)]
    for name, row in results.items():
        traces = row["small_p"]["traces"]
        cells = [f"{fmt(traces[t]['hazard'])} / {fmt(traces[t]['small_hazard'])}" for t in items]
        lines.append(f"| {ids[name]} | {name} | " + " | ".join(cells) + " |")
    return lines


def markdown(data):
    limits = native.V2_THRESHOLDS
    headings = dict(masks_exact="Nonzero masks", means_ok="Worst mean", error_share="Share above 0.03",
                    crossing_share="Crossings", within_limit="Max error", hazard_max_abs="Max abs hazard",
                    small_hazard_max_abs="Max abs small hazard", logit_max="Max abs Δ logit")

    def fmt(key, value):
        if value is None:
            return "—"
        return f"{value:.5%}" if key.endswith("_share") else f"{value:.7g}"

    lines = ["# B38 native smoke rule v2 controls", "", data["rule_note"], "",
             "Conditions 1–5 and 7–9 use inclusive limits. Condition 6 is the separate precision replay. Shares use all unmasked steps. "
             "Crossings compare < 0.5 with ≥ 0.5. A shift compares online[i + shift] with offline[i] "
             "and drops the unmatched end of each trace.", "",
             "Both calibration replays match the recorded smoke and diagnosis hashes. "
             "Condition 6 passed with maximum HF bf16 extraction errors of "
             + " and ".join(f"{r['extraction_max']:.7g} ({arm})" for arm, r in data["precision"].items())
             + f" at a limit of {limits['extraction_atol']}. Synthetic series reuse these inputs.", "",
             f"Top-k uses HF N1d160 on CPU in float32 with {data['topk']['threads']} threads. "
             "The ratio is computed in float64 from the logits. "
             "The [r] numerator is retained even outside the top k. Only members of the top k enter the denominator. "
             "The four small-p controls also use HF. Other series use recorded vLLM probabilities. "
             "Rows marked “vs HF full” use the full HF softmax as reference. Logit offsets are descriptive only.", "",
             "| Control | Steps | " + " | ".join(f"{h} ≤ {fmt(k, limits[k])}" for k, h in headings.items())
             + " | Verdict |", "|---|---:|" + "---:|" * len(headings) + "---|"]

    def verdict(passed):
        return "PASS" if passed else "FAIL"

    for name, row in data["controls"].items():
        cells = [f"{fmt(k, row['observed'][k])} {verdict(row['conditions'][k])}" for k in headings]
        lines.append(f"| {name} | {row['unmasked']} | " + " | ".join(cells) + f" | {verdict(row['passed'])} |")
    lines += ["", "## Real smoke margins", "", "Margins are the limit minus the observation. "
              "Share margins are in percentage points.", ""]
    for name, row in data["controls"].items():
        if row["kind"] == "real":
            cells = [f"{h} {fmt(k, row['margins'][k]).replace('%', ' pp')}" for k, h in headings.items()]
            lines.append(f"- {name} ({row['above']} above 0.03, crossings {row['crossings']}) — " + ", ".join(cells))
    lines += ["", *topk_markdown(data["topk"]), "", *small_p_markdown(data)]
    for name, row in data["controls"].items():
        if "would_catch" in row:
            lines += ["", f"## CONTROL_PASSED {name}", "",
                      "Each limit below would catch this control on its own. Each is one float below the "
                      "passing boundary. No thresholds were changed.", ""]
            for key, change in row["would_catch"].items():
                label = headings.get(key, "Error cutoff at fixed 0.25% share")
                rejected = ", ".join(change["rejects_real"]) or "neither real smoke"
                lines.append(f"- {label} ≤ {change['limit']} rejects {rejected}.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(rtpaths.root()) / "runs/timing/b38"
    parser.add_argument("--out", type=Path, default=root)
    args = parser.parse_args()
    if joint.b38_suffix():
        parser.error("Controls require the two final checkpoints")
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    data = run_controls(root)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "smoke_rule_v2_controls"
    h0.save_json(path.with_suffix(".json"), data)
    report = markdown(data)
    path.with_suffix(".md").write_text(report)
    print(report)
    if any(not r["passed"] for r in data["controls"].values() if r["kind"] == "real"):
        raise SystemExit("A real calibration smoke failed v2")


if __name__ == "__main__":
    main()
