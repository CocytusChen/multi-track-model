"""Full v2 keep rule and registered predictions for the head-free B38 reads."""

from rtstream import paths as rtpaths

import argparse
from collections import defaultdict
from decimal import Decimal
import os
from pathlib import Path
import random

import numpy as np

from analysis.exp02 import decision_head as h0, timing_b35_pool as pool, timing_b38_read as native
from scripts import timing_rl_gate as gate


def metrics(candidate, scores, contexts):
    punct = [r for r in scores if gate.punctuated(r["suite"], contexts[r["suite"], r["id"]]["spec"])]
    n = len(punct)
    values = {k: 100 * candidate[k]["rate"] for k in gate.FULL_RULES if not k.startswith("punct_")}
    values.update(punct_too_late=100 * sum(bool(r["too_late"]) for r in punct) / n,
                  punct_no_reply=100 * sum(not r["openings"] for r in punct) / n,
                  too_late=100 * candidate["too_late"]["rate"])
    return dict(rule_comparison=gate.comparison(), values=values, failed=gate.failures(values), keep_rule=gate.render(values, n))


def saved_pair(directory, contexts, seeds, header="", *, clustered=False):
    source = directory / "vs_timing_w2"
    report = h0.read_json(source / "report.json")
    if report.get("detector") != "v2":
        raise ValueError(f"{directory} needs detector v2")
    expected = {(suite, sid, seed) for suite, sid in contexts for seed in seeds}
    grouped = defaultdict(lambda: defaultdict(list))
    for row in gate.saved_scores(source / "candidate.jsonl"):
        suite, sid = row["suite"], row["id"]
        expected.remove((suite, sid, row["seed"]))
        item = grouped[suite, sid] if clustered else grouped[sid]
        item["episodes"].append(row)
        if gate.punctuated(suite, contexts[suite, sid]["spec"]):
            item["punct_too_late"].append(row["too_late"])
            item["punct_no_reply"].append(not row["openings"])
    if expected:
        raise ValueError(f"{directory} misses {len(expected)} scores")
    scores = [row for item in grouped.values() for row in item["episodes"]]
    result = metrics(pool.ev.aggregate(scores), scores, contexts)
    result["keep_rule"] = header + result["keep_rule"]
    if not gate.matches_receipt(directory / "keep_rule.txt", result["values"],
                                sum(len(g["punct_too_late"]) for g in grouped.values()),
                                header):
        raise ValueError(f"{directory} keep rule differs from v2 scores")
    return result, grouped


def comparison(registered, observed):
    lines = ["| Metric % | Offline bias 0 | Read |", "|---|---:|---:|"]
    for title, key, read_key in (("Too early", "too_early", "too_early"), ("Raw mid", "mid_uncorrected", "mid_sentence"),
                                 ("Mid ×1.64", "mid_x1_64", "mid_sentence"), ("Too late", "too_late", "too_late")):
        lines.append(f"| {title} | {registered[key]:.4f} | {observed[read_key]:.4f} |")
    return "\n".join(lines) + "\n\nToo late here covers all items. The keep rule uses punctuated items.\n"


BOOT_SEED = "n1d160/confirm"
REPLICATES = 10_000
POOL_NOTE = ("The pool mixes top-20 decode (s0, s1) with exact decode (s2, s3). "
             "The predicted truncation effect on mid is +0.036 pt "
             "(runs/timing/b38/topkdrop/topk_predicted_gates.json).")


def confirmation_mid(legacy, exact):
    """Sample suite × item clusters once per replicate, preserving every seed in each cluster."""
    if not exact or exact.keys() != legacy.keys():
        raise ValueError("Confirmation needs matching suite × item clusters")

    def counts(pair, key):
        flags = [r["mid_sentence"] for r in pair[key]["episodes"] if r["mid_sentence"] is not None]
        return sum(flags), len(flags)

    keys = sorted(exact)
    fresh = np.array([counts(exact, k) for k in keys])
    pooled = fresh + np.array([counts(legacy, k) for k in keys])
    clusters = np.stack([fresh, pooled], axis=1)
    rng = random.Random(BOOT_SEED)
    draws = np.empty((REPLICATES, 2))
    for i in range(REPLICATES):
        sample = clusters[rng.choices(range(len(keys)), k=len(keys))].sum(axis=0)
        draws[i] = 100 * sample[:, 0] / sample[:, 1]
    result = {}
    for j, (name, totals) in enumerate(zip(("s23", "pooled"), clusters.sum(axis=0), strict=True)):
        flags, n = map(int, totals)
        result[name] = dict(flagged=flags, eligible=n, value=100 * flags / n,
                            ci=np.percentile(draws[:, j], [2.5, 97.5]).tolist())
    return result


def confirmation_verdict(values, mid):
    failed = gate.failures(values)
    bar = gate.FULL_RULES["mid_sentence"][1]
    # Apply the same keep rule as the primary. Pool and excess use unrounded counts.
    if not failed and mid["pooled"]["value"] <= bar:
        return "CONFIRMED"
    if failed == ["mid_sentence"]:
        # Decimal comparisons preserve equality at a printed decimal half-width.
        low, high = (Decimal(str(x)) for x in mid["s23"]["ci"])
        excess = Decimal(str(mid["s23"]["value"])) - Decimal(str(bar))
        if 0 < excess < (high - low) / 2:
            return "AT THE BAR (not a pass)"
    return "NOT CONFIRMED"


def read_header(directory, registration):
    header = registration.get("qualification_header", "")
    header = header + "\n" if header else ""
    if registration.get("decode") == "exact_r" or registration.get("smoke_rule") == "v2" or (
            directory / "keep_rule.txt").read_text().startswith(header + "Native [r] misses"):
        totals = native.read_misses(directory, registration.get("decode") == "exact_r")
        return header + native.miss_header(totals) + "\n", totals
    # Archived v1 gates predate miss-rate headers.
    return header, None


def confirmation_report(root, registration, contexts):
    """Write only in the exact confirmation directory, including on a failed confirmation."""
    if not native.across_decode(root):
        raise ValueError("Exact confirmation after legacy requires B38_CONFIRM_ACROSS_DECODE=1")
    primary, dest = root / "read", root / "read_exact_s23"
    _, registered = native.read_target(root, registration)
    if (h0.read_json(dest / "prediction.json") != registered or
            (dest / "full.DONE").read_text().strip() != registered["model_sha256"]):
        raise ValueError("Incomplete or mismatched exact confirmation")
    legacy = h0.read_json(primary / "prediction.json")
    legacy_header, _ = read_header(primary, legacy)
    header, totals = read_header(dest, registered)
    old, pair01 = saved_pair(primary, contexts, (0, 1), legacy_header, clustered=True)
    fresh, pair23 = saved_pair(dest, contexts, (2, 3), header, clustered=True)
    mid = confirmation_mid(pair01, pair23)
    verdict = confirmation_verdict(fresh["values"], mid)
    disclosure = native.preregistration()[0].decode("utf-8").split(
        "## Disclosure (verbatim in the report)")[1].strip()
    result = dict(rule_comparison=gate.comparison(), arm=root.name, detector="v2", registration=registered, decision=verdict,
                  columns=dict(s01=old, s23=fresh), mid=mid, rule_log=totals, pool_note=POOL_NOTE,
                  bootstrap=dict(seed=BOOT_SEED, replicates=REPLICATES, cluster="suite × item",
                                 interval="95% percentile"), disclosure=disclosure)
    lines = ["# N1d160 exact confirmation", "", verdict, "",
             "The legacy primary passed. The primary confirmation criterion uses the exact s2+s3 keep rule alone. "
             f'rule_comparison: "{gate.comparison()}". The pooled rate and CI comparison '
             "use unrounded percentages.",
             "", "| Full v2 keep rule (%) | Legacy s0+s1 | Exact s2+s3 |", "|---|---:|---:|"]
    for key, (op, limit) in gate.FULL_RULES.items():
        cells = [f"{c['values'][key]:.4f}" + (" FAIL" if key in c["failed"] else "") for c in (old, fresh)]
        lines.append(f"| {key} {op} {limit} | " + " | ".join(cells) + " |")
    lines += ["", POOL_NOTE, "", "Mid uses summed flagged / eligible counts. "
              "95% percentile intervals resample suite × item clusters with all seeds together "
              f"({REPLICATES:,} replicates, seed `{BOOT_SEED}`).", "",
              "| Mid | Flagged | Eligible | Rate (%) | 95% CI (%) |", "|---|---:|---:|---:|---:|"]
    for name, label in (("s23", "Exact s2+s3"), ("pooled", "Pooled s0–s3")):
        m = mid[name]
        lines.append(f"| {label} | {m['flagged']} | {m['eligible']} | {m['value']:.6f} | "
                     f"[{m['ci'][0]:.6f}, {m['ci'][1]:.6f}] |")
    lines += ["", disclosure]
    text = header + "\n".join(lines) + "\n"
    h0.save_json(dest / "b38report.json", result)
    (dest / "b38report.md").write_text(text)
    print(text)
    return result


def report(timing, arm, amendment=None):
    root = timing / "b38" / arm
    registration = native.prediction(root, amendment)
    suites = pool.eval_paths(timing.parents[1])
    contexts = {(x["dataset"], x["spec"]["id"]): x for x in pool.rows(timing / "b18/replanned/eval_context.jsonl")
                if x["dataset"] in suites}
    if native.across_decode(root):
        return confirmation_report(root, registration, contexts)
    name = "read"
    if os.getenv("RT_EXACT_R") == "1":
        name, registered = native.read_target(root, registration)
        record = None
    else:
        registered, record = native.verified_read(root / name, registration)
    primary = root / name
    confirmation = root / (name + "_s23")
    pairs, columns = [], {}
    for name, directory, seeds in (("s01", primary, (0, 1)), ("s23", confirmation, (2, 3))):
        marker = directory / "full.DONE"
        if name == "s23" and not marker.exists():
            break
        if marker.read_text().strip() != registered["model_sha256"] or h0.read_json(
                directory / "prediction.json") != registered:
            raise ValueError("Read does not match registered native prediction")
        header, totals = read_header(directory, registered)
        columns[name], pair = saved_pair(directory, contexts, seeds, header)
        if totals:
            columns[name]["rule_log"] = totals
        pairs.append(pair)
        observed = comparison(registered["predicted"], columns[name]["values"])
        (directory / "predicted_vs_observed.md").write_text(header + observed)
    decision = "PRIMARY FAIL" if columns["s01"]["failed"] else "PRIMARY PASS"
    result = dict(rule_comparison=gate.comparison(), arm=arm, detector="v2", registration=registered, columns=columns, decision=decision)
    if "label" in registered:
        result["label"] = registered["label"]
    if len(pairs) == 2:
        pooled = pool.summarize(*pairs)
        values = pool.gate_values(pooled)
        columns["pooled"] = dict(rule_comparison=gate.comparison(), values=values, failed=gate.failures(values),
                                 keep_rule=gate.render(values, pooled["punct_no_reply"]["n"]))
        result["pooled_mid"] = pooled["mid_sentence"]
        result["decision"], result["reason"] = pool.claim(columns["s23"]["values"], pooled["mid_sentence"])
    columns["A_rqb s01"], _ = saved_pair(timing / "b35/b36a/rescore/s01", contexts, (0, 1))
    # The original B30 receipt predates v2. Re-score its unchanged dumps in memory.
    candidate, scores = gate.replay(timing / "b30/read", timing.parents[1], contexts, "v2")
    columns["BT s01"] = metrics(candidate, scores, contexts)
    lines = [f"# {arm} bias-zero read", "", f'rule_comparison: "{gate.comparison()}"', "", f"**{result['decision']}**", result.get("reason", ""),
             "", "| Full v2 keep rule (%) | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    for key, (op, limit) in gate.FULL_RULES.items():
        values = [f"{c['values'][key]:.4f}" + (" FAIL" if key in c["failed"] else "") for c in columns.values()]
        lines.append(f"| {key} {op} {limit} | " + " | ".join(values) + " |")
    for name in ("s01", "s23"):
        if name in columns:
            lines += ["", f"## Predicted and observed {name}", "",
                      comparison(registered["predicted"], columns[name]["values"])]
    if record:
        lines.append(f"Smoke exception approved by {record['approved_by']} at maximum error "
                     f"{record['observed_max_error']:.6g}. {record['reason']}")
        result["smoke_acceptance"] = record
    header = registered.get("qualification_header", "")
    header = header + "\n" if header else ""
    for name, column in columns.items():
        if "rule_log" in column:
            header += name + " " + native.miss_header(column["rule_log"]) + "\n"
    text = header + "\n".join(lines) + "\n"
    h0.save_json(primary / "b38report.json", result)
    (primary / "b38report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=native.QUERIES)
    report(Path(rtpaths.root()) / "runs/timing", parser.parse_args().arm, native.amendment_from_env())
