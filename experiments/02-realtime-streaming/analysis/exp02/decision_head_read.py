"""Restricted read of a trained last-layer decision head (B35f and B36)."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from analysis.exp02 import decision_head as h0, decision_head_arrival as arrival
from analysis.exp02 import decision_head_check_r as check, decision_head_joint as joint
from analysis.exp02.decision_head_h1 import POSITION_TYPES, PROBE
from analysis.exp02.decision_head_restricted import settings
from rtstream.decision_head_h1 import load_head


def difference(recorded, causal, types):
    lost = recorded & ~causal
    n = int(recorded.sum())
    return dict(offline_queries=n, masked=int(lost.sum()), share=int(lost.sum()) / n if n else None,
                by_type=dict(Counter(types[lost].tolist())), added=int((causal & ~recorded).sum()))


def sweep(args, dest, arm=None):
    start = time.monotonic()
    features = arrival.Features(args)
    jobs = {}
    for name in dict.fromkeys(["A_cap_rb", "A_rqb", arm]):
        if not name:
            continue
        job = joint.completed_extraction(args, features.job, name)
        if job is None:
            if name == "A_rqb" and name != arm:
                print("Skipping A_rqb pending completed extraction")
                continue
            raise ValueError(f"No completed extraction for {name}")
        jobs[name] = job
    frozen = args.run / "h1b/fit_cap"
    references = {"Frozen BT A": frozen / "mlp-hidden/head.pt", "B34d oracle": frozen / "oracle-timing/head.pt"}
    data, logits, paths = joint.score_logits(args, features, jobs, references=references,
                                            position_manifest=args.run / "positions.jsonl.gz")
    cohorts, items, types = check.query_cohorts(args.run, data)
    causal, differences = {}, {}
    for source, (keep, local, recorded) in cohorts.items():
        labels = data["type"][keep]
        causal[source] = query = local["position_type"] != POSITION_TYPES.index("mid_thought")
        real = local["target"] != PROBE
        differences[source] = dict(all=difference(recorded, query, labels),
                                   listening=difference(recorded[real], query[real], labels[real]))
        print(source, differences[source])
    reports = check.sweep(cohorts, items, logits, paths, jobs, causal=causal)
    result = dict(position_types=types, schedules=reports, differences=differences, jobs=jobs,
                  manifest_sha256=features.job["manifest_sha256"], wall_seconds=time.monotonic() - start)
    dest.mkdir(parents=True, exist_ok=True)
    h0.save_json(dest / "gates.json", result)
    (dest / "gates.md").write_text(check.gates_markdown(result, title="B35f gate sweeps", raw_mid=True))
    summary = check.summary_markdown(reports, title="B35f recorded and causal gates", raw_mid=True)
    diff = differences["rollout"]["all"]
    summary += (f"\nOn held-out BT rollouts the causal rule masks {diff['masked']:,} of "
                f"{diff['offline_queries']:,} recorded query points ({diff['share']:.4%}, including probes). "
                f"Recorded types of masked points are {diff['by_type']}.\n")
    (dest / "summary.md").write_text(summary)
    print(summary)
    return result


# Full-read percentages, including the additional absorption check in timing_rl_gate.py --full.
KEEP_RULE = {
    "null_violation": ["<=", 2.8], "mid_sentence": ["<=", 5.3], "too_early": ["<=", 16.8],
    "punct_too_late": ["<=", 22.8], "punct_no_reply": ["<=", 3.0], "gsm8k": [">=", 71.2],
    "corr": [">=", 70.5], "dolly": [">=", 59.7], "absorption_strict": [">=", 49.8],
}
FOLDED = "head_folded_restricted.pt"
PREDICTED = ("too_early", "mid_uncorrected", "mid", "too_late", "post_r_wake")


def operating_point(table, arm, bias):
    label = f"Trained {arm}"
    if bias is None:
        bias = table["schedules"]["restricted"][label]["first_post_r_bias"]
    report = table["schedules"]["causal_restricted"][label]
    if report["head_sha256"] != table["jobs"][arm]["head_sha256"]:
        raise ValueError("Sweep and extraction used different heads")
    for point in report["operating_points"]:
        if point["source"] == "rollout" and point["bias"] == bias:
            return point
    raise ValueError(f"No causal rollout prediction for {arm} at bias {bias}")


def fold(root, table, bias=None):
    """Freeze a single operating point without changing the original B35 gate artifacts."""
    return register(root, table["jobs"][root.name], operating_point(table, root.name, bias))


def fold_candidate(args, arm, bias):
    """Score only the pre-selected causal rollout point. No offline gate selects the bias."""
    features = arrival.Features(args)
    job = joint.completed_extraction(args, features.job, arm)
    if job is None:
        raise ValueError(f"No completed extraction for {arm}")
    data, logits, _ = joint.score_logits(args, features, {arm: job}, references={},
                                         position_manifest=args.run / "positions.jsonl.gz")
    cohorts, items, _ = check.query_cohorts(args.run, data)
    keep, local, _ = cohorts["rollout"]
    query = local["position_type"] != POSITION_TYPES.index("mid_thought")
    point = arrival.score(local, logits[f"Trained {arm}"][keep], items["rollout"], bias, query=query)
    return register(args.out / arm, job, point, mid_factor=1.64)


def register(root, job, point, *, mid_factor=None):
    arm = root.name
    predicted = {k: point["metrics"][k] for k in PREDICTED}
    if mid_factor is not None:
        predicted["mid"] = mid_factor * predicted["mid_uncorrected"]
    path, dest = root / "head.pt", root / FOLDED
    digest = h0.sha256(path)
    if digest != job["head_sha256"] or h0.sha256(root / "final/DONE") != job["checkpoint_receipt_sha256"]:
        raise ValueError("The sweep belongs to a different body or head")
    out = root / "read_restricted"
    out.mkdir(exist_ok=True)
    registration = out / "prediction.json"
    if dest.exists() or registration.exists() or (out / "eval").exists():
        raise FileExistsError("Refusing to overwrite an existing restricted head or read")
    head, _ = load_head(path, deploy=True)
    with torch.no_grad():
        head[-1].bias.add_(point["bias"])
    joint.save_head(dest, head, "last", bias=point["bias"], run_arm=arm, schedule="restricted",
                    features=job, head_sha256=digest, predicted=predicted)
    prediction = dict(arm=arm, bias=point["bias"], schedule="restricted", source="BT rollout",
                      head_sha256=h0.sha256(dest), source_head_sha256=digest, features=job,
                      predicted=predicted, keep_rule=KEEP_RULE)
    if mid_factor is not None:
        prediction.update(mid_factor=mid_factor, diagnostic_only=True)
    h0.save_json(registration, prediction)
    return prediction


def restricted_smoke(out, prediction, *, diagnose=False):
    """Keep mask failures observable during diagnosis, but never accept or resume with one."""
    raw = (out / "smoke.json").read_bytes()
    smoke = json.loads(raw)
    digest = prediction["head_sha256"]
    traces = smoke["traces"]
    if (not isinstance(smoke["passed"], bool) or smoke["head_sha256"] != digest
            or smoke["features"] != prediction["features"] or smoke["schedule"] != "restricted" or len(traces) != 5
            or not any(t["masked"] > 0 for t in traces)
            or any(t["masked"] < 0 or (not diagnose and t["masked_nonzero"] != 0) for t in traces)):
        raise ValueError("Read requires matching restricted smoke with exact-zero masks")
    receipt = out / "h1_head.sha256"
    if receipt.exists():
        if receipt.read_text().strip() != digest:
            raise ValueError("Resume markers belong to a different head")
    elif (out / "eval").exists():
        raise ValueError("Cannot resume without a head receipt")
    return smoke, hashlib.sha256(raw).hexdigest()


def smoke_errors(smoke, limit):
    traces = smoke["traces"]
    maxima = [t["max_error"] for t in traces]
    means = {t["item"]: t["mean_error"] for t in traces}
    if (len(means) != len(traces) or type(limit) not in (int, float) or not math.isfinite(limit)
            or any(not math.isfinite(x) or x < 0 for x in [*maxima, *means.values()])):
        raise ValueError("Invalid restricted smoke errors or limit")
    observed = max(maxima)
    if observed > limit:
        raise ValueError(f"Restricted smoke max error {observed} exceeds limit {limit}")
    return observed, means


def accept_smoke(root, bias=None, *, approved_by, reason, max_error_limit, diagnosis=None):
    if not approved_by or not approved_by.strip() or not reason or not reason.strip() or max_error_limit is None:
        raise ValueError("accept-smoke requires --approved-by, --reason and --max-error-limit")
    prediction = preflight(root, bias, smoke_required=False)
    out = root / "read_restricted"
    smoke, sha = restricted_smoke(out, prediction)
    observed, means = smoke_errors(smoke, max_error_limit)
    record = dict(smoke_sha256=sha, head_sha256=prediction["head_sha256"], approved_by=approved_by,
                  reason=reason, observed_max_error=observed, trace_mean_errors=means,
                  max_error_limit=max_error_limit, accepted_at_utc=datetime.now(timezone.utc).isoformat())
    if diagnosis is not None:
        raw = Path(diagnosis).read_bytes()
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("smoke_sha256") != sha:
            raise ValueError("Diagnosis smoke_sha256 does not match the current smoke")
        if data.get("head_sha256") != prediction["head_sha256"]:
            raise ValueError("Diagnosis head_sha256 does not match the current head")
        conditions = data.get("conditions")
        if not isinstance(conditions, dict) or conditions.get("auto_accept") is not True:
            raise ValueError("Diagnosis requires conditions.auto_accept to be true")
        record.update(diagnosis_sha256=hashlib.sha256(raw).hexdigest(),
                      diagnosis_histogram=data["histogram"], diagnosis_outliers=data["outliers"],
                      diagnosis_conditions=conditions)
    payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with (out / "smoke_acceptance.json").open("x") as f:
        f.write(payload)
    return record


def verified_smoke(out, prediction):
    smoke, sha = restricted_smoke(out, prediction)
    if smoke["passed"] is True:
        return smoke, None
    path = out / "smoke_acceptance.json"
    if not path.exists():
        raise ValueError("Read requires a passing restricted smoke or recorded acceptance")
    record = h0.read_json(path)
    if record["smoke_sha256"] != sha or record["head_sha256"] != prediction["head_sha256"]:
        raise ValueError("Restricted smoke acceptance belongs to a different smoke or head")
    required = ("approved_by", "reason", "accepted_at_utc")
    if not all(isinstance(record.get(k), str) and record[k].strip() for k in required):
        raise ValueError("Incomplete restricted smoke acceptance")
    observed, means = smoke_errors(smoke, record["max_error_limit"])
    if record["observed_max_error"] != observed or record["trace_mean_errors"] != means:
        raise ValueError("Restricted smoke acceptance differs from observed errors")
    if "diagnosis_sha256" in record:
        # Confirmation reads can link back to the original acceptance receipt.
        for directory in {out, path.resolve().parent}:
            diagnosis = directory / "smoke_diagnosis.json"
            if diagnosis.exists() and h0.sha256(diagnosis) != record["diagnosis_sha256"]:
                raise ValueError("Restricted smoke diagnosis differs from the accepted SHA-256")
    return smoke, record


def preflight(root, bias=None, *, smoke_required=True):
    out = root / "read_restricted"
    prediction = h0.read_json(out / "prediction.json")
    digest = h0.sha256(root / FOLDED)
    _, saved = load_head(root / FOLDED, deploy=True)
    job = prediction["features"]
    if (prediction["head_sha256"] != digest or prediction["arm"] != root.name or saved["run_arm"] != root.name
            or prediction["schedule"] != "restricted" or saved["schedule"] != "restricted"
            or saved["bias"] != prediction["bias"] or (bias is not None and bias != saved["bias"])
            or job != saved["features"] or prediction["keep_rule"] != KEEP_RULE
            or prediction["predicted"] != saved["predicted"] or set(prediction["predicted"]) != set(PREDICTED)
            or not (prediction["source_head_sha256"] == saved["head_sha256"] == job["head_sha256"]
                    == h0.sha256(root / "head.pt"))
            or job["checkpoint_receipt_sha256"] != h0.sha256(root / "final/DONE")):
        raise ValueError("Prediction differs from the requested arm, bias, schedule or weights")
    if smoke_required:
        verified_smoke(out, prediction)
    return prediction


def confirmation_dir(root, prediction, *, candidate=False):
    from analysis.exp02.timing_b35_pool import HEAD

    original = root / "read_restricted"
    out = root / "read_restricted_s23" if candidate else root.parent / "b35h_checks/read_restricted_s23"
    digest = prediction["head_sha256"]
    if not candidate and (root.name != "A_rqb" or digest != HEAD):
        raise ValueError("B35 confirmation requires A_rqb")
    if prediction["bias"] != 0 or (original / "full.DONE").read_text().strip() != digest:
        raise ValueError("Confirmation needs the completed bias-zero read of the same head")
    if out.is_symlink() or out.parent.is_symlink():
        raise ValueError("Confirmation requires a separate directory")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "eval").exists():
        verified_smoke(out, prediction)
    for name in ("prediction.json", "smoke.json", "smoke_acceptance.json", "h1_head.sha256"):
        source, link = original / name, out / name
        if candidate and name == "smoke_acceptance.json" and not source.exists():
            if link.exists() or link.is_symlink():
                raise ValueError("Unexpected confirmation acceptance")
            continue
        if not source.is_file():
            raise FileNotFoundError(source)
        if not link.is_symlink() and not link.exists():
            link.symlink_to(source.resolve())
        if not link.samefile(source):
            raise ValueError(f"Confirmation receipt differs from original: {name}")
    return out


def compare(out, prediction):
    candidate = h0.read_json(out / "vs_timing_w2/report.json")["candidate"]
    p = prediction["predicted"]
    observed = {key: 100 * candidate[key]["rate"] for key in ("too_early", "mid_sentence", "too_late")}
    ratio = observed["mid_sentence"] / p["mid_uncorrected"] if p["mid_uncorrected"] else None
    lines = [f"# {prediction['arm']} restricted read at bias {prediction['bias']:+g}", "",
             "| Metric (%) | Predicted | Observed |", "|---|---:|---:|"]
    if out.name == "read_restricted_s23":
        lines[0] += " (s2 + s3)"
    conversion = prediction.get("mid_factor", 1.6)
    for title, key, actual in (("Too early", "too_early", "too_early"), ("Mid raw", "mid_uncorrected", "mid_sentence"),
                               (f"Mid ×{conversion}", "mid", "mid_sentence"), ("Too late", "too_late", "too_late")):
        lines.append(f"| {title} | {p[key]:.4f} | {observed[actual]:.4f} |")
    factor = f"{ratio:.4f}" if ratio is not None else "undefined (zero raw mid)"
    lines += ["", f"Observed mid / predicted raw mid = {factor}. The registered factor is {conversion}.",
              "Too late uses the overall read rate. The keep rule uses punctuated items."]
    if (out / "smoke_acceptance.json").exists():
        smoke, record = verified_smoke(out, prediction)
        if record:
            worst = max(smoke["traces"], key=lambda t: t["max_error"])
            lines += ["", "## Restricted smoke deviation", "",
                      f"Max query error {worst['max_error']} on {worst['item']} exceeded the "
                      f"registered tolerance of {smoke['absolute_tolerance']}. Masks were exact.",
                      f"{record['approved_by']} accepted a limit of {record['max_error_limit']} "
                      f"on {record['accepted_at_utc']}. {record['reason']}"]
    text = "\n".join(lines) + "\n"
    (out / "predicted_vs_observed.md").write_text(text)
    print(text)
    return ratio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("causal", "fold", "smoke-restricted", "smoke-diagnose",
                                          "accept-smoke", "verify", "compare"))
    parser.add_argument("arm", nargs="?")
    parser.add_argument("--run-root", type=Path, help="Candidate run root for the fixed bias-zero read")
    parser.add_argument("--bias", type=float)
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--approved-by")
    parser.add_argument("--reason")
    parser.add_argument("--max-error-limit", type=float)
    parser.add_argument("--diagnosis", type=Path)
    options = parser.parse_args()
    if options.diagnosis is not None and options.phase != "accept-smoke":
        parser.error("--diagnosis is only for accept-smoke")
    if options.confirmation and options.phase not in ("verify", "compare"):
        parser.error("--confirmation is only for verify and compare")
    args = settings(Path(rtpaths.root()) / "runs/timing")
    if options.run_root:
        if options.phase == "causal" or options.bias != 0:
            parser.error("--run-root requires a fixed --bias 0 read")
        args.out = options.run_root
    dest = args.out / "b35f_checks/causal"
    if options.arm and joint.run_arm(options.arm) != "A":
        parser.error("The read requires a last-layer A arm directory")
    if options.phase == "causal":
        torch.set_num_threads(4)
        table = sweep(args, dest, options.arm)
        if options.arm or options.bias is not None:
            point = operating_point(table, options.arm or "A_cap_rb", options.bias)
            print(point["row"], point["bias"], {k: point["metrics"][k] for k in PREDICTED})
        return
    if not options.arm:
        parser.error("An arm directory is required")
    root = args.out / options.arm
    out = root / "read_restricted"
    if options.phase == "fold":
        if options.run_root:
            print(fold_candidate(args, options.arm, options.bias))
        else:
            print(fold(root, h0.read_json(dest / "gates.json"), options.bias))
        return
    diagnose = options.phase == "smoke-diagnose"
    smoke = options.phase == "smoke-restricted" or diagnose
    try:
        if options.phase == "accept-smoke":
            print(accept_smoke(root, options.bias, approved_by=options.approved_by, reason=options.reason,
                               max_error_limit=options.max_error_limit, diagnosis=options.diagnosis))
            return
        prediction = preflight(root, options.bias, smoke_required=not smoke)
        if diagnose:
            original_smoke, sha = restricted_smoke(out, prediction, diagnose=True)
            if original_smoke["passed"]:
                raise ValueError("smoke-diagnose requires a failing smoke.json")
        if options.confirmation:
            out = confirmation_dir(root, prediction, candidate=bool(options.run_root))
    except (FileNotFoundError, FileExistsError, KeyError, ValueError) as error:
        parser.error(f"Restricted read precondition failed: {error}")
    if smoke:
        from rtstream import vllm_decision_head_h1 as hook

        original = joint.h1_fit.feature_manifest(args.run, args.base)
        job = joint.completed_extraction(args, original, options.arm)
        if job != prediction["features"]:
            raise ValueError("Smoke requires the swept trained features")
        os.environ.update(RT_DECISION_HEAD=str(root / FOLDED), RT_DECISION_QUERY="restricted")
        positions = args.run / "positions.jsonl.gz"
        if diagnose:
            hook.smoke_diagnose(root, root / "final", job, original=original_smoke,
                                smoke_sha256=sha, positions_path=positions)
        else:
            hook.smoke(root, root / "final", job, positions_path=positions, receipt=out / "smoke.json")
    elif options.phase == "compare":
        compare(out, prediction)
    else:
        print(prediction["head_sha256"])


if __name__ == "__main__":
    main()
