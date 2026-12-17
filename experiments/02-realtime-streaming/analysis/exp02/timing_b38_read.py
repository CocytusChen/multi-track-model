"""B38 bias-zero preflight and native parity. Run smoke, smoke-precision, then read.

Smoke rule v2 thresholds were calibrated on the N1c and N1d160 smokes after seeing them; their passing is by construction, not evidence. Top-k renormalisation (k = 20, 50) and dropping [r] outside the top 50 pass rules 1-9 on the calibration traces; their measured pure effects are <= 1.8% of small-p hazard, <= 0.013 in p, no 0.5 crossings.
"""

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_vllm

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from itertools import groupby
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace

import numpy as np
from scipy.special import expit, logit
import torch

from analysis.exp02 import decision_head as h0, decision_head_joint as joint, decision_head_read as read
from analysis.exp02 import timing_b38_gates as gates
from analysis.exp02.decision_head_h1 import POSITION_TYPES, PROBE
from analysis.exp02.rl_eot_calibration import rows
from rtstream.drivers.common import banned_ids
from rtstream.drivers.event import LOGPROBS_MODE
from rtstream.drivers.steprule import StepRequest, content_temperature, native_restriction, native_split, score_options
from rtstream.format import Ids
from scripts import timing_rl_gate as gate
from smodel.joint_head_native import N1D_CANDIDATES, QUERIES, R_ID


AMENDMENT_PATH = Path("frozen/n1c_amended_qualification.json")
AMENDMENT_SHA256 = "943eba8a75a71f4b00bca4645a0cbbdb67a6d0f645c4795fadeb0ac6a5613ac9"
# The original path at 0d837c4 is part of the historical receipts.
AMENDMENT_ARCHIVE_PATH = Path("docs/exp02/b38/n1c_amended_qualification.json")
AMENDMENT_ARCHIVE_SHA256 = "48c259f6e035348267581e6bd8470193024057a5ffd6d7229bcb68385056be39"
WAIVABLE = {"single_isolated", "threshold_side", "within_limit"}
RULE_NOTE = ("Smoke rule v2 thresholds were calibrated on the N1c and N1d160 smokes after seeing them; "
             "their passing is by construction, not evidence. "
             "Top-k renormalisation (k = 20, 50) and dropping [r] outside the top 50 pass rules 1-9 on the calibration traces; "
             "their measured pure effects are <= 1.8% of small-p hazard, <= 0.013 in p, no 0.5 crossings.")
SMALL_P = .05
LOGIT_CLIP = 1e-4
V2_THRESHOLDS = dict(masks_exact=0, means_ok=.003, error_share=.0025, crossing_share=.001, within_limit=.09,
                     error_above=.03, crossing_at=.5, extraction_atol=.001, hazard_max_abs=.05,
                     small_hazard_max_abs=.14, logit_max=.68, small_p_below=SMALL_P, logit_clip=LOGIT_CLIP)


def amendment_from_env():
    path, digest = os.getenv("B38_AMENDMENT"), os.getenv("B38_AMENDMENT_SHA256")
    if path is None and digest is None:
        return None
    if not path or not digest:
        raise ValueError("B38_AMENDMENT and B38_AMENDMENT_SHA256 must be supplied together")
    return Path(path), digest


def amended_qualification(amendment, arm, mode, job, metrics, failed):
    path, expected = amendment
    path = Path(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected:
        raise ValueError("Amendment sha256 differs from B38_AMENDMENT_SHA256")
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise ValueError("Amendment must be a JSON object")
    for key, value in dict(arm=arm, schedule=mode, bias=0, model_sha256=job["model_sha256"],
                           manifest_sha256=job["manifest_sha256"]).items():
        if record.get(key) != value or isinstance(record.get(key), bool):
            raise ValueError(f"Amendment {key} does not match the bias-zero extraction and gates")
    if record.get("bias_zero_metrics") != metrics:
        raise ValueError("Amendment bias_zero_metrics differ from current gates")
    if record.get("decided_after_gates") is not True:
        raise ValueError("Amendment decided_after_gates must be true")
    if record.get("label") != "amended-qualification read":
        raise ValueError("Invalid amendment label")
    if digest not in (AMENDMENT_SHA256, AMENDMENT_ARCHIVE_SHA256):
        raise ValueError("Amendment must match a frozen N1c digest")
    registered_path = AMENDMENT_ARCHIVE_PATH if digest == AMENDMENT_ARCHIVE_SHA256 else AMENDMENT_PATH
    header = f"AMENDED-QUALIFICATION READ (decided after seeing gates; see {registered_path})"
    return dict(qualification="amended", label=record["label"], amendment_path=str(registered_path),
                amendment_sha256=digest, qualification_header=header, failed_gates=failed,
                original_rule=record["original_rule"], amended_rule=record["amended_rule"],
                decided_after_gates=True, decided_by=record["decided_by"], rationale=record["rationale"])


def prediction(root, amendment=None):
    arm, timing = root.name, root.parent.parent
    if arm in N1D_CANDIDATES and amendment is not None:
        raise ValueError(f"{arm} has no amendment path")
    args = SimpleNamespace(out=root.parent, run=timing / "b34", base=timing / "b30/sft_bt_s0/final")
    original = joint.h1_fit.feature_manifest(args.run, args.base)
    job = joint.completed_extraction(args, original, arm, native=True)
    table = h0.read_json(root.parent / f"b38gates{joint.b38_suffix()}.json")
    mode = QUERIES[arm]
    report = table["schedules"][mode][arm]
    point = report["bias_zero"]
    if (job is None or job != table["jobs"][arm] or table["manifest_sha256"] != job["manifest_sha256"]
            or point["bias"] != 0 or point not in report["operating_points"]):
        raise ValueError("Bias-zero gates do not match the extracted native checkpoint")
    qualification = dict(qualification="pre-registered")
    if arm in N1D_CANDIDATES:
        from analysis.exp02 import timing_b38_reopen as reopen

        progress = reopen.heldout_results(root.parent, table["jobs"])
        if progress != table.get("r_progress") or not reopen.progress_gate(progress["arms"], arm):
            raise ValueError(f"{arm} DOES NOT QUALIFY on held-out R_progress")
        spurious = point["r_spurious"]
        if spurious["bt_pct"] != table["schedules"][mode]["BT"]["bias_zero"]["r_spurious"]["pct"]:
            raise ValueError(f"{arm} R_spurious differs from BT baseline")
        failed = gates.failed_read_gates(point["metrics"], spurious=spurious)
        qualification.update(r_spurious=spurious, heldout_sha256=progress["features"]["heldout_sha256"],
                             r_progress={k: v["r_progress"] for k, v in progress["arms"].items()})
    else:
        failed = gates.failed_read_gates(point["metrics"])
    if report["qualifies"] is not True or failed:
        if amendment is None:
            raise ValueError(f"{arm} DOES NOT QUALIFY at bias zero")
        qualification = amended_qualification(amendment, arm, mode, job, point["metrics"], failed)
    if arm in N1D_CANDIDATES and not joint.b38_suffix():
        selection = table.get("n1d_selection")
        if not selection or selection["selected"] != arm or selection != gates.n1d_selection(table):
            raise ValueError(f"{arm} was not selected by the pre-registered N1d rule")
    return dict(arm=arm, schedule=mode, bias=0, features=job, model_sha256=job["model_sha256"],
                keep_rule=read.KEEP_RULE, predicted=gates.display(point), **qualification)


def smoke_inputs(root, job):
    manifest = root.parent.parent / "b34/positions.jsonl.gz"
    if h0.sha256(manifest) != job["manifest_sha256"]:
        raise ValueError("Smoke manifest changed")
    wanted = {}
    for row in rows(manifest):
        if row["source"] == "rollout" and row["split"] == "heldout":
            points = [p for p in row["positions"] if p["target"] != PROBE]
            if points:
                wanted[row["item"]] = dict(row, positions=points)
            if len(wanted) == 5:
                break
    if len(wanted) != 5:
        raise ValueError("Smoke needs five held-out BT traces")
    expected = joint.heldout_identity(wanted.values())
    columns, values = [], []
    for shard in range(job["shards"]):
        path = root / ("native_feats" + joint.job_suffix(job)) / f"{shard:03d}.npz"
        with np.load(path, allow_pickle=False) as data:
            keep = ((data["source"] == "rollout") & (data["target"] != PROBE)
                    & np.isin(data["item"], list(wanted)))
            columns.append({k: data[k][keep] for k in joint.EXTRACTION_KEYS})
            values.append(data["z_native"][keep])
    joint.idx.assert_join(expected, {k: np.concatenate([c[k] for c in columns]) for k in expected},
                          joint.EXTRACTION_KEYS)
    z = np.concatenate(values)
    if z.shape != expected["index"].shape or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError("Invalid native smoke logits")
    return manifest, wanted, expit(z.astype(np.float64))


PREREG_PATH = Path("frozen/n1d160_confirmation_preregistration.md")
PREREG_SHA256 = "8a83d30bee85dc2b58fd749e46b379b17c345c80aef7984dcaba0fe7a6f9a165"
PREREG_ARCHIVE_PATH = Path("docs/exp02/n1d/n1d160_confirmation_preregistration.md")
PREREG_ARCHIVE_SHA256 = "6647893b992f2afb2e772a10d6a9bbeca0a1e18a401e6adc9a80d1b022392b21"
PREREG_ARCHIVE_BLOB = "406cadc303263f8b308b29a3c290cb01e6720a51"


def across_decode(root):
    if os.getenv("B38_CONFIRM_ACROSS_DECODE", "0") == "0":
        return False
    if (os.getenv("B38_CONFIRM_ACROSS_DECODE") != "1" or root.name != "N1d160" or joint.b38_suffix()
            or os.getenv("RT_EXACT_R") != "1"):
        raise ValueError("Cross-decode confirmation requires exact final N1d160")
    return True


def smoke_directory(root):
    if across_decode(root):
        name = "read_exact_s23"
    elif os.getenv("RT_EXACT_R") == "1" and QUERIES[root.name] == "unrestricted":
        name = "read_exact"
    else:
        name = "read"
    directory = root / (name + joint.b38_suffix())
    if directory.is_symlink():
        raise ValueError("Refusing linked smoke directory")
    return directory


def decode_settings():
    settings = dict(**score_options(), native_mask=os.getenv("RT_NATIVE_RESTRICTED") == "1",
                    head=os.getenv("RT_DECISION_HEAD") or None, r_bias=float(os.getenv("RT_R_BIAS", "0")),
                    content_t=content_temperature(), vllm_version=version("vllm"), logprobs_mode=LOGPROBS_MODE)
    settings["schedule"] = "restricted" if settings["native_mask"] else "unrestricted"
    if (settings["head"] or settings["r_bias"] or os.getenv("RT_HEAD_TURN_ONLY") == "1"
            or os.getenv("RT_DECISION_POINTS_ONLY") == "1"):
        raise ValueError("Incompatible decode settings for a head-free native smoke")
    return settings


def smoke_steps(root, job):
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.inputs import TokensPrompt
    from rtstream.vllm_decision_head_h1 import smoke_contexts

    manifest, wanted, offline = smoke_inputs(root, job)
    base = root / joint.checkpoint_name(joint.job_suffix(job))
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    mask = native_restriction(tok, "tsample")
    if (mask is not None) != (QUERIES[root.name] == "restricted"):
        raise ValueError("Wrong native smoke schedule")
    contexts = smoke_contexts(base, manifest, wanted) if mask else None
    ids = Ids.of(tok)
    if ids.r != R_ID:
        raise ValueError("Tokenizer [r] differs from native extraction")
    options = score_options()
    if mask is not None:
        # Restricted N2 retains its historical v1 exact probe.
        options["exact_r"] = True
    request = StepRequest(ids, ban={t: -100. for t in banned_ids(tok)}, **options)
    llm = load_vllm(LLM, str(base), dtype="bfloat16", gpu_memory_utilization=.5, enforce_eager=True,
              logprobs_mode=LOGPROBS_MODE, max_logprobs=request.topk or int(bool(ids.judgements)),
              enable_prefix_caching=True, max_num_seqs=64,
              max_model_len=1 + max(len(r["ids"]) for r in wanted.values()), disable_log_stats=True)
    params = request.params()
    steps = []
    for item, row in wanted.items():
        for batch in h0.chunks(row["positions"], 64):
            prompts = [TokensPrompt(prompt_token_ids=row["ids"][:p["index"]]) for p in batch]
            outputs = llm.generate(prompts, params, use_tqdm=False)
            for p, output in zip(batch, outputs, strict=True):
                i, kind = p["index"], POSITION_TYPES[p["position_type"]]
                raw, missed = request.probability(output.outputs[0].logprobs[0])
                expected = mask is not None and kind == "mid_thought"
                online, blocked = raw, False
                if mask is not None:
                    online, blocked = native_split(mask, raw, **contexts[item][i], last_id=row["ids"][i - 1])
                if blocked != expected:
                    raise ValueError(f"Native split disagrees with causal mask at {item}/{i}")
                target = float(offline[len(steps)])
                step = dict(item=item, index=i, position_type=kind, masked=blocked, offline_p=target,
                            raw_p=raw, online_p=online, abs_error=None if blocked else abs(online - target))
                if mask is None:
                    step["truncated"] = missed
                if blocked:
                    step["online_logp_is_neg_inf"] = online == 0.
                steps.append(step)
    return steps


def small_p_stats(steps):
    """Use the reference to select small probabilities. Clip each logit input, keeping zeros."""
    def relative(online, offline):
        denominator = math.fsum(offline)
        return (math.fsum(online) - denominator) / denominator if denominator else None

    traces, errors = {}, []
    for item, group in groupby(steps, key=lambda s: s["item"]):
        pairs = [(s["online_p"], s["offline_p"]) for s in group if not s["masked"]]
        online, offline = np.asarray(pairs, dtype=np.float64).T
        small = offline < SMALL_P
        traces[item] = dict(n=len(pairs), small_n=int(small.sum()), hazard=relative(online, offline),
                            online_sum=math.fsum(online), offline_sum=math.fsum(offline),
                            small_evaluated=bool(offline[small].sum()),
                            small_hazard=relative(online[small], offline[small]))
        a, b = logit(np.clip([online, offline], LOGIT_CLIP, 1 - LOGIT_CLIP))
        errors.append(np.abs(a - b))

    def worst(key):
        return max((abs(t[key]) for t in traces.values() if t[key] is not None), default=None)

    error = np.concatenate(errors)
    return dict(traces=traces, hazard_max_abs=worst("hazard"), small_hazard_max_abs=worst("small_hazard"),
                logit_mean=float(error.mean()), logit_p99=float(np.percentile(error, 99)),
                logit_max=float(error.max()), logit_share_above_01=float(np.mean(error > .1)),
                logit_share_above_03=float(np.mean(error > .3)))


def evaluate_v2(steps):
    """Apply conditions 1–5 and 7–9 to native or constructed probabilities."""
    limits = V2_THRESHOLDS
    means = {}
    masked_nonzero = n = above = crossings = 0
    maximum = 0.
    for item, group in groupby(steps, key=lambda s: s["item"]):
        errors = []
        for s in group:
            online, offline = s["online_p"], s["offline_p"]
            if s["masked"]:
                masked_nonzero += online != 0
                continue
            if not (0 <= online <= 1 and 0 <= offline <= 1):
                raise ValueError("Invalid native smoke probability")
            error = abs(online - offline)
            errors.append(error)
            above += error > limits["error_above"]
            crossings += (online < limits["crossing_at"]) != (offline < limits["crossing_at"])
        if not errors or item in means:
            raise ValueError("Expected one contiguous group with queries per trace")
        n += len(errors)
        maximum = max(maximum, max(errors))
        # Round once, so e.g. three errors exactly at the limit still pass.
        means[item] = mean(errors)
    if len(means) != 5:
        raise ValueError("Expected five native smoke traces")
    observed = dict(masks_exact=masked_nonzero, means_ok=max(means.values()), error_share=above / n,
                    crossing_share=crossings / n, within_limit=maximum)
    stats = small_p_stats(steps)
    for key in ("hazard_max_abs", "small_hazard_max_abs", "logit_max"):
        observed[key] = stats[key]
    # An empty small-p reference sum is explicitly unevaluated for that trace.
    conditions = {key: value is None or value <= limits[key] for key, value in observed.items()}
    if any(t["hazard"] is None and t["online_sum"] for t in stats["traces"].values()):
        conditions["hazard_max_abs"] = False
    return dict(smoke_rule="v2", rule_note=RULE_NOTE, thresholds=limits.copy(), observed=observed,
                conditions=conditions, passed=all(conditions.values()), unmasked=n,
                above=above, crossings=crossings, trace_mean_errors=means, small_p=stats)


def summarize(steps, registration, *, rule=None):
    from rtstream import vllm_decision_head_h1 as hook

    restricted = QUERIES[registration["arm"]] == "restricted"
    if rule is None:
        rule = "v1" if restricted else "v2"
    if rule not in ("v1", "v2") or (restricted and rule != "v1"):
        raise ValueError("Unsupported native smoke rule")
    if rule == "v2":
        steps = [dict(s, abs_error=None if s["masked"] else abs(s["online_p"] - s["offline_p"])) for s in steps]
        result = evaluate_v2(steps)
        settings = decode_settings()
        truncated = sum(s.get("truncated", False) for s in steps)
        if settings["schedule"] != registration["schedule"] or (settings["exact_r"] and truncated):
            raise ValueError("Native smoke disagrees with decode settings")
        result.update(decode_settings=settings, truncated_steps=truncated)
    traces = []
    for item, group in groupby(steps, key=lambda s: s["item"]):
        local = list(group)
        errors = [s["abs_error"] for s in local if not s["masked"]]
        blocked = [s for s in local if s["masked"]]
        traces.append(dict(item=item, steps=len(local), queries=len(errors), masked=len(blocked),
                           masked_nonzero=sum(s["online_p"] != 0 for s in blocked), **hook.query_error_stats(errors)))
        if rule == "v2":
            traces[-1]["mean_error"] = result["trace_mean_errors"][item]
    if (len(traces) != 5 or len({t["item"] for t in traces}) != 5
            or any(t["queries"] == 0 for t in traces)
            or any(t["masked"] for t in traces) != restricted):
        raise ValueError("Invalid five-trace native smoke cohort or mask")
    queries = [s for s in steps if not s["masked"]]
    outliers = hook.query_outliers(queries)
    diagnosis = dict(**registration, steps=steps, trace_stats=traces, outliers=outliers,
                     histogram=hook.error_histogram([q["abs_error"] for q in queries]),
                     reproduces_smoke=hook.smoke_comparison(queries, outliers, traces, traces))
    if rule == "v2":
        smoke = dict(**registration, **result, traces=traces)
        diagnosis.update(result)
    else:
        passed = all(t["max_error"] <= hook.SMOKE_ATOL and not t["masked_nonzero"] for t in traces)
        smoke = dict(**registration, passed=passed, absolute_tolerance=hook.SMOKE_ATOL, traces=traces)
        diagnosis["conditions"] = hook.diagnosis_conditions(outliers, traces, traces)
    return smoke, diagnosis


def write_once(path, record):
    payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with path.open("x") as f:
        f.write(payload)


def smoke(root, registration):
    out = smoke_directory(root)
    if across_decode(root):
        if (out / "prediction.json").exists() or (out / "eval").exists():
            raise FileExistsError("Cannot create a confirmation smoke after a read")
        registration = dict(registration, confirmation=confirmation_metadata(root, registration))
    if (out / "smoke.json").exists() or (out / "smoke_diagnosis.json").exists():
        raise FileExistsError("Native smoke receipts already exist")
    report, diagnosis = summarize(smoke_steps(root, registration["features"]), registration)
    out.mkdir(exist_ok=True)
    write_once(out / "smoke.json", report)
    diagnosis["smoke_sha256"] = h0.sha256(out / "smoke.json")
    write_once(out / "smoke_diagnosis.json", diagnosis)
    print(report["traces"], diagnosis["conditions"])
    if not report["passed"]:
        if report.get("smoke_rule") == "v2":
            raise SystemExit("Native parity smoke failed under v2. Run smoke-precision and diagnose. No waivers.")
        raise SystemExit("Native parity smoke failed. Review smoke_diagnosis.json before accept-smoke.")


def smoke_receipts(out, registration):
    """Reconstruct both one-pass receipts before diagnosis, approval or read."""
    path, diag = out / "smoke.json", out / "smoke_diagnosis.json"
    report, diagnosis = h0.read_json(path), h0.read_json(diag)
    if across_decode(out.parent):
        if out != smoke_directory(out.parent) or path.is_symlink() or diag.is_symlink():
            raise ValueError("Confirmation needs local exact smoke receipts")
        registration = dict(registration, confirmation=confirmation_metadata(out.parent, registration))
    if report.get("smoke_rule") == "v2" and report.get("decode_settings") != decode_settings():
        raise ValueError("Smoke decode settings differ from read")
    expected, details = summarize(diagnosis["steps"], registration, rule=report.get("smoke_rule", "v1"))
    sha = h0.sha256(path)
    if report != expected or diagnosis != dict(details, smoke_sha256=sha):
        raise ValueError("Native smoke or diagnosis does not match the current registration")
    return report, diagnosis


def check_waiver(conditions, record):
    # auto_accept is the conjunction, not an additional condition to waive.
    failed = sorted(k for k, passed in conditions.items() if k != "auto_accept" and not passed)
    waived, reason = record.get("waived", []), record.get("waive_reason")
    if not isinstance(waived, list) or not all(isinstance(k, str) for k in waived):
        raise ValueError("Smoke waiver must be a list of condition names")
    for key in waived:
        if key not in WAIVABLE:
            raise ValueError(f"Cannot waive smoke condition {key!r}")
        if conditions[key]:
            raise ValueError(f"Cannot waive passing smoke condition {key}")
    if not conditions["masks_exact"]:
        raise ValueError("Masked probabilities must be exactly zero")
    if not waived and failed:
        raise ValueError("Native smoke failed the B36d conditions")
    if waived != failed:
        raise ValueError(f"Smoke waiver must exactly match failed conditions: {', '.join(failed)}")
    if waived and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError("Smoke waiver requires a nonempty --waive-reason")
    if not waived and reason is not None:
        raise ValueError("--waive-reason requires --waive")
    if "within_limit" in waived:
        from rtstream.vllm_decision_head_h1 import DIAGNOSIS_LIMIT

        limit, disclosure = record.get("max_error_limit"), record.get("limit_disclosure")
        if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= DIAGNOSIS_LIMIT:
            raise ValueError(f"Cannot waive within_limit without --max-error-limit above {DIAGNOSIS_LIMIT}")
        if not isinstance(disclosure, str) or not disclosure.strip():
            raise ValueError("Cannot waive within_limit without a nonempty --limit-disclosure")
    elif "limit_disclosure" in record:
        raise ValueError("--limit-disclosure requires waiving within_limit")
    return failed


def verify_smoke(out, registration, *, approval=None):
    report, diagnosis = smoke_receipts(out, registration)
    diag = out / "smoke_diagnosis.json"
    if report.get("smoke_rule") == "v2":
        if approval is not None:
            raise ValueError("accept-smoke is unavailable under v2. No waivers.")
        if not report["passed"]:
            raise ValueError("Native smoke failed under v2. Diagnose before read.")
        return report
    if report["passed"]:
        if approval:
            raise ValueError("accept-smoke requires a failed smoke")
        return
    receipt = out / "smoke_acceptance.json"
    if approval:
        record = dict(approved_by=approval.approved_by, reason=approval.reason, max_error_limit=approval.max_error_limit,
                      accepted_at_utc=datetime.now(timezone.utc).isoformat())
        waive = getattr(approval, "waive", None)
        if waive is not None:
            record["waived"] = sorted(k.strip() for k in waive.split(","))
        if getattr(approval, "waive_reason", None) is not None:
            record["waive_reason"] = approval.waive_reason
        if getattr(approval, "limit_disclosure", None) is not None:
            record["limit_disclosure"] = approval.limit_disclosure
    else:
        record = h0.read_json(receipt) if receipt.is_file() else {}
    failed = check_waiver(diagnosis["conditions"], record)
    if not record:
        raise ValueError("Read requires passing smoke or accept-smoke")
    if approval and not Path(approval.diagnosis).samefile(diag):
        raise ValueError("Wrong smoke diagnosis")
    required = ("approved_by", "reason", "accepted_at_utc")
    if not all(isinstance(record.get(k), str) and record[k].strip() for k in required):
        raise ValueError("Missing acceptance details")
    maximum, means = read.smoke_errors(report, record["max_error_limit"])
    binding = dict(smoke_sha256=diagnosis["smoke_sha256"], model_sha256=registration["model_sha256"],
                   diagnosis_sha256=h0.sha256(diag),
                   observed_max_error=maximum, trace_mean_errors=means, diagnosis_histogram=diagnosis["histogram"],
                   diagnosis_outliers=diagnosis["outliers"], diagnosis_conditions=diagnosis["conditions"])
    if registration.get("qualification") == "amended":
        binding.update(label=registration["label"], amendment_sha256=registration["amendment_sha256"])
    if failed or "failed_conditions" in record:
        binding["failed_conditions"] = failed
    if approval:
        record.update(binding)
        write_once(receipt, record)
    elif any(record.get(k) != v for k, v in binding.items()):
        raise ValueError("Smoke acceptance does not match the diagnosis")
    return record


def verified_precision(primary, registration):
    """Bind the extraction check to this model, smoke and diagnosis."""
    path = primary / "smoke_precision.json"
    if not path.is_file():
        raise ValueError("Smoke v2 requires smoke_precision.json. Run smoke-precision before read.")
    replay = h0.read_json(path)
    binding = dict(arm=registration["arm"], model_sha256=registration["model_sha256"],
                   smoke_sha256=h0.sha256(primary / "smoke.json"),
                   diagnosis_sha256=h0.sha256(primary / "smoke_diagnosis.json"))
    if any(replay.get(k) != v for k, v in binding.items()):
        raise ValueError("Precision replay does not match the v2 smoke and diagnosis")
    if replay.get("extraction_mismatch") is not False:
        raise ValueError("Read requires extraction_mismatch false in smoke_precision.json")
    maximum = replay["overall"]["extracted-hf_bf16"]["max"]
    if not 0 <= maximum <= V2_THRESHOLDS["extraction_atol"]:
        raise ValueError("Precision replay indicates extraction_mismatch")
    return dict(smoke_sha256=binding["smoke_sha256"], precision_sha256=h0.sha256(path),
                extraction_max=maximum, extraction_mismatch=False)


def precision_registration(primary, registration):
    replay = verified_precision(primary, registration)
    maximum = replay["extraction_max"]
    line = f"Smoke v2 passed. HF bf16 replay maximum extraction error {maximum:.6g}."
    header = "\n".join(filter(None, (registration.get("qualification_header"), RULE_NOTE, line)))
    return dict(registration, smoke_rule="v2", rule_note=RULE_NOTE, qualification_header=header,
                smoke_sha256=replay["smoke_sha256"], precision_sha256=replay["precision_sha256"])


def verified_read(primary, registration):
    """Bind the read header to the v2 replay or the historical approval."""
    record = verify_smoke(primary, registration)
    if record and record.get("smoke_rule") == "v2":
        return precision_registration(primary, dict(registration, decode_settings=record["decode_settings"])), None
    if os.getenv("RT_EXACT_R") == "1" and registration.get("schedule") == "unrestricted":
        raise ValueError("Exact read cannot use a v1 smoke")
    if record and record.get("waived"):
        line = (f"SMOKE ACCEPTED WITH WAIVED CONDITIONS: {', '.join(record['waived'])} "
                f"(approved by {record['approved_by']}; reason: {record['waive_reason']})")
        line = " ".join(line.splitlines())
        header = "\n".join(filter(None, (registration.get("qualification_header"), line)))
        if "within_limit" in record["waived"]:
            disclosure = " ".join(record["limit_disclosure"].splitlines())
            header += f"\nMAX-ERROR LIMIT RAISED AFTER SEEING THE RESULT: {disclosure}"
        registration = dict(registration, qualification_header=header)
    return registration, record


def verify_primary(primary, registration):
    if h0.read_json(primary / "prediction.json") != registration:
        raise ValueError("Primary read used a different registration")
    if "qualification_header" in registration:
        if not (primary / "keep_rule.txt").read_text().startswith(registration["qualification_header"] + "\n"):
            raise ValueError("Primary keep rule lacks the registered read header")


def require_primary(primary, digest):
    if (not (primary / "full.DONE").is_file() or not (primary / "keep_rule.txt").is_file()
            or (primary / "full.DONE").read_text().strip() != digest
            or (primary / "keep_rule.txt").read_text().splitlines()[-1:] != ["GATE PASS"]):
        raise ValueError("Confirmation needs a complete passing primary read")
    # A historical GATE PASS alone cannot authorize a new unrounded confirmation.
    mode_line = f'rule_comparison: "{gate.comparison()}"'
    if (primary / "vs_timing_w2/report.json").is_file() and mode_line not in (
            primary / "keep_rule.txt").read_text().splitlines():
        values, _ = gate.read_values(primary, Path(rtpaths.root()), "v2")
        if gate.failures(values):
            raise ValueError(f"Primary fails the {gate.comparison()} keep rule")


def preregistration():
    """Verify the bundled preregistration or an explicitly supplied frozen copy."""
    override = os.getenv("RTSTREAM_N1D160_PREREGISTRATION")
    source = Path(override) if override else rtpaths.EXPERIMENT_DIR / PREREG_PATH
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != PREREG_SHA256 and not (override and digest == PREREG_ARCHIVE_SHA256):
        raise ValueError("N1d160 pre-registration sha256 differs from the frozen digests")
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    return raw, blob


def confirmation_metadata(root, registration):
    _, blob = preregistration()
    primary = root / "read"
    require_primary(primary, registration["model_sha256"])
    prediction = h0.read_json(primary / "prediction.json")
    if (prediction["model_sha256"] != registration["model_sha256"] or prediction.get("decode", "legacy") != "legacy"
            or prediction.get("decode_settings", {}).get("topk", 20) != 20
            or prediction.get("decode_settings", {}).get("exact_r", False)
            or ((primary / "decode_mode").exists() and (primary / "decode_mode").read_text().strip() != "legacy")):
        raise ValueError("Expected the legacy top-20 primary read for this model")
    registered_path = PREREG_ARCHIVE_PATH if blob == PREREG_ARCHIVE_BLOB else PREREG_PATH
    return dict(preregistration_path=str(registered_path), preregistration_blob_sha=blob,
                primary="read", primary_decode="top-20", seeds=[2, 3])


def read_target(root, registration):
    primary = smoke_directory(root)
    cross = across_decode(root)
    exact = os.getenv("RT_EXACT_R") == "1"
    if exact and QUERIES[root.name] == "unrestricted":
        smoke_path = primary / "smoke.json"
        if not smoke_path.is_file() or h0.read_json(smoke_path).get("smoke_rule") != "v2":
            raise ValueError(f"Exact read requires its own passing v2 smoke in {primary.name}")
    registration, _ = verified_read(primary, registration)
    if exact:
        lines = [registration.get("qualification_header"), "decode: exact_r"]
        if cross:
            metadata = confirmation_metadata(root, registration)
            lines.append("N1d160 confirmation s2+s3 after legacy s0+s1. Pre-registration "
                         f"{metadata['preregistration_path']} (git blob {metadata['preregistration_blob_sha']}).")
            registration = dict(registration, confirmation=metadata)
        return "read_exact", dict(registration, decode="exact_r", qualification_header="\n".join(filter(None, lines)))
    return "read", registration


def prepare_read(root, registration, confirmation):
    suffix = joint.b38_suffix()
    cross = across_decode(root)
    if cross and not confirmation:
        raise ValueError("Cross-decode confirmation requires READ_SEEDS='2 3'")
    name, registration = read_target(root, registration)
    primary = root / (name + suffix)
    digest = registration["model_sha256"]
    out = root / (name + "_s23" + suffix) if confirmation else primary
    if out.is_symlink():
        raise ValueError("Refusing linked read directory")
    if confirmation and not cross and (out / "smoke.json").exists():
        raise ValueError("Confirmation destination already has an independent smoke")
    if QUERIES[root.name] == "restricted" and not (primary / "full.DONE").exists():
        table = h0.read_json(root.parent / f"b38gates{suffix}.json")
        arm = gates.n1_arm(table["jobs"])
        n1 = table["schedules"]["unrestricted"].get(arm)
        first = root.parent / arm / (name + joint.job_suffix(table["jobs"].get(arm, {}))) / "full.DONE"
        if n1 and n1["qualifies"] and (not first.exists()
                                       or first.read_text().strip() != table["jobs"][arm]["model_sha256"]):
            raise ValueError(f"Both arms qualify. Read {arm} first.")
    if confirmation and not cross:
        verify_primary(primary, registration)
        require_primary(primary, digest)
    out.mkdir(exist_ok=True)
    path = out / "prediction.json"
    if not path.exists() and not (out / "eval").exists():
        write_once(path, registration)
    if h0.read_json(path) != registration:
        raise ValueError("Cannot resume a different native read")
    return digest


def read_misses(directory, exact):
    """Check each scored episode against the corresponding dump, including resumed seeds."""
    expected = set()
    for r in rows(directory / "vs_timing_w2/candidate.jsonl"):
        key = r["suite"], r["seed"], r["id"]
        if key in expected:
            raise ValueError(f"Duplicate score for {key}")
        expected.add(key)
    count = len(expected)
    misses = steps = 0
    for path in sorted(directory.glob("eval/*/*/dump/tsample_c0_r1.0_seed*.jsonl.gz")):
        suite = path.parents[2].name
        seed = int(path.name.split("_seed")[1].split(".")[0])
        for trace in rows(path):
            key = suite, seed, trace["spec"]["id"]
            if key not in expected:
                raise ValueError(f"Unexpected or duplicate rule_log for {key}")
            expected.remove(key)
            log = trace["rule_log"]
            if exact and log["misses"] != 0:
                raise ValueError(f"Exact [r] read has rule_log misses for {key}")
            if log.get("exact_r", False) is not exact or not 0 <= log["misses"] <= log["steps"]:
                raise ValueError(f"Inconsistent rule_log for {key}")
            misses += log["misses"]
            steps += log["steps"]
    if expected or not steps:
        raise ValueError("Missing rule_log episodes or listening steps")
    return dict(episodes=count, misses=misses, steps=steps, miss_rate=misses / steps)


def miss_header(totals):
    return (f"Native [r] misses / steps = {totals['misses']} / {totals['steps']} "
            f"(miss rate {totals['miss_rate']:.8%}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "smoke-diagnose", "accept-smoke", "verify", "checks", "misses"))
    parser.add_argument("arm", choices=QUERIES)
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--approved-by")
    parser.add_argument("--reason")
    parser.add_argument("--max-error-limit", type=float)
    parser.add_argument("--diagnosis", type=Path)
    parser.add_argument("--waive", metavar="CONDITION[,CONDITION]",
                        help="Waive failed single_isolated, threshold_side or within_limit on accept-smoke")
    parser.add_argument("--waive-reason", help="Written justification required with --waive")
    parser.add_argument("--limit-disclosure", help="Required only when waiving within_limit")
    args = parser.parse_args()
    if args.phase != "accept-smoke" and any(x is not None for x in (args.waive, args.waive_reason, args.limit_disclosure)):
        parser.error("--waive, --waive-reason and --limit-disclosure are only valid for accept-smoke")
    restricted = QUERIES[args.arm] == "restricted"
    if (restricted and (args.phase == "verify" or args.arm != "N2")
            and os.getenv("B38_N2_DECODE") != "restricted_native"):
        parser.error(f"{args.arm} requires B38_N2_DECODE=restricted_native")
    if (os.getenv("RT_DECISION_HEAD") or os.getenv("RT_DECISION_POINTS_ONLY") == "1"
            or float(os.getenv("RT_R_BIAS", "0")) != 0
            or (os.getenv("RT_NATIVE_RESTRICTED") == "1") != restricted):
        parser.error("Incompatible environment for native bias-zero read")
    root = Path(rtpaths.root()) / "runs/timing/b38" / args.arm
    primary = smoke_directory(root)
    if across_decode(root) and args.phase == "checks":
        parser.error("Checks are primary-only")
    if args.phase == "misses":
        exact = os.getenv("RT_EXACT_R") == "1"
        name = "read_exact" if exact else "read"
        directory = root / (name + ("_s23" if args.confirmation else "") + joint.b38_suffix())
        print(miss_header(read_misses(directory, exact)))
        return
    registration = prediction(root, amendment_from_env())
    if "label" in registration:
        print(registration["label"], registration["amendment_sha256"], file=sys.stderr)
    if args.phase == "smoke":
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Smoke needs exactly one assigned GPU")
        smoke(root, registration)
    elif args.phase == "smoke-diagnose":
        _, diagnosis = smoke_receipts(primary, registration)
        print(json.dumps({k: v for k, v in diagnosis.items() if k != "steps"}, indent=2))
    elif args.phase == "accept-smoke":
        if not (args.approved_by and args.reason and args.max_error_limit and args.diagnosis):
            parser.error("accept-smoke needs an approver, reason, error limit and matching diagnosis")
        verify_smoke(primary, registration, approval=args)
    elif args.phase == "checks":
        name, registration = read_target(root, registration)
        verify_primary(root / (name + joint.b38_suffix()), registration)
    else:
        print(prepare_read(root, registration, args.confirmation))


if __name__ == "__main__":
    main()
