"""Descriptive HF precision replay of the five B38 native parity traces."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.special import expit
import torch

from analysis.exp02 import decision_head as h0, decision_head_joint as joint, timing_b38_read as native

ARMS = tuple(arm for arm, mode in native.QUERIES.items() if mode == "unrestricted")
PAIRS = {
    "bf16-fp32": ("hf_bf16_p", "hf_fp32_p"),
    "online-fp32": ("online_p", "hf_fp32_p"),
    "online-bf16": ("online_p", "hf_bf16_p"),
    "extracted-hf_bf16": ("extracted_p", "hf_bf16_p"),
}
THRESHOLDS = (.01, .03, .046)
EXTRACTION_ATOL = native.V2_THRESHOLDS["extraction_atol"]


def precision_inputs(root):
    """Check the receipt chain and the ordered join before loading either model."""
    out = native.smoke_directory(root)
    smoke_raw = (out / "smoke.json").read_bytes()
    smoke = json.loads(smoke_raw)
    smoke_sha = hashlib.sha256(smoke_raw).hexdigest()
    raw = (out / "smoke_diagnosis.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    diagnosis = json.loads(raw)
    receipt = out / "smoke_acceptance.json"
    if "smoke_rule" in smoke:
        # A failed v2 smoke also gets a replay. Its diagnosis binds the original smoke directly.
        if (smoke["smoke_rule"] != "v2" or diagnosis.get("smoke_rule") != "v2"
                or diagnosis.get("smoke_sha256") != smoke_sha):
            raise ValueError("Expected a v2 diagnosis matching the smoke_sha256")
    else:
        expected = smoke.get("diagnosis_sha256")
        if receipt.exists():
            approval = h0.read_json(receipt)
            if approval["smoke_sha256"] != smoke_sha or approval["model_sha256"] != smoke["model_sha256"]:
                raise ValueError("Acceptance differs from the native smoke")
            expected = approval["diagnosis_sha256"]
        if digest != expected:
            raise ValueError("No matching diagnosis_sha256 in the acceptance or smoke receipt")
    job = smoke["features"]
    if (("smoke_sha256" in diagnosis and diagnosis["smoke_sha256"] != smoke_sha)
            or any(diagnosis[k] != smoke[k] for k in ("arm", "features", "model_sha256", "schedule", "bias"))
            or root.name not in ARMS or smoke["arm"] != root.name or smoke["schedule"] != "unrestricted"
            or smoke["bias"] != 0):
        raise ValueError("Expected the matching unrestricted bias-zero smoke and diagnosis")
    current = joint.completed_extraction(SimpleNamespace(out=root.parent), job["features"], root.name, native=True)
    if current != job or smoke["model_sha256"] != job["model_sha256"]:
        raise ValueError("Smoke differs from the native extraction")

    _, wanted, extracted = native.smoke_inputs(root, job)
    points = ((item, p) for item, row in wanted.items() for p in row["positions"])
    steps = []
    for (item, p), prob, s in zip(points, extracted, diagnosis["steps"], strict=True):
        kind = native.POSITION_TYPES[p["position_type"]]
        online = s["online_p"]
        # A masked step would shift the unrestricted projection join.
        if ((s["item"], s["index"], s["position_type"]) != (item, p["index"], kind)
                or s["masked"] or s["offline_p"] != prob or not 0 <= online <= 1
                or s["abs_error"] != abs(online - prob)):
            raise ValueError(f"Native smoke step differs at {item}/{p['index']}")
        steps.append(dict(item=item, index=p["index"], position_type=kind, extracted_p=float(prob), online_p=online))
    metadata = dict(arm=root.name, model_sha256=job["model_sha256"], manifest_sha256=job["manifest_sha256"],
                    smoke_sha256=smoke_sha, diagnosis_sha256=digest)
    return metadata, wanted, steps


@torch.inference_mode()
def hf_probabilities(base, wanted, dtype, device):
    model = joint.extraction_model(base, dtype, device)
    # As in extract_shards, keep the tied decoder embeddings in the requested dtype.
    weight = model.lm_head.weight.float()
    logits = [joint.extract_trace(model, row, "last", weight).cpu().numpy() for row in wanted.values()]
    return expit(np.concatenate(logits).astype(np.float64))


def pair_stats(steps):
    result = {}
    for pair, (left, right) in PAIRS.items():
        a, b = np.array([(s[left], s[right]) for s in steps], dtype=np.float64).T
        errors = np.abs(a - b)
        quantiles = np.percentile(errors, [50, 90, 99, 99.9]).tolist()
        above = {}
        for t in THRESHOLDS:
            n = int(np.count_nonzero(errors > t))
            above[str(t)] = dict(count=n, share=n / len(steps))
        result[pair] = dict(n=len(steps), mean=float(errors.mean()), max=float(errors.max()),
                            crossings=int(np.count_nonzero((a < .5) != (b < .5))), above=above,
                            **dict(zip(("p50", "p90", "p99", "p99.9"), quantiles)))
    return result


def summarize(steps):
    traces = {item: pair_stats(list(group)) for item, group in groupby(steps, key=lambda s: s["item"])}
    overall = pair_stats(steps)
    outliers = [s for s in steps if abs(s["online_p"] - s["extracted_p"]) > .03]
    return dict(overall=overall, traces=traces, outliers=outliers,
                extraction_mismatch=overall["extracted-hf_bf16"]["max"] > EXTRACTION_ATOL)


def precision(root, *, device="cuda"):
    suffix = joint.b38_suffix()
    path = native.smoke_directory(root) / "smoke_precision.json"
    if path.exists():
        raise FileExistsError(path)
    metadata, wanted, steps = precision_inputs(root)
    for key, dtype in (("hf_bf16_p", torch.bfloat16), ("hf_fp32_p", torch.float32)):
        probabilities = hf_probabilities(root / joint.checkpoint_name(suffix), wanted, dtype, device)
        for step, value in zip(steps, probabilities, strict=True):
            step[key] = float(value)
    record = dict(**metadata, dtypes=["bfloat16", "float32"], attention_implementation=joint.EXTRACTION_ATTENTION,
                  projection_dtype="float32", torch_version=str(torch.__version__), steps=steps, **summarize(steps))
    native.write_once(path, record)
    if record["extraction_mismatch"]:
        print("EXTRACTION_MISMATCH", root.name, record["overall"]["extracted-hf_bf16"]["max"])
    print(path)
    return record


def classify(step):
    fp32 = step["hf_fp32_p"]
    smoke = abs(step["online_p"] - step["extracted_p"])
    bf16 = abs(step["hf_bf16_p"] - fp32)
    online = abs(step["online_p"] - fp32)
    label = "precision" if online <= .03 or smoke / 2 <= bf16 <= 2 * smoke else "online_offline"
    return dict(step, abs_online_extracted=smoke, abs_bf16_fp32=bf16, abs_online_fp32=online,
                abs_extracted_fp32=abs(step["extracted_p"] - fp32), classification=label)


def markdown(arms):
    lines = ["# Native smoke precision", "",
             "All differences are absolute. Threshold cells show counts and shares of unmasked steps. "
             "Crossings compare probabilities below 0.5 with those at or above 0.5."]
    for arm, data in arms.items():
        if data["extraction_mismatch"]:
            lines += ["", f"**EXTRACTION_MISMATCH** for {arm} (maximum above {EXTRACTION_ATOL})."]
    for pair in PAIRS:
        lines += ["", f"## {pair}", "", "| Trace | Statistic | " + " | ".join(arms) + " |",
                  "|---|---|" + "---:|" * len(arms)]
        for item in ["overall", *next(iter(arms.values()))["traces"]]:
            stats = [(d["overall"] if item == "overall" else d["traces"][item])[pair] for d in arms.values()]
            for keys in (("n", "crossings"), ("mean", "p50", "p90"), ("p99", "p99.9", "max")):
                cells = [" / ".join(f"{s[k]:.6g}" for k in keys) for s in stats]
                lines.append(f"| {item} | {' / '.join(keys)} | " + " | ".join(cells) + " |")
            cells = [" / ".join(f"{x['count']} ({x['share']:.3%})" for x in s["above"].values()) for s in stats]
            lines.append(f"| {item} | >0.01 / >0.03 / >0.046 | " + " | ".join(cells) + " |")

    lines += ["", "## Smoke outliers above 0.03", "",
              "The descriptive label is precision if the online to fp32 difference is at most 0.03 "
              "or the bf16 to fp32 difference is between half and twice the smoke difference, inclusive. "
              "Other steps are labelled online_offline. These labels do not change the read decision."]
    for arm, data in arms.items():
        counts = data["classification_counts"]
        lines += ["", f"### {arm}", "", f"{counts['precision']} precision, {counts['online_offline']} online_offline.",
                  "", "| Trace | Index | Position | Extracted | HF bf16 | HF fp32 | Online | Online − extracted | "
                  "bf16 − fp32 | Online − fp32 | Extracted − fp32 | Classification |",
                  "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for s in data["outliers"]:
            values = [f"{s[k]:.7g}" for k in ("extracted_p", "hf_bf16_p", "hf_fp32_p", "online_p",
                                               "abs_online_extracted", "abs_bf16_fp32", "abs_online_fp32",
                                               "abs_extracted_fp32")]
            lines.append(f"| {s['item']} | {s['index']} | {s['position_type']} | " + " | ".join(values)
                         + f" | {s['classification']} |")
    return "\n".join(lines) + "\n"


def precision_summary(out, names):
    arms = {}
    cohort = None
    for name in names:
        path = out / name / "read/smoke_precision.json"
        data = h0.read_json(path)
        steps = data.pop("steps")
        positions = [(s["item"], s["index"], s["position_type"]) for s in steps]
        if data["arm"] != name or (cohort is not None and positions != cohort):
            raise ValueError(f"Wrong arm or different smoke positions in {path}")
        cohort = positions
        if any(data[k] != v for k, v in summarize(steps).items()):
            raise ValueError(f"Precision summary differs from saved steps in {path}")
        data["outliers"] = [classify(s) for s in data["outliers"]]
        counts = Counter(s["classification"] for s in data["outliers"])
        data["classification_counts"] = {k: counts[k] for k in ("precision", "online_offline")}
        arms[name] = data
    text = markdown(arms)
    h0.save_json(out / "smoke_precision_summary.json", dict(arms=arms))
    (out / "smoke_precision_summary.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke-precision", "smoke-precision-summary"))
    parser.add_argument("arms", choices=ARMS, nargs="+")
    args = parser.parse_args()
    out = Path(rtpaths.root()) / "runs/timing/b38"
    if len(set(args.arms)) != len(args.arms):
        parser.error("Use distinct arms")
    if args.phase == "smoke-precision-summary":
        if joint.b38_suffix():
            parser.error("Use final arms for the summary")
        precision_summary(out, args.arms)
    else:
        if len(args.arms) != 1 or torch.cuda.device_count() != 1:
            parser.error("smoke-precision requires one arm and one assigned GPU")
        precision(out / args.arms[0])


if __name__ == "__main__":
    main()
