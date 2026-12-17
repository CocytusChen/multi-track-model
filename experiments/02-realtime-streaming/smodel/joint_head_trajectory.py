"""Diagnostic B38 snapshots from the live native trainer."""

import copy
import math
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from analysis.exp02 import decision_head as h0
from smodel import joint_head_ce as ce

MIN_FREE = 26 * 1024**3


class LowSpace(Exception):
    pass


def trajectory_job(features, arm, step):
    return dict(features=features, manifest_sha256=features["manifest_sha256"], shards=features["shards"],
                tap="last", native=arm, trajectory_step=step, diagnostic=True)


def check_bt(args, features, directory, job):
    """Compare every stored logit and the unrestricted bias-zero rollout AUC."""
    from analysis.exp02 import decision_head_arrival as arrival, decision_head_joint as joint

    bt = joint.completed_extraction(args, features.job, "BT", native=True)
    if bt is None:
        raise ValueError("Missing complete BT extraction")
    # Extraction already checked the positions. Unrestricted AUC needs no type join.
    data, logits, _ = joint.score_logits(args, features, {"BT": bt, args.arm: job}, references={}, native=True,
                                        native_dirs={args.arm: directory})
    keep = data["source"] == "rollout"
    rollout = {k: v[keep] for k, v in data.items()}
    items = h0.read_json(args.run / "collect.json")["heldout_items"]["rollout"]
    auc = {k: arrival.score(rollout, z[keep], items, 0.)["metrics"]["auc"] for k, z in logits.items()}
    delta = auc[args.arm] - auc["BT"] if None not in auc.values() else None
    diff = float(np.max(np.abs(logits[args.arm] - logits["BT"])))
    tolerance = torch.finfo(torch.bfloat16).eps
    return dict(max_abs_diff=diff, auc=auc, auc_diff=delta, tolerance=tolerance,
                matched=diff <= tolerance and delta is not None and abs(delta) <= tolerance)


@torch.no_grad()
def extract_step(model, out, step):
    def before_write():
        free = shutil.disk_usage(out).free
        if free < MIN_FREE:
            raise LowSpace(free)
        return free // 1024**3

    before_write()
    from analysis.exp02 import decision_head_arrival as arrival, decision_head_joint as joint

    timing = out.parent.parent
    args = SimpleNamespace(arm=out.name, out=out.parent, run=timing / "b34", base=timing / "b30/sft_bt_s0/final")
    features = arrival.Features(args)
    job = trajectory_job(features.job, out.name, step)
    # Match the saved checkpoint's bf16 decoder and tied weights. Clone only the
    # reduced-precision parameters, leaving optimizer references and buffers intact.
    with TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp) / "snapshot"
        dest = staging / "native_feats"
        params = {id(p): torch.nn.Parameter(p.bfloat16(), requires_grad=False) for p in model.parameters()}
        decoder = copy.deepcopy(model, memo=params).eval()
        joint.extract_shards(args, job, dest, staging / "native_extraction.json",
                             native=True, model=decoder, before_write=before_write)
        del decoder, params
        if step == 0:
            try:
                check = check_bt(args, features, dest, job)
            except (OSError, ValueError, KeyError) as error:
                check = dict(matched=False, error=str(error), max_abs_diff=None, auc_diff=None)
            before_write()
            h0.save_json(staging / "check.json", check)
        before_write()
        (out / "trajectory").mkdir(exist_ok=True)
        staging.rename(out / "trajectory" / f"step{step:03d}")


def capture(model, guard, pad, device, markers, out, step, every, split):
    """Run extra evaluation without consuming training randomness or changing mode."""
    training = model.training
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            random.seed(0)
            np.random.seed(0)
            torch.random.default_generator.manual_seed(0)
            if device.type == "cuda":
                torch.cuda.manual_seed(0)
            model.eval()
            if split is None:
                split = ce.heldout_split(model, guard, pad, device, markers)
            metrics = {}
            for name in (*ce.CLASSES, "total"):
                value = split[name]["mean_ce"]
                metrics[f"heldout_ce_{name}"] = value if value is not None and math.isfinite(value) else None
            if step == 0:
                path = out / "run_info.json"
                info = h0.read_json(path) if path.exists() else {}
                info.update(trajectory_every=every, heldout_ce_counts={k: split[k]["count"] for k in ce.CLASSES})
                h0.save_json(path, info)
            try:
                extract_step(model, out, step)
                metrics["trajectory_features"] = "complete"
            except LowSpace as error:
                metrics.update(trajectory_features="skipped_low_disk", trajectory_free_bytes=error.args[0])
            return metrics
    finally:
        model.train(training)
        random.setstate(python_state)
        np.random.set_state(numpy_state)
