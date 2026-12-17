"""Step-five continuation inputs and remaining GPU budget for N1d160 v2."""
import json
import math
import shutil

from . import rl_native as rl

ALLOWED = ("out", "resume_from", "length_amend", "save_resume_10")
REQUIRED_HASHES = ("resume_5/resume.pt", "ckpt_5/model.safetensors", "exclusions.json",
                   "monitor_0/draws.json", "prereg_limits.json", "run_info.json")
PANEL = ("exclusions.json", "holdout_manifest.json", "holdout_subsample.json",
         "holdout_subsample.json.sha256", "split.json")


def copy_inputs(root, out):
    """Check the saved proof, the rebuilt panel, and every destination byte."""
    proof = json.loads((root / "resume_5/manifest.json").read_bytes())
    hashes = proof["hashes"]
    if proof["step"] != 5 or proof["stops"] or not set(REQUIRED_HASHES) <= hashes.keys():
        raise ValueError("Missing or failed resume_5 proof")
    for name, expected in hashes.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or rl.data.digest(path) != expected:
            raise ValueError(f"Resume hash mismatch: {name}")

    files = [*PANEL, "prereg_limits.json"]
    if (out / "parity_branch.json").exists():
        files.append("parity_branch.json")
    files.extend(str(p.relative_to(root)) for p in sorted((root / "monitor_0").rglob("*")) if p.is_file())
    copies = {}
    for name in files:
        src, dst = root / name, out / name
        expected = hashes.get(name) or rl.data.digest(src)
        # setup has already regenerated the locked panel and exclusions.
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        if rl.data.digest(dst) != expected:
            raise ValueError(f"Copied input mismatch: {name}")
        copies[name] = expected
    return dict(hashes=hashes, copies=copies, proof_sha256=rl.data.digest(root / "resume_5/manifest.json"),
                source_log_sha256=rl.data.digest(root / "rl_log.jsonl"))


def timing(root):
    # Wall time starts inside Run.__init__, after model and data setup.
    events = list(rl.data.rows(root / "rl_log.jsonl"))
    projection, = [e for e in events if e["event"] == "projection" and e["step"] == 2]
    look, = [e for e in events if e["event"] == "monitor" and e["step"] == 5]
    if look["stops"] or not all(math.isfinite(x) and x >= 0 for x in
                                (projection["setup_s"], look["wall_s"])):
        raise ValueError("Invalid source step-5 monitor or timing")
    return dict(source_setup_s=projection["setup_s"], source_wall_s=look["wall_s"],
                source_s=projection["setup_s"] + look["wall_s"], projection=projection)


def projection(source, elapsed_s, step, updates, limit):
    """At restore use the original estimate, then remeasure on updates 6 and 7."""
    previous = source["projection"]
    looks = {k: previous["looks_s"][k] for k in ("10", "15", "20")}
    if not updates:
        mean = previous["mean_update_s"]
        startup = previous["updates"][0]["startup_s"]
        starts = 3  # after 5, 10 and 15
    else:
        mean = sum(t["elapsed_s"] - t["startup_s"] for t in updates) / len(updates)
        startup = updates[0]["startup_s"]
        starts = 2
    margin = previous["save_margin_s"]
    if not all(math.isfinite(x) and x >= 0 for x in (mean, startup, margin, *looks.values())):
        raise ValueError("Invalid resume projection")
    trainer = (20 - step) * mean + starts * startup
    hours = (source["source_s"] + elapsed_s + trainer + sum(looks.values()) + margin) / 3600
    return dict(source_s=source["source_s"], elapsed_s=elapsed_s, updates=updates, trainer_s=trainer,
                mean_update_s=mean, startup_s=startup, looks_s=looks, save_margin_s=margin,
                projected_gpu_h=hours, limit_gpu_h=limit, gpu_stop=hours > limit)
