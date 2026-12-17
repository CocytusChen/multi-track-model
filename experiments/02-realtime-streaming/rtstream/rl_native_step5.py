"""Proof and remaining cost for the protected ab28365 step-five branch."""
import json
import math
from pathlib import Path

from . import rl_native_data as data, rl_native_loss as loss

PINS = Path(__file__).with_suffix(".json")


def decision(args):
    root, path = args.branch_from, args.paired_step5
    if not path or not path.is_file():
        raise ValueError("Require --paired_step5 path to paired.json with decision resume")
    result = json.loads(path.read_text())
    if (result.get("decision") != "resume" or result.get("failed") != []
            or result.get("step") != 5 or result.get("holdout_lock") != args.holdout_lock
            or Path(result["checkpoint"]).resolve() != (root / "ckpt_5").resolve()
            or Path(result["baseline"]).resolve() != (root / "monitor_0/episodes.jsonl").resolve()):
        raise ValueError("Require paired resume decision for this step-5 checkpoint and lock")
    return data.digest(path)


def hashes(root):
    paths = [root / "resume.pt", *(root / "ckpt_5").iterdir()]
    return {str(p.relative_to(root)): data.digest(p) for p in paths}


def proof(args):
    root = args.branch_from
    paired_sha = decision(args)
    events = [row for row in data.rows(root / "rl_log.jsonl") if row["step"] == 5]
    checks = [row for row in events if row["event"] == "monitor"]
    updates = [row for row in events if row["event"] == "update"]
    if (len(checks) != 1 or checks[0]["gap"] is None
            or any(not s.startswith("W2b ") for s in checks[0]["stops"])):
        raise ValueError("Missing or failed main step-5 monitor")
    if len(updates) != 1 or updates[0]["batch"] != 4:
        raise ValueError("Missing main step-5 update")
    actual = hashes(root)
    if actual != json.loads(PINS.read_text()):
        raise ValueError("Step-5 checkpoint or state hash mismatch")
    return dict(paired_sha=paired_sha, hashes=actual, stops=checks[0]["stops"],
                lambda_s=updates[0]["lambda_s"], lambda_initial=updates[0]["lambda_initial"])


def validate(state, manifest):
    if state["step"] != 5:
        raise ValueError("Branch requires step 5")
    initial = state["lambda_initial"]
    if (initial != manifest["lambda_initial"] or not math.isfinite(initial)
            or loss.coefficient(initial, 4, False) != manifest["lambda_s"]):
        raise ValueError("Step-5 lambda mismatch")


def projection(args, setup_s):
    # Step 15 also draws the non-B timing panel. Budget a full pass at
    # all three saves, plus a cold worker for the first draw.
    source = json.loads((args.branch_from / "projection.json").read_text())
    mean = source["mean_update_s"]
    check = source["common_s"] + source["full_extra_s"] + source["judge_s"]
    startup = source["updates"][0]["startup_s"]
    if not all(math.isfinite(x) and x >= 0 for x in (mean, check, startup)):
        raise ValueError("Invalid main timing projection")
    hours = (setup_s + startup + 15 * mean + 3 * check) / 3600
    return dict(steps=15, checks=[10, 15, 20], setup_s=setup_s, startup_s=startup,
                mean_update_s=mean, paired_check_s=check, projected_gpu_h=hours,
                limit_gpu_h=args.projection_limit_h, gpu_stop=hours > args.projection_limit_h)
