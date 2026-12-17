"""Build-3 training arm B3: the step-5 mix, sha-pinned, on the N1d recipe from the BT initializer.

Every recipe choice where the N1d preset and checkin_p2 differ is one constant below. The mix pins live in MIXES only: after a rebuild, update the path and sha there and nowhere else.
"""

from rtstream import paths as rtpaths

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

# ---------------------------------------------------------------- the one place for the mix pins
# the mix will be rebuilt (collision targets). Update `path` and `sha256` here only.
MIXES = {
    # build 3 final mix (run3/build_cf: final fix set, --confirm-fit; supersedes step5_full/run1/build)
    "k2": dict(arm="B3", path="build3/fix_dev/run3/build_cf",
               sha256="34cb62fba3a95f42da5597a9835be717277b85a466fdee79da9ae145f18a5144"),
    # Opt-in offline release rebuild (scripts/data/b3_released_mix.py).
    "k2_released": dict(arm="B3released", path="build3/released_mix",
                        sha256="579b4e3d604557b1cff4384f9b23e624f8f7b2e5a260fbaaa8009c07c7ae06f4"),
    # obsolete (the step-5 mix's lean variant). A k=1 version of build_cf is built only if the registered CE or
    # retention condition calls for it. The k1 variant requires its own mix pin.
    "k1": dict(arm="B3k1", path="build3/step5_full/run1/build_k1",
               sha256="ea5f4a42668b7d0226e6bd547ce9774971abed1a84ede08d37e79bafe7a96877", obsolete=True),
}
VARIANT = "k2"                     # primary; k1 is the pre-committed lean fallback (build log §2)

# ---------------------------------------------------------------- recipe constants (N1d vs checkin_p2 table)
INIT = "BT"                        # N1d: b30/sft_bt_s0/final. checkin_p2: N1d160/final (--init-from)
QUERY = "unrestricted"             # N1d: QUERIES["N1d"]. The build's positions are already N1d-converted
S_CAP_RATIO = .5                   # N1d 0.5 (RERUNS). checkin_p2 1.0
GRAD_CAP = True                    # both
MASKED_CE = False                  # both off (MASKED_CE = {N1m, N2m})
KL_BETA = None                     # checkin_p2 0.02 on replay rows vs its init; the mix has no kl_indices
TRAJECTORY_EVERY = None            # N1d ran --trajectory-every 20 (B38_TRAJECTORY=1); off here
GUARD_INTERVAL = 10                # both (NATIVE_GUARD_INTERVAL; CE logged at the same steps)
GUARD = "b36/mix/guard.jsonl.gz"   # checkin_p2's pinned file; the same 256 rows (ids and labels) as the
GUARD_SHA256 = "b7c828fd89b7288fae698d04c4f24f6994b1553000bffc61d29c65913a4cd081"  # b35 guard N1d used
MID_SAVE = (3, 4)                  # save at round(3/4 x total), half up, and at the end
MID_SAVE_REQUIRED = True           # as checkin_p2's step-100 save: a skipped mid save stops the run

# ---------------------------------------------------------------- CE guard reference
GUARD_MODES = ("progress", "control", "static")
GUARD_MODE = "progress"            # default and launch mode
PROGRESS_REFERENCE = "b35/A_lam0full/train_log.jsonl"   # as N1d's guard reference
PROGRESS_REFERENCE_SHA256 = "d5d1dc4b59f240b51b5a1543f78e53ab22277b61b862a22474d35bb9f98b6d6c"
PROGRESS_REFERENCE_STEPS = 216     # A_lam0full's epoch; our step s maps to s x 216 / total
CONTROL_STOPS = False              # the lambda=0 control logs the guard but never stops (it is the diagnosis)
STEP0_REL_TOL = 1e-3               # progress mode: our step-0 CE must equal A_lam0full's within this

# ---------------------------------------------------------------- resume (robustness only, recipe unchanged)
RESUME_EVERY = 40                  # candidate: full training state every 40 steps, latest only (os.replace)
RESUME_MAX = 5                     # the launcher resumes after a memory stop at most this many times

TRAIN_ROOT = "build3/train"        # <timing>/build3/train/<arm>/{calib.json, candidate/, control/}
STOP_DIR = "stopped_at_{step}"


def control_log_mode():
    """The guard the lambda-zero control logs against (it cannot reference itself)."""
    return "static" if GUARD_MODE == "control" else GUARD_MODE


def arm(variant):
    return MIXES[variant]["arm"]


def paths(timing, variant, *, root=None):
    base = Path(root) if root is not None else timing / TRAIN_ROOT / arm(variant)
    return dict(root=base, calib=base / "calib.json", candidate=base / "candidate", control=base / "control")


def mid_save_step(total):
    numerator, denominator = MID_SAVE
    if type(total) is not int or total < 2:
        raise ValueError("The B3 epoch needs at least two optimizer steps")
    return (2 * numerator * total + denominator) // (2 * denominator)


def steps_for(micro_batches, accumulation=8):
    return math.ceil(micro_batches / accumulation)


def progress_step(step, total, reference_steps=PROGRESS_REFERENCE_STEPS):
    return step * reference_steps / total


def progress_reference_ce(reference, step, total, reference_steps=PROGRESS_REFERENCE_STEPS):
    """Map step s of our epoch to s x 216 / total on the reference and interpolate linearly between its logged
    steps (the trainer's interpolation). Past the last logged step (A_lam0full logs 0..210) the value is held."""
    from smodel.train_joint_head import guard_reference_ce

    if not reference:
        raise ValueError("Empty guard reference")
    x = progress_step(step, total, reference_steps)
    x = min(max(x, min(reference)), max(reference))
    return guard_reference_ce(reference, x, interpolate=True)


def json_normal(value):
    return json.loads(json.dumps(value, sort_keys=True))


def mix_report(timing, variant):
    """Read-only pin check (cheap): pinned sha against the file, report.json and mix.sha256."""
    from analysis.exp02 import decision_head as h0

    if variant not in MIXES:
        raise ValueError(f"Unknown B3 variant {variant!r}")
    if MIXES[variant].get("obsolete"):
        raise ValueError(f"B3 {variant}: the pinned mix is obsolete (build a k=1 version of the current mix first)")
    pin = MIXES[variant]["sha256"]
    root = timing / MIXES[variant]["path"]
    report = h0.read_json(root / "report.json")
    listed = (root / "mix.sha256").read_text().split()
    if report["data_sha256"] != pin or listed[:2] != [pin, "mix.jsonl.gz"]:
        raise ValueError(f"B3 {variant}: report.json or mix.sha256 differs from the pinned mix {pin[:8]}")
    if h0.sha256(root / "mix.jsonl.gz") != pin:
        raise ValueError(f"B3 {variant}: mix.jsonl.gz differs from the pinned sha {pin[:8]}")
    return root, report


def load_guard(timing):
    from analysis.exp02 import decision_head as h0
    from analysis.exp02.rl_eot_calibration import rows
    from smodel import joint_head_data as data

    path = timing / GUARD
    if h0.sha256(path) != GUARD_SHA256:
        raise ValueError("B3 CE guard rows changed")
    guard = list(rows(path))
    held = h0.read_json(timing / "b35/data.json")
    data.validate_rows(guard, set(held["heldout_items"]), guard=True)
    if len(guard) != 256 or {r["item"] for r in guard} != set(held["guard_items"]):
        raise ValueError("Invalid CE guard membership")
    return guard, set(held["heldout_items"])


def load_batches(timing, variant):
    """The frozen micro-batches in file order (one line = one micro-batch of up to 8 rows) and the CE guard."""
    from analysis.exp02 import decision_head as h0
    from analysis.exp02.decision_head_h1 import TARGETS
    from analysis.exp02.rl_eot_calibration import rows
    from smodel import joint_head_data as data, joint_head_native as native
    from smodel.joint_head_checkin import accounting

    root, report = mix_report(timing, variant)
    guard, heldout = load_guard(timing)
    batches = list(rows(root / "mix.jsonl.gz"))
    if len(batches) != report["micro_batches"] or any(not 0 < len(b) <= 8 for b in batches):
        raise ValueError("B3 micro-batch count or size differs from report.json")
    for batch in batches:
        data.validate_rows(batch, heldout)
        data.check_pairs(batch)
        if any("kl_indices" in r for r in batch):
            raise ValueError("B3 has no KL replay; unexpected kl_indices")
    positions_sha256 = native.position_digest(batches)
    if positions_sha256 != report["positions_sha256"]:
        raise ValueError("B3 positions differ from report.json")
    counts = accounting(batches)
    if json_normal(counts) != json_normal(report["accounting"]):
        raise ValueError("B3 accounting differs from report.json")
    stats = dict(counts, data_sha256=report["data_sha256"], positions_sha256=positions_sha256,
                 positions=Counter(TARGETS[p[2]] for b in batches for r in b for p in r["positions"]),
                 micro_batches=len(batches), variant=variant, mix=str(root / "mix.jsonl.gz"),
                 report_sha256=h0.sha256(root / "report.json"), guard_sha256=GUARD_SHA256)
    if stats["steps"] != steps_for(len(batches)):
        raise ValueError("B3 step count differs")
    return batches, guard, stats


def verify_progress_reference(timing):
    from analysis.exp02 import decision_head as h0
    from smodel.train_joint_head import read_guard_reference, verify_reference

    path = timing / PROGRESS_REFERENCE
    if h0.sha256(path) != PROGRESS_REFERENCE_SHA256:
        raise ValueError("The progress guard reference changed")
    # As N1d: a complete lambda-zero run on the BT epoch, held-out CE every 10 steps.
    verify_reference(path, dict(tap="last", epochs=1, micro_batch=8, global_batch=64),
                     PROGRESS_REFERENCE_STEPS, GUARD_INTERVAL)
    return path, read_guard_reference(path)


def verify_control(path, identity, limit, interval=GUARD_INTERVAL):
    """A lambda-zero control of the same arm (same mix, positions and BT weights): exact step match up to limit."""
    from analysis.exp02 import decision_head as h0
    from smodel.train_joint_head import guard_reference_ce, read_guard_reference

    info = h0.read_json(path.with_name("run_info.json"))
    done = h0.read_json(path.with_name("DONE_PARTIAL.json"))
    if (any(info.get(k) != v for k, v in identity.items()) or info.get("lambda_value") != 0
            or info.get("tag") != "control" or not info.get("no_save") or done.get("stopped")
            or info.get("guard_interval") != interval):
        raise ValueError("Expected a lambda-zero control of the same B3 arm, mix and initializer")
    reference = read_guard_reference(path)
    for step in range(0, limit + 1, interval):
        guard_reference_ce(reference, step)
    return reference


# ---------------------------------------------------------------- launcher helpers (CPU, read-only)

def outputs_present(out):
    names = ("train_log.jsonl", "final", "final.tmp", "DONE", "DONE_PARTIAL.json", "STOPPED_CE.json")
    if not out.exists():
        return []
    found = [n for n in names if (out / n).exists()]
    return found + sorted(p.name for pattern in ("stopped_at_*", "ckpt_step*") for p in out.glob(pattern))


def count_lines(path):
    import gzip

    with gzip.open(path, "rb") as stream:
        return sum(1 for _ in stream)


def preflight(phase, variant, *, timing, root=None, guard_mode=None, dry=False, resume=False):
    """Pins, prerequisites and existing outputs. Returns (out, steps, mid). Creates nothing."""
    from analysis.exp02 import decision_head as h0

    if phase not in ("calibrate", "control", "train"):
        raise ValueError(f"Unknown phase {phase!r}")
    mode = guard_mode or GUARD_MODE
    if mode not in GUARD_MODES or (phase != "train" and guard_mode not in (None, GUARD_MODE)):
        raise ValueError("--b3-guard applies to the train phase only")
    mix_root, report = mix_report(timing, variant)
    micro = count_lines(mix_root / "mix.jsonl.gz")
    if micro != report["micro_batches"]:
        raise ValueError("Micro-batch count differs from report.json")
    steps = steps_for(micro)
    if steps != report["accounting"]["steps"]:
        raise ValueError("Step count differs from report.json")
    mid = mid_save_step(steps)
    if h0.sha256(timing / GUARD) != GUARD_SHA256:
        raise ValueError("B3 CE guard rows changed")
    where = paths(timing, variant, root=root)
    out = where["root"] if phase == "calibrate" else where["candidate" if phase == "train" else "control"]
    pending = []
    if phase == "calibrate":
        if where["calib"].exists():
            raise ValueError(f"Calibration already exists at {where['calib']}")
    else:
        if not where["calib"].is_file():
            pending.append(f"missing {where['calib']} (run calibrate first)")
        found = outputs_present(out)
        if resume:
            if phase != "train":
                raise ValueError("Resume applies to the train phase only")
            done = [n for n in found if n in ("final", "final.tmp", "DONE", "DONE_PARTIAL.json", "STOPPED_CE.json")
                    or n.startswith("stopped_at_")]
            if done:
                raise ValueError(f"Nothing to resume at {out}: {', '.join(done)}")
            if not (out / "resume/state.pt").is_file():
                pending.append(f"Nothing to resume at {out}: no resume/state.pt")
        elif found:
            raise ValueError(f"Training output already exists at {out}: {', '.join(found)}")
    if phase != "calibrate" and mode == "progress":
        if h0.sha256(timing / PROGRESS_REFERENCE) != PROGRESS_REFERENCE_SHA256:
            raise ValueError("The progress guard reference changed")
    if phase == "train" and mode == "control" and not (where["control"] / "DONE_PARTIAL.json").is_file():
        pending.append(f"missing {where['control']}/DONE_PARTIAL.json (run the control first)")
    for reason in pending:
        if not dry:
            raise ValueError(reason)
        print(f"# preflight (dry run): would refuse now: {reason}", file=sys.stderr)
    return (where["calib"] if phase == "calibrate" else out), steps, mid


def stub(phase, out, steps, mid, *, trip=None, control_save=False, resume=False):
    """Launcher test double: write the shape of each phase's outputs, marked stub, without torch or a GPU."""
    from analysis.exp02 import decision_head as h0

    if phase == "calibrate":
        h0.save_json(out, dict(stub=True, **{"lambda": 1.}))
        return
    out.mkdir(parents=True, exist_ok=True)
    last = trip or steps
    first = json.loads((out / "resume/state.pt").read_text())["step"] + 1 if resume else 0
    with (out / "train_log.jsonl").open("a" if resume else "x") as log:
        for step in range(first, last + 1):
            print(json.dumps(dict(step=step, stub=True)), file=log)
    h0.save_json(out / "run_info.json", dict(stub=True, mid_save_step=mid, end_save_step=steps))
    if phase == "control":
        h0.save_json(out / "DONE_PARTIAL.json", dict(stub=True, step=last, total_steps=steps, stopped=False))
        if control_save:
            (out / "final").mkdir()
            (out / "final/model.safetensors").write_text("stub")
            h0.save_json(out / "final/DONE_PARTIAL.json", dict(stub=True, step=last))
        return
    if mid <= last:
        (out / f"ckpt_step{mid}").mkdir()
        (out / f"ckpt_step{mid}/model.safetensors").write_text("stub")
        h0.save_json(out / f"ckpt_step{mid}/DONE", dict(stub=True, step=mid))
    if trip:
        saved = out / STOP_DIR.format(step=trip)
        saved.mkdir()
        (saved / "model.safetensors").write_text("stub")
        h0.save_json(out / "STOPPED_CE.json", dict(stub=True, step=trip, stopped=True, saved=saved.name))
        raise SystemExit(f"{out.name} exceeded the CE guard (stub)")
    (out / "final").mkdir()
    (out / "final/model.safetensors").write_text("stub")
    h0.save_json(out / "final/DONE", dict(stub=True, step=steps))
    h0.save_json(out / "DONE", dict(stub=True, step=steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    pre = sub.add_parser("preflight", help="read-only pin, prerequisite and output checks; prints OUT STEPS MID")
    pre.add_argument("phase", choices=("calibrate", "control", "train"))
    pre.add_argument("variant", choices=tuple(MIXES))
    pre.add_argument("--guard", choices=GUARD_MODES)
    pre.add_argument("--root", type=Path, help="scratch train root (launcher --stub only)")
    pre.add_argument("--dry-run", action="store_true", help="report missing earlier-phase outputs, do not refuse")
    pre.add_argument("--resume", action="store_true", help="train only: continue a stopped run (resume/state.pt)")
    fake = sub.add_parser("stub", help="launcher test double (no torch, no GPU)")
    fake.add_argument("phase", choices=("calibrate", "control", "train"))
    fake.add_argument("out", type=Path)
    fake.add_argument("steps", type=int)
    fake.add_argument("mid", type=int)
    fake.add_argument("--trip", type=int)
    fake.add_argument("--control-save", action="store_true")
    fake.add_argument("--resume", action="store_true")
    sub.add_parser("constants", help="print the recipe constants as JSON")
    args = parser.parse_args()
    timing = Path(rtpaths.root()) / "runs/timing"
    try:
        if args.action == "preflight":
            out, steps, mid = preflight(args.phase, args.variant, timing=timing, root=args.root,
                                        guard_mode=args.guard, dry=args.dry_run, resume=args.resume)
            print(f"{out}\t{steps}\t{mid}")
        elif args.action == "stub":
            stub(args.phase, args.out, args.steps, args.mid, trip=args.trip, control_save=args.control_save,
                 resume=args.resume)
        else:
            names = [k for k in globals() if k.isupper()]
            print(json.dumps({k: globals()[k] for k in names}, indent=1))
    except (ValueError, OSError) as error:
        raise SystemExit(f"B3 {args.action}: {error}")


if __name__ == "__main__":
    main()
