"""Pre-registered paired holdout check. Only the worker loads checkpoint weights."""
from rtstream import paths as rtpaths

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from . import rl_native_data as data, rl_native_monitor as monitor

LOCK = "2855292777100cea9ea5303bbd35eeda12cbc8604520db5cfdac872211bb65dd"
HELDOUT = "ad0a90238b98cca643f953f4596cebfd058a00fe3a66a313dae0a25234a2656c"
LABELS = "ebb5d3c8f9b4766a283716476ba031abeefa4c4e4befce2ed12a53dfd390fb2f"
RUN_INFO = "497358875434c9f75c24a69bcfcd5064b262ecb0a8a5e60e14b61db7ac4b47e3"
BASELINE = "77368345bea453a8993c61528f949d9539c3c2632dd7e728955f1d3e4c70801a"
LIMITS = dict(zip(monitor.EARLY, (2., 1.5, 1.), strict=True))
DRAWS, SEED = 10000, 160
METRICS = (*monitor.EARLY, "too_late", "no_reply", "heavy", "B", "C")


def indexed(rows):
    result = {}
    for row in rows:
        key = row["task"], row["id"]
        if key in result:
            raise ValueError(f"Duplicate item {key}")
        result[key] = row
    return result


def eligible(row, key):
    return key in row and (key != "null_violation" or row["null_eligible"])


def estimate(pairs, key):
    if not pairs:
        return dict(n=0, baseline=None, current=None, delta_pp=None, ci95_pp=None)
    values = np.asarray([(a[key], b[key]) for a, b in pairs], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite {key}")
    diff = values[:, 1] - values[:, 0]
    n = len(diff)
    rng = np.random.default_rng(SEED)
    draws = np.empty(DRAWS)
    for start in range(0, DRAWS, 250):
        batch = draws[start:start + 250]
        batch[:] = 100 * rng.choice(diff, (len(batch), n)).sum(axis=1) / n
    return dict(n=n, baseline=float(values[:, 0].mean()), current=float(values[:, 1].mean()),
                delta_pp=100 * float(diff.sum()) / n, ci95_pp=np.quantile(draws, [.025, .975]).tolist())


def spec_key(s):
    return s.get("set", s["task"]), s["id"]


def compare(baseline, items, panel, *, early_only=False):
    before, after = indexed(baseline), indexed(items)
    specs = {spec_key(s): s for s in panel}
    if len(specs) != len(panel) or before.keys() != after.keys() or before.keys() != specs.keys():
        raise ValueError("Mismatched paired item sets or duplicate panel")
    metrics, families, failed = {}, {}, []
    for key in monitor.EARLY if early_only else METRICS:
        pairs = []
        groups = defaultdict(list)
        for ident, a in before.items():
            b, s = after[ident], specs[ident]
            if eligible(a, key) != eligible(b, key):
                raise ValueError(f"Mismatched {key} denominator at {ident}")
            if eligible(a, key):
                pairs.append((a, b))
                family = s.get("context") or s.get("kind") or s.get("suite") or "unknown"
                groups[f"{ident[0]}/{family}"].append((a, b))
        metrics[key] = result = estimate(pairs, key)
        if key in LIMITS:
            if not pairs:
                raise ValueError(f"Empty required stratum {key}")
            families[key] = {k: estimate(v, key) for k, v in sorted(groups.items())}
            if result["ci95_pp"][0] > 0 or result["delta_pp"] > LIMITS[key]:
                failed.append(key)
    return dict(metrics=metrics, families=families, limits_pp=LIMITS, failed=failed,
                decision="stop" if failed else "resume", n=len(items), early_only=early_only,
                bootstrap=dict(draws=DRAWS, seed=SEED, method="paired item percentile"))


def diagnostic(root, baseline, args):
    # The update log retains only B episodes. Recover timing outcomes from the
    # corresponding retained Worker IPC files, verifying the logged reductions.
    updates = [r for r in data.rows(root / "rl_log.jsonl") if r["event"] == "update" and r["step"] <= 5]
    if [r["step"] for r in updates] != list(range(1, 6)):
        raise ValueError("Expected updates 1–5")
    groups = defaultdict(list)
    for i, update in enumerate(updates):
        worker = root / "worker_1"
        req = json.loads((worker / f"req_{i}.json").read_bytes())
        rows = json.loads((worker / f"res_{i}.json").read_bytes())["results"]
        if (req["tag"] != "train" or req["seed"] != args.seed + i or req["n"] != args.G
                or len(rows) != len(req["specs"]) * args.G):
            raise ValueError("Unexpected training request")
        outcomes = [monitor.outcomes(r) for r in rows]
        for j, r in enumerate(rows):
            gid = j // args.G
            if r["gid"] != gid or r["spec"]["id"] != req["specs"][gid]["id"]:
                raise ValueError("Invalid prompt cluster")
        rates = monitor.rates(outcomes)
        for key in LIMITS:
            if rates[key] != update["rates"][key]:
                raise ValueError(f"Update {i+1} {key} disagrees with worker")
            for j in range(0, len(rows), args.G):
                group = [r[key] for r in outcomes[j:j+args.G] if eligible(r, key)]
                if group:
                    groups[key].append((sum(group), len(group)))
    base = monitor.rates(baseline)
    result = {}
    for key, clusters in groups.items():
        m = len(clusters)
        hits, n = map(sum, zip(*clusters))
        p = hits / n
        a = base[key]
        q = a["rate"]
        # Independent prompt clusters for training, individual items for step zero.
        var = m / (m - 1) * sum((h - p * size)**2 for h, size in clusters) / n**2
        se = math.sqrt(var + q * (1 - q) / (a["n"] - 1))
        result[key] = dict(clusters=m, hits=hits, n=n, rate=p, baseline=q, se=se,
                           z=(p - q) / se if se else None)
    return dict(clustered=result, original=monitor.early_z(base, [r["rates"] for r in updates]),
                source="worker_1/res_0..4, checked against rl_log.jsonl updates 1–5")


def identity(snapshot, current=Path(__file__).resolve().parents[1]):
    """Closed list of transitive local imports, including conditional imports."""
    manifest = json.loads(Path(__file__).with_name("rl_native_decode.json").read_text())
    if (snapshot / "COMMIT").read_text().strip() != manifest["commit"]:
        raise ValueError("Wrong decode snapshot")
    checked = {}
    for name, frozen in manifest["files"].items():
        old, new = data.digest(snapshot / name), data.digest(current / name)
        exception = manifest["exceptions"].get(name, {})
        if old != frozen or new != exception.get("sha256", frozen):
            raise ValueError(f"Unreviewed decode change in {name}")
        checked[name] = dict(snapshot=old, current=new, reason=exception.get("reason"))
    return checked


def fresh_output(out, *sources):
    for source in sources:
        if out.resolve().is_relative_to(source.resolve()):
            raise ValueError(f"Output under read-only input {source}")
    out.mkdir(parents=True, exist_ok=False)


def check_reference(root):
    if (data.digest(root / "run_info.json") != RUN_INFO or
            data.digest(root / "monitor_0/episodes.jsonl") != BASELINE):
        raise ValueError("Changed ab28365 run configuration or monitor_0")
    info = json.loads((root / "run_info.json").read_text())
    if data.digest(Path(info["args"]["labels"])) != LABELS:
        raise ValueError("Changed timing labels")
    return info


def inputs(root, lock_dir, lock):
    info = check_reference(root)
    args = argparse.Namespace(**info["args"])
    if (args.holdout_lock != lock or lock != LOCK or data.digest(lock_dir / "heldout.jsonl") != HELDOUT
            or any(data.digest(d / "holdout_subsample.json") != lock for d in (lock_dir, root))
            or data.digest(root / "split.json") != data.digest(lock_dir / "split.json")):
        raise ValueError("Holdout lock mismatch")
    for key in ("init", "worker_python", "labels"):
        setattr(args, key, Path(getattr(args, key)))
    ids = json.loads((lock_dir / "holdout_subsample.json").read_text())
    panel = data.monitor_sample(list(data.rows(lock_dir / "heldout.jsonl")), args.seed)
    base = list(data.rows(root / "monitor_0/episodes.jsonl"))
    if (len(panel) != 1459 or [s["id"] for s in panel] != ids or
            list(indexed(base)) != [spec_key(s) for s in panel]):
        raise ValueError("Unexpected baseline or panel order")
    return args, panel, base


def sample(args, engine, tok, checkpoint, panel):
    from .rl_native import Sampler

    reader = Sampler(args, engine, tok, checkpoint)
    for is_b, tag in ((True, "judge"), (False, "holdout")):
        specs = [s for s in panel if ("B" in s["streams"]) == is_b]
        for item in reader.sample(specs, tag):
            item.pop("judge", None)
            yield item


def project_time(elapsed, startup):
    # Matched monitor_0 worker.log B rollout + score seconds, in order.
    scale = (elapsed - startup) / 262.5
    remaining_b = scale * (238.9 + 133.4)
    non_b = 970.45  # main projection.json full_extra_s
    return dict(elapsed_s=elapsed, startup_s=startup, remaining_b_s=remaining_b,
                non_b_s=non_b, projected_s=elapsed + remaining_b + non_b)


def main():
    from . import rl_native as rl
    from .p4_worker import native_policy

    storage = Path(rtpaths.root())
    runs = storage / "runs/timing/rl_n1d160"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--main_out", type=Path, default=runs / "main_ab28365/main")
    ap.add_argument("--lock_dir", type=Path, default=runs / "train_code4/lock")
    ap.add_argument("--holdout_lock", default=LOCK)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max_wall_s", type=float, default=1770.)
    ap.add_argument("--cap_gpu_h", type=float, default=0.5)
    cli = ap.parse_args()
    if not math.isfinite(cli.cap_gpu_h) or not 0 < cli.max_wall_s <= cli.cap_gpu_h * 3600:
        ap.error("--cap_gpu_h must be finite and 0 < --max_wall_s <= --cap_gpu_h * 3600")
    limits = dict(max_wall_s=cli.max_wall_s, cap_gpu_h=cli.cap_gpu_h)
    started = time.monotonic()
    out = cli.out
    fresh_output(out, cli.main_out.parent, cli.lock_dir, cli.checkpoint)
    engine = None
    try:
        with rl.deadline(started + cli.max_wall_s):
            rl.write(out / "identity.json", identity(rtpaths.snapshot_path(storage)))
            args, panel, base = inputs(cli.main_out, cli.lock_dir, cli.holdout_lock)
            args.out = out
            step = json.loads((cli.checkpoint / "DONE").read_text())["step"]
            early_z = diagnostic(cli.main_out, base, args)
            native_policy()
            rl.torch.manual_seed(args.seed)
            tok = rl.p4_grpo.load_tokenizer(args.init)
            engine = rl.Engine(args)
            items = []
            ready = time.monotonic() - started
            with (out / "episodes.jsonl").open("x") as f:
                for item in sample(args, engine, tok, cli.checkpoint, panel):
                    print(json.dumps(item), file=f)
                    items.append(item)
                    if len(items) == args.eval_batch:
                        elapsed = time.monotonic() - started
                        # Use separate original B/non-B timings, scaling only the B segment.
                        projection = project_time(elapsed, ready + engine.startup_s)
                        projection.update(**limits, limit_s=cli.max_wall_s,
                                          projected_gpu_h=projection["projected_s"] / 3600)
                        rl.write(out / "projection.json", projection)
                        if projection["projected_s"] > cli.max_wall_s:
                            raise rl.Deadline("projection")
            engine.close()
            engine = None
            result = compare(base, items, panel)
            result.update(**limits, checkpoint=str(cli.checkpoint), step=step, holdout_lock=args.holdout_lock,
                          baseline=str(cli.main_out / "monitor_0/episodes.jsonl"),
                          early_z=early_z, wall_s=time.monotonic() - started)
            rl.write(out / "paired.json", result)
            print(result["decision"], result["failed"])
    except rl.Deadline as exc:
        rl.write(out / "STOP", dict(reasons=[str(exc)]))
        return rl.TIMEOUT
    finally:
        if engine is not None:
            engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
