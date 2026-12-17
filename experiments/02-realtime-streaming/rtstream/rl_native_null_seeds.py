"""Resample locked nulls at steps 0 and 5 or reproduce monitor_0's after-reply draws."""
from rtstream import paths as rtpaths

import argparse
import copy
import json
import math
import os
from pathlib import Path
from statistics import NormalDist
import time

import numpy as np

from analysis.exp02 import p3_metrics, timing_eval
from . import rl_native as rl, rl_native_null_repro as repro, rl_native_paired as paired
from .p4_worker import native_policy

SEEDS = (300160, 300161, 300162, 300163)
STEPS = (0, 5)
N_ITEMS = 349
# Locked paired_step5c violations, independent of the new draws.
STEP5_VIOLATIONS = {
    "null/4098", "null/3696", "null/2760", "null/1217", "null/574", "null/fr_1292",
    "null/fr_128", "null/fr_480", "null/1204", "null/54", "null/653", "null/fr_1239",
}
CONTENT_SCHEMES = {
    "monitor0": "monitor_0 batch seed/original slot, fixed across draws",
    "fresh": "(400160 + zero-based draw index)/non-B index (zero-based)",
}


def schedule(panel, args, content_keys="fresh"):
    """Preserve monitor_0's non-B batch and slot *before* selecting nulls."""
    if content_keys not in CONTENT_SCHEMES:
        raise ValueError(f"Unknown content key scheme {content_keys}")
    plan = {}
    non_b = [s for s in panel if "B" not in s["streams"]]
    for index, spec in enumerate(non_b):
        if spec["task"] != "null":
            continue
        slot = index % args.eval_batch
        content_seed = args.seed + 100000 + index - slot
        plan[spec["id"]] = [
            dict(seed=seed, slot=index, content_keys=content_keys,
                 content_seed=400160 + j if content_keys == "fresh" else content_seed,
                 content_slot=index if content_keys == "fresh" else slot)
            for j, seed in enumerate(SEEDS)
        ]
    if len(plan) != N_ITEMS or len(plan) != sum(s["task"] == "null" for s in panel):
        raise ValueError("Unexpected null stratum")
    return plan


def select_specs(panel, placement):
    nulls = [s for s in panel if s["task"] == "null"]
    if placement == "all":
        return nulls
    if placement != "after_reply":
        raise ValueError(f"Unknown placement {placement}")
    selected = [s for s in nulls if s["event_pos"] == "after_reply"]
    missing = STEP5_VIOLATIONS.difference(s["id"] for s in selected)
    if len(selected) != 86 or missing:
        raise ValueError(f"Expected 86 after-reply nulls, got {len(selected)}, missing violations {sorted(missing)}")
    return selected


def episode_text(row, tok):
    """Match the null definitions export. Clocks are 50 Hz, stops exclusive."""
    spec, arrivals, end = row["spec"], row["arrivals"], row["episode_end"]
    windows = repro.windows(row)
    segments = list(timing_eval.segments(p3_metrics.derive_kinds(row, tok), tok,
                                         opening_positions=set(row["split"])))
    if [clock for clock, _ in segments] != row["opens"]:
        raise ValueError("Reply segments disagree with worker openings")
    # Each locked null has one remark. Keep its context even on silent draws.
    before = min((a[0] for a in arrivals if a[1] == 1 and a[0] <= end), default=None)
    previous = " ".join(text for clock, text in segments if before is not None and clock < before and text)
    openings = [dict(clock=clock, task=spec["text"], previous=previous, reply=text, before=before)
                for clock, text in segments if any(start <= clock < stop for _, start, stop in windows)]
    return dict(remark=spec["event_text"], placement=spec["event_pos"], category=spec["event_sem"],
                windows=windows, previous=previous, openings=openings)


def keys(draw):
    return [f"{draw['seed']}/{draw['slot']}", f"{draw['content_seed']}/{draw['content_slot']}"]


class SeededDraw:
    """Adapt Sampler's scalar seed request to per-episode keys, in worker expansion order."""
    def __init__(self, engine, plan):
        self.engine, self.plan = engine, plan

    def draw(self, request):
        draws = [d for s in request["specs"] for d in self.plan[s["id"]]]
        request["rng_keys"] = [keys(d) for d in draws]
        return self.engine.draw(request)


def components(values):
    """Balanced one-way random effects, variance in fraction squared."""
    n, k = values.shape
    if n < 2 or k < 2:
        raise ValueError("Need repeated draws on at least two items")
    within = float(values.var(axis=1, ddof=1).mean())
    raw = float(values.mean(axis=1).var(ddof=1)) - within / k
    between = max(0., raw)
    return dict(within=within, between_raw=raw, between=between,
                icc=between / (between + within) if between + within else None)


def mde(n, between, within):
    z = NormalDist().inv_cdf(.975) + NormalDist().inv_cdf(.8)
    return {str(k): 100 * z * math.sqrt((between + within / k) / n) for k in (1, 2, 4, 8)}


def estimate(values):
    # Take the within-item, same-seed difference before variance decomposition.
    a, b = values
    diff = components(b - a)
    pairs = [({"rate": x}, {"rate": y}) for x, y in zip(a.mean(1), b.mean(1), strict=True)]
    result = paired.estimate(pairs, "rate")
    result.update(draws_per_checkpoint=a.size, paired_components=diff,
                  mde_pp=mde(len(a), diff["between"], diff["within"]))
    for step, x in zip(STEPS, values, strict=True):
        result[f"step_{step}"] = dict(violations=int(x.sum()), rate=float(x.mean()), **components(x))
    return result


def compare(items, specs, plan):
    observed = {}
    for item in items:
        key = item["step"], item["id"], item["seed"]
        if key in observed or not item["null_eligible"] or item["task"] != "null":
            raise ValueError(f"Bad null draw {key}")
        observed[key] = item
    if len(observed) != len(specs) * len(STEPS) * len(SEEDS):
        raise ValueError("Incomplete paired sample")
    values = np.empty((len(STEPS), len(specs), len(SEEDS)))
    for i, step in enumerate(STEPS):
        for j, spec in enumerate(specs):
            for k, draw in enumerate(plan[spec["id"]]):
                item = observed.get((step, spec["id"], draw["seed"]))
                if not item or item["kind"] != spec["kind"] or not draw.items() <= item.items():
                    raise ValueError("Mismatched paired seed, family or content slot")
                values[i, j, k] = item["null_violation"]
    content_keys = plan[specs[0]["id"]][0]["content_keys"]
    kinds = np.array([s["kind"] for s in specs])
    return dict(overall=estimate(values),
                families={kind: estimate(values[:, kinds == kind]) for kind in sorted(set(kinds))},
                bootstrap=dict(method="paired item percentile on four-seed means",
                               draws=paired.DRAWS, seed=paired.SEED),
                variance="One-way random effects, negative between estimates floored at zero. "
                         "ICC null for zero variance. MDE uses paired differences, normal 80% power, two-sided alpha .05.",
                seed_scheme=dict(seeds=SEEDS, split="seed/non-B index (zero-based)",
                                 content_keys=content_keys, content=CONTENT_SCHEMES[content_keys],
                                 worker="rng_keys overrides both scalar defaults"))


def project(elapsed, phase_s, startup_s, completed, total, step):
    per_draw = (phase_s - startup_s) / completed
    remaining = total - completed
    extra_startup = 0.
    if step == 0:
        remaining += total
        extra_startup = startup_s
    return dict(step=step, elapsed_s=elapsed, phase_s=phase_s, startup_s=startup_s, seconds_per_draw=per_draw,
                completed_in_phase=completed, remaining_draws=remaining,
                projected_s=elapsed + remaining * per_draw + extra_startup)


def execute(storage, out, max_wall_s, cap_gpu_h, content_keys="fresh", placement="all"):
    start = time.monotonic()
    runs = storage / "runs/timing/rl_n1d160"
    root, lock = runs / "main_ab28365/main", runs / "train_code4/lock"
    checkpoints = {0: storage / "runs/timing/b38/N1d160/final", 5: root / "ckpt_5"}
    limits = dict(max_wall_s=max_wall_s, cap_gpu_h=cap_gpu_h)
    paired.fresh_output(out, root.parent, lock, checkpoints[0].parent, runs / "paired_step5c")
    try:
        with rl.deadline(start + max_wall_s):
            rl.write(out / "identity.json", paired.identity(rtpaths.snapshot_path(storage)))
            args, panel, _ = paired.inputs(root, lock, paired.LOCK)
            if args.init != checkpoints[0] or json.loads((checkpoints[5] / "DONE").read_text())["step"] != 5:
                raise ValueError("Unexpected checkpoints")
            plan = schedule(panel, args, content_keys)
            specs = select_specs(panel, placement)
            native_policy()
            rl.torch.manual_seed(args.seed)
            tok = rl.p4_grpo.load_tokenizer(args.init)
            items = []
            batch = args.eval_batch // len(SEEDS)
            with (out / "episodes.jsonl").open("x") as f:
                for step, path in checkpoints.items():
                    phase = copy.copy(args)
                    phase.out = out / f"step_{step}"
                    phase.out.mkdir()
                    engine = rl.Engine(phase)
                    try:
                        sampler = rl.Sampler(phase, SeededDraw(engine, plan), tok, path)
                        begun = time.monotonic()
                        for offset in range(0, len(specs), batch):
                            chunk = specs[offset:offset + batch]
                            rows = sampler.draw(chunk, "null_seeds", SEEDS[0], n=len(SEEDS))
                            for j, row in enumerate(rows):
                                s = chunk[row["gid"]]
                                draw = plan[s["id"]][j % len(SEEDS)]
                                item = dict(rl.monitor.outcomes(row), step=step, kind=s["kind"], **draw,
                                            **episode_text(row, tok))
                                items.append(item)
                                print(json.dumps(item), file=f)
                            f.flush()
                            if offset == 0:
                                now = time.monotonic()
                                projection = project(now-start, now-begun, engine.startup_s, len(rows),
                                                     len(specs) * len(SEEDS), step)
                                projection.update(**limits, projected_gpu_h=projection["projected_s"] / 3600)
                                rl.write(phase.out / "projection.json", projection)
                                print(projection, flush=True)
                                if projection["projected_s"] > max_wall_s:
                                    raise rl.Deadline(f"projection step {step}")
                    finally:
                        engine.close()
            result = compare(items, specs, plan)
            result.update(**limits, placement=placement, checkpoints=checkpoints, holdout_lock=paired.LOCK,
                          wall_s=time.monotonic()-start)
            rl.write(out / "null_seeds.json", result)
    except rl.Deadline as exc:
        rl.write(out / "STOP", dict(reasons=[str(exc)]))
        return rl.TIMEOUT
    if not (out / "null_seeds.json").is_file():
        raise RuntimeError("Missing null_seeds.json")
    return 0


def execute_repro(storage, out, max_wall_s, cap_gpu_h, requests=repro.REQUESTS):
    if not 0 < cap_gpu_h <= .08 or not 0 < max_wall_s <= cap_gpu_h * 3600:
        raise ValueError("Invalid monitor_0 budget")
    start = time.monotonic()
    runs = storage / "runs/timing/rl_n1d160"
    root, lock = runs / "main_ab28365/main", runs / "train_code4/lock"
    checkpoint = storage / "runs/timing/b38/N1d160/final"
    limits = dict(max_wall_s=max_wall_s, cap_gpu_h=cap_gpu_h)
    paired.fresh_output(out, root.parent, lock, checkpoint.parent, runs / "paired_step5c")
    engine = None
    try:
        with rl.deadline(start + max_wall_s):
            rl.write(out / "identity.json", paired.identity(rtpaths.snapshot_path(storage)))
            args, panel, baseline = paired.inputs(root, lock, paired.LOCK)
            if args.init != checkpoint:
                raise ValueError("Expected N1d160")
            args.out = out
            selected = select_specs(panel, "after_reply")
            native_policy()
            tok = rl.p4_grpo.load_tokenizer(args.init)
            batches = repro.prepare(root, args, tok, panel, selected, baseline, requests)
            setup = repro.setup(storage, root, args, batches)
            rl.write(out / "setup.json", setup)
            rl.torch.manual_seed(args.seed)
            engine = rl.Engine(args)
            items = []
            with (out / "episodes.jsonl").open("x") as f:
                begun = time.monotonic()
                for completed, batch in enumerate(batches, 1):
                    rows = engine.draw(batch.request)
                    for item in repro.compare_batch(batch, rows):
                        items.append(item)
                        print(json.dumps(item), file=f)
                    f.flush()
                    if completed == 1:
                        setup["reproduced"] = repro.engine_settings(out)
                        setup["differences"] = repro.differences(setup["archived"], setup["reproduced"])
                        rl.write(out / "setup.json", setup)
                    now = time.monotonic()
                    projection = repro.project(batches, completed, now-start, now-begun-engine.startup_s)
                    projection.update(**limits, startup_s=engine.startup_s)
                    rl.write(out / "projection.json", projection)
                    print(projection, flush=True)
                    if projection["projected_s"] > max_wall_s:
                        raise rl.Deadline(f"projection after chunk {completed}")
            engine.close()
            engine = None
            target_ids = [b.request["specs"][slot]["id"] for b in batches for slot in b.targets]
            if [x["id"] for x in items] != target_ids:
                raise ValueError("Incomplete replay")
            result = repro.summarize(items)
            first = batches[0].serial
            result.update(requests=[b.serial for b in batches], target_ids=target_ids,
                          engine_history=f"Replay starts cold at request {first}. The original engine had "
                                         f"processed requests 0 through {first - 1}.")
            result.update(**limits, keys="monitor0_exact", placement="after_reply", step=0, engine=setup,
                          holdout_lock=paired.LOCK, baseline=root / "monitor_0/episodes.jsonl",
                          clock_hz=50, wall_s=time.monotonic()-start)
            rl.write(out / "repro.json", result)
    except rl.Deadline as exc:
        rl.write(out / "STOP", dict(reasons=[str(exc)]))
        return rl.TIMEOUT
    finally:
        if engine is not None:
            engine.close()
    if not (out / "repro.json").is_file():
        raise RuntimeError("Missing repro.json")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keys", choices=("monitor0_exact",),
                        help="Replay the original step-zero batches for the 86 after-reply nulls")
    parser.add_argument("--requests", nargs="+", type=int, choices=repro.REQUESTS, default=None,
                        help="Replay selected monitor0_exact requests once in archive order (default all)")
    parser.add_argument("--max_wall_s", type=float)
    parser.add_argument("--cap_gpu_h", type=float)
    parser.add_argument("--placement", choices=("all", "after_reply"))
    parser.add_argument("--content_keys", choices=CONTENT_SCHEMES,
                        help="Vary content keys across draws (default fresh) or reuse monitor_0 keys")
    cli = parser.parse_args()
    if cli.keys == "monitor0_exact":
        if cli.placement == "all" or cli.content_keys is not None:
            parser.error("monitor0_exact requires after_reply and sets both keys")
        cap = .08 if cli.cap_gpu_h is None else cli.cap_gpu_h
        wall = min(280., cap * 3600) if cli.max_wall_s is None else cli.max_wall_s
        if not 0 < cap <= .08 or not 0 < wall <= cap * 3600:
            parser.error("Require 0 < --max_wall_s <= --cap_gpu_h * 3600 and cap <= 0.08")
        return execute_repro(Path(rtpaths.root()), cli.out, wall, cap, cli.requests or repro.REQUESTS)
    if cli.requests is not None:
        parser.error("--requests requires --keys monitor0_exact")
    if cli.cap_gpu_h is None:
        cli.cap_gpu_h = .25
    if cli.max_wall_s is None:
        cli.max_wall_s = 880.
    if not 0 < cli.cap_gpu_h <= .5 or not 0 < cli.max_wall_s <= cli.cap_gpu_h * 3600:
        parser.error("Require 0 < --max_wall_s <= --cap_gpu_h * 3600 and cap <= 0.5")
    return execute(Path(rtpaths.root()), cli.out, cli.max_wall_s, cli.cap_gpu_h,
                   cli.content_keys or "fresh", cli.placement or "all")


if __name__ == "__main__":
    raise SystemExit(main())
