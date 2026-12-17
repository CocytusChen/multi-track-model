"""One independent phase-1 full look against the archived N1d160 step zero."""
from rtstream import paths as rtpaths

import argparse
import os
from pathlib import Path
import shutil
import signal
from types import SimpleNamespace

from analysis.exp02.checkin_p2_gate import load, save


def archive(timing):
    return timing / "rl_n1d160/main_v2_amend"


def arguments(timing):
    args = load(timing / "rl_n1d160/main_v2_resume/run_info.json")["args"]
    for k in ("timing_pool", "math_pool", "labels", "receipt", "init"):
        args[k] = Path(args[k])
    return SimpleNamespace(**args)


def baseline(timing):
    from rtstream import rl_native_data as data
    root = archive(timing)
    summary = next(x for x in data.rows(root/"rl_log.jsonl") if x["event"] == "monitor" and x["step"] == 0)
    if summary["stops"]:
        raise ValueError("Invalid phase-1 baseline")
    return summary, list(data.rows(root/"monitor_0/episodes.jsonl")), list(data.rows(root/"monitor_0/greedy.jsonl"))


def prepare(timing, out):
    """Rebuild the frozen panel without touching the training run."""
    from rtstream import rl_native_v2 as v2
    from rtstream import rl_v2_monitor as monitor
    args = arguments(timing)
    args.out = out
    pools, waits, manifest = v2.data.build(timing.parents[1], args)
    if v2.data.fingerprint(manifest) != v2.MANIFEST or manifest["wait_panel_sha"] != args.approved_wait_sha:
        raise ValueError("Changed phase-1 split")
    panel, greedy, _ = v2.rl.locked_panel(args, pools[1], pools[3])
    plan = monitor.schedule(panel, waits, args)
    root = archive(timing)
    monitor.registered_baseline(root, plan, args.wait_ack_exempt)
    base, items, greedy0 = baseline(timing)
    if [x["id"] for x in greedy] != [x["id"] for x in greedy0]:
        raise ValueError("Changed greedy panel")
    (out/"monitor_0").mkdir()
    for name in ("monitor_0/episodes.jsonl", "monitor_0/draws.json", "prereg_limits.json"):
        shutil.copyfile(root/name, out/name)
    # Both checkpoints get the first full post-baseline look, independently.
    return SimpleNamespace(args=args, step=10, out=out, plan=plan, buckets=pools[0], panel=panel,
                           waits=waits+list(map(v2.data.after_wait, waits)), greedy=greedy, base=base,
                           baseline_items=items, baseline_greedy=greedy0, previous_gap=base["gap"],
                           previous_delta=base["greedy_delta_pp"], candidates=[], limits=v2.rl.gate(args.receipt))


def run_monitor(checkpoint, out, parity_read=False):
    from rtstream import rl_native_v2 as v2
    from rtstream.p4_worker import native_policy
    rl = v2.rl
    native_policy()
    v2.reward.verify()
    out.mkdir()
    run = prepare(Path(rtpaths.root())/"runs/timing", out)
    args = run.args
    if parity_read:
        # Build-3 pre-registration Amendment 4: parity report-only with hard stops (candidate reads, no gradient).
        if getattr(args, "parity_amend", None) != v2.monitoring.PARITY_RULE:
            raise ValueError("Expected the 20261213 parity rule in the registered monitor arguments")
        args.parity_amend = v2.monitoring.READ_PARITY_RULE
    args.init = checkpoint
    args.out = out/"monitor_10"
    args.out.mkdir()
    rl.torch.manual_seed(args.seed)
    run.device = "cuda"
    run.tok = rl.p4_grpo.load_tokenizer(checkpoint)
    run.policy = rl.p4_grpo.load_policy(checkpoint, rl.torch.float32).to(run.device).train()
    run.policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    run.policy.config.use_cache = False
    engine = rl.Engine(args)

    def terminate(*_):
        raise SystemExit(124)

    def log(event, **summary):
        save(out/"summary.json", dict(event=event, checkpoint=str(checkpoint), **summary))

    run.log = log
    signal.signal(signal.SIGTERM, terminate)
    try:
        reasons = v2.monitoring.measure(run, rl.Sampler(args, engine, run.tok, checkpoint))
    finally:
        engine.close()
    if not run.candidates:
        raise RuntimeError(f"Incomplete full monitor: {reasons}")
    save(out/"DONE", dict(checkpoint=str(checkpoint), stops=reasons, eligibility=run.candidates[0]))


def report(timing, model):
    from rtstream import rl_native_monitor as monitor, rl_native_data as data
    from rtstream import rl_v2_monitor as v2
    from analysis.exp02.checkin_p2_gate import stat
    base, _, greedy0 = baseline(timing)
    if Path(model["model"]) == timing/"b38/N1d160/final":
        # Reuse the amended full-look reduction without writing in the archive.
        root = archive(timing)
        run = SimpleNamespace(args=arguments(timing), step=0, out=root, base=base,
                              previous_gap=base["gap"], previous_delta=base["greedy_delta_pp"])
        now, greedy = dict(base), greedy0
        draws = load(root/"monitor_0/draws.json")
        paired = {}
        for key, plan in base["paired_stop"]["limits"]["10"].items():
            values = v2.metric(draws, key)
            paired[key] = v2.stats.compare(values, values, plan)
        reasons = v2.full_stops(run, now) + [key for key, result in paired.items() if result["failed"]]
        eligibility = monitor.candidate(0, base, run.args)
    else:
        folder = model["root"].parent/"holdout"
        receipt = load(folder/"DONE")
        now = load(folder/"summary.json")
        if (receipt["checkpoint"] != model["model"] or now["checkpoint"] != model["model"]
                or receipt["stops"] != now["stops"]):
            raise ValueError("Monitor receipt mismatch")
        greedy = list(data.rows(folder/"monitor_10/greedy.jsonl"))
        reasons, eligibility = now["stops"], receipt["eligibility"]
        paired = now["paired_stop"]["metrics"]
    stats = monitor.greedy_stats(greedy, greedy0)
    if stats["greedy_delta_pp"] != now["greedy_delta_pp"]:
        raise ValueError("Greedy summary mismatch")
    by_id = {(r["task"], r["id"]): r["G"] for r in greedy0}
    current = {(r["task"], r["id"]): r["G"] for r in greedy}
    return dict(model=stat(list(current.items())), start=stat(list(by_id.items())),
                delta=stat([(k, v-by_id[k]) for k, v in current.items()]),
                bar="no phase-1 stop", status="FAIL" if reasons else "PASS", stops=reasons,
                greedy=stats, eligibility=eligibility, paired=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--parity-read", action="store_true",
                        help="build-3 Amendment 4: parity report-only with hard stops (candidate reads only)")
    args = parser.parse_args()
    run_monitor(args.checkpoint, args.out, args.parity_read)
