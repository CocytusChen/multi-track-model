"""Opt-in N1d160 main arm. Launch with scripts/rl_n1d160.sh main_v2."""
from rtstream import paths as rtpaths

import argparse
from collections import Counter
import math
import os
from pathlib import Path
import random
import time

import torch

from . import rl_native as rl, rl_native_null_repro as repro, rl_native_paired as paired
from . import rl_v2_data as data, rl_v2_monitor as monitoring, rl_v2_reward as reward
from . import rl_v2_resume as continuation

CAP = 8.
# Approved panel and the complete exclusions including its after-reply variants.
PROPOSAL = "3b07a555bafa7b92e79345292aec1ef23f2fd705686127f1e7e069cb8641c240"
MANIFEST = "a3e604d2e0702627f13688f7c52afd442c3db75fdbbce15bfdcc65bd4fcd1717"


def projection(setup_s, updates, baseline_s, full_only_s):
    calibration = sum(t["calibration_s"] for t in updates)
    mean = (sum(t["elapsed_s"] - t["startup_s"] for t in updates) - calibration) / 2
    # Fresh trainer after 0/5/10/15. Step 0 already includes a cold monitor
    # engine, parity, B, greedy, judge, non-B, four seeds for null and both wait panels.
    trainer = 20 * mean + calibration + 4 * updates[0]["startup_s"]
    looks = {str(k): baseline_s - (full_only_s if k in (5, 15) else 0) for k in monitoring.LOOKS}
    save_margin = 60.  # extra time for persistent checkpoints and optional state
    hours = (setup_s + trainer + baseline_s + sum(looks.values()) + save_margin) / 3600
    return dict(setup_s=setup_s, updates=updates, trainer_s=trainer, mean_update_s=mean,
                baseline_s=baseline_s, looks_s=looks, save_margin_s=save_margin,
                projected_gpu_h=hours, limit_gpu_h=CAP, gpu_stop=hours > CAP,
                line_used_h=2.72, paired_reserve_h=3.4, line_ceiling_h=16.)


class Run(rl.Run):
    def __init__(self, *args, waits):
        super().__init__(*args)
        self.groups = data.schedule(self.buckets, self.args.seed)
        self.waits = waits + list(map(data.after_wait, waits))
        self.plan = monitoring.schedule(self.panel, waits, self.args)
        self.cumulative = Counter()
        self.pushes = []

    def resume_inputs(self, root):
        manifest = rl.resume_manifest(self.args, self.mix, self.limits, self.pool_info,
                                      allowed=continuation.ALLOWED)
        manifest.update(continuation.copy_inputs(root, self.out))
        manifest.update({k: self.source[k] for k in ("source_setup_s", "source_wall_s", "source_s")})
        return root / "resume_5/resume.pt", manifest

    def restore(self, state, root):
        if (state["step"] != 5 or len(state["pushes"]) != 5
                or state["wait_ack_exempt"] != self.args.wait_ack_exempt
                or state["plan"] != self.plan or list(state["plan"]) != list(self.plan)):
            raise ValueError("Invalid v2 step, pushes, wait reading or schedule")
        for key in self.plan:
            if list(state["plan"][key]) != list(self.plan[key]):
                raise ValueError("Changed v2 schedule order")
        monitoring.registered_baseline(self.out, self.plan, state["wait_ack_exempt"])
        super().restore(state, root)
        self.cumulative = Counter(state["cumulative"])
        self.pushes, self.plan = state["pushes"], state["plan"]
        self.args.wait_ack_exempt = state["wait_ack_exempt"]

    def project_resume(self):
        result = continuation.projection(self.source, time.monotonic() - self.resume_started,
                                         self.step, self.update_times, CAP)
        return ["projection"] if self.record_projection(result) else []

    def monitor(self, save):
        if self.step == 0:
            self.allow_save("launch", len(monitoring.LOOKS) * self.checkpoint_bytes(), True)
            # rl.execute already counts setup against the overall deadline.
            remaining = self.args.max_wall_s - self.setup_s
            with rl.deadline(time.monotonic() + remaining, self.args.step_timeout_s):
                return monitoring.look(self)
        reasons = monitoring.look(self)
        if self.step == 5 or (self.step == 10 and not reasons and getattr(self.args, "save_resume_10", False)):
            self.branch(reasons)
        return reasons

    def disk_plan(self):
        budget = self.disk_budget()
        future = sum(s > self.step for s in monitoring.LOOKS)
        required = future * self.checkpoint_bytes()
        # Include future worker IPC and logs. Measured from the first two
        # updates and the complete baseline with a 25% margin.
        worker = self.out / "worker_0"
        batches = min(self.step, 5)  # worker_0 ends when the first look closes it
        if self.args.resume_from:
            batches = min(self.step - 5, 5)
            if not batches:
                worker, batches = self.args.resume_from / "worker_0", 5
        train_bytes = rl.partial_bytes(worker) / batches if worker.exists() else 0
        logs = math.ceil(1.25 * (future * rl.partial_bytes(self.out / "monitor_0")
                                 + (20 - self.step) * train_bytes))
        resume = self.resume_bytes()
        free = budget["free_before"] - required - logs
        return dict(**budget, checkpoint_bytes_remaining=required, projected_log_bytes=logs,
                    resume_bytes=resume, free_end_with_resume=free - resume,
                    disk_stop=free < budget["floor"], branch_save=free - resume >= budget["floor"])

    def branch(self, reasons):
        kind = f"resume_{self.step}"
        disk = self.disk_plan()
        if not disk["branch_save"]:
            self.log_save(dict(step=self.step, kind=kind, action="skip", reason="projected_floor", **disk))
            return
        needed = disk["resume_bytes"]
        if self.step == 10:
            needed += disk["checkpoint_bytes_remaining"] + disk["projected_log_bytes"]
        if not self.allow_save(kind, needed, False):
            return
        directory = self.out / kind
        directory.mkdir()
        tmp = directory / "resume.pt.tmp"
        # Schedule and refill order are deterministic functions of the locked
        # pools, seed and next step. Retain all other continuation state.
        state = dict(policy=self.policy.state_dict(), opt=self.opt.state_dict(), step=self.step,
                     lambda_initial=self.initial, history=self.history, baseline=self.base,
                     previous_gap=self.previous_gap, candidates=self.candidates,
                     torch_rng=torch.get_rng_state(), seed=self.args.seed, python_rng=random.getstate(),
                     aux_used=self.aux_used, previous_delta=self.previous_delta, calibration=self.calibration,
                     baseline_items=self.baseline_items, baseline_greedy=self.baseline_greedy,
                     wait_ack_exempt=self.args.wait_ack_exempt, cumulative=dict(self.cumulative),
                     pushes=self.pushes, plan=self.plan)
        if self.device == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state()
        try:
            torch.save(state, tmp)
            tmp.replace(directory / "resume.pt")
            paths = [f"{kind}/resume.pt", f"ckpt_{self.step}/model.safetensors", "exclusions.json",
                     "monitor_0/draws.json", "prereg_limits.json", "run_info.json"]
            rl.write(directory / "manifest.json", dict(step=self.step, stops=reasons, disk=disk,
                     hashes={p: rl.data.digest(self.out / p) for p in paths}))
        except (Exception, rl.Deadline) as exc:
            self.failed_save(kind, directory, exc)
        self.log_save(dict(step=self.step, kind=kind, action="saved", **disk))

    def project(self):
        result = projection(self.setup_s, self.update_times, self.monitor_s,
                            self.base["full_only_s"])
        return self.record_projection(result)

    def record_projection(self, result):
        disk = self.disk_plan()
        rl.write(self.out / "projection.json", dict(**result, **disk, final_resume=False,
                                                   stop=disk["disk_stop"] or result["gpu_stop"]))
        self.log("projection", **result, **disk)
        self.allow_save("projection", disk["checkpoint_bytes_remaining"] + disk["projected_log_bytes"],
                        True, disk)
        return result["gpu_stop"]

    def note(self, report):
        path = self.out / "NOTE"
        if self.step >= 5 and report["cumulative_share"] > .2 and not path.exists():
            message = (f"Step {self.step} strict-side share {report['cumulative_share']:.2%} exceeds 20%. "
                       f"Counts {report['cumulative']}. Continuing.")
            path.write_text(message + "\n")
            print(message, flush=True)

    def update(self):
        start = time.monotonic()
        a, t = self.args, self.step
        if not (self.out / "prereg_limits.json").is_file():
            raise ValueError("Missing step-zero preregistration")
        startup = self.engine.startup_s
        specs = self.groups[t]
        strata = data.counts(specs)
        rows = self.draw(specs, "train", a.seed + t, a.G)
        records = [r for row in rows if (r := reward.score(row, self.tok, a.wait_ack_exempt)) is not None]
        report = reward.summarize(records, self.cumulative, a.wait_ack_exempt)
        uniform = rl.reward.assign(rows, self.parser.reply, dict(A=a.w_A, B=a.w_B, C=a.w_C), a.G)
        pressure = reward.push(rows)
        self.pushes.append(pressure)
        outcomes = [rl.monitor.outcomes(r) for r in rows]
        rates = rl.monitor.rates(outcomes)
        aux = next(self.aux) if t == 0 or rl.loss.training_weight(self.initial, t, a) else None
        stats = rl.loss.gradients(self.policy, self.ref, self.tok, rows, aux, a, t, self.initial)
        with rl.defer_alarm():
            self.opt.step()
            self.step += 1
            self.initial = stats["lambda_initial"]
            self.aux_used += int(aux is not None)
            if t == 0:
                self.calibration = {k: stats[k] for k in ("pg_norm", "survival_norm", "lambda_initial")}
            self.history.append(rates)
        self.opt.zero_grad(set_to_none=True)
        self.log("update", batch=t, rates=rates, uniform=uniform, strata=strata, null_v2=report, push=pressure,
                 b_shares=dict(math=1., gsm8k=0.), stream_shares=dict(A=35/64, B=13/64, C=16/64),
                 b_episodes=[r for r in outcomes if "B" in r], c3=rl.p4_grpo.c3_stats(rows), **stats)
        self.note(report)
        save = self.checkpoint(self.step in monitoring.LOOKS)
        if self.step <= 2 or (a.resume_from and self.step <= 7):
            self.update_times.append(dict(elapsed_s=time.monotonic() - start,
                                          startup_s=self.engine.startup_s - startup,
                                          calibration_s=stats.get("calibration_s", 0.)))
        if a.resume_from and self.step == 7:
            return self.project_resume()
        if self.step == 2:
            ratio = reward.pooled(self.pushes)
            self.log("null_push_ratio", **ratio)
            reasons = ["null_push_ratio"] if ratio["stop"] else []
            if self.project():
                reasons.append("projection")
            return reasons
        return self.monitor(save) if save else []


def setup(args, engine, *, device="cuda"):
    from .p4_worker import native_policy
    storage = Path(rtpaths.root())
    native_policy()
    reward.verify()
    rl.write(args.out / "identity.json", paired.identity(rtpaths.snapshot_path(storage)))
    if (rl.data.digest(args.init / "model.safetensors") != repro.WEIGHTS_SHA256
            or rl.data.digest(args.labels) != paired.LABELS):
        raise ValueError("N1d160 weights or timing labels changed")
    pools, waits, manifest = data.build(storage, args)
    if manifest["wait_panel_sha"] != args.approved_wait_sha or data.fingerprint(manifest) != MANIFEST:
        raise ValueError("Wait proposal or exclusions changed. Review required")
    rl.write(args.out / "exclusions.json", manifest)
    panel = rl.locked_panel(args, pools[1], pools[3])
    mix = rl.data.resolve_mix(args.init, args.ref)
    if (rl.data.digest(mix) != "45d81d5f453296bb8c5873f8f5cddc6c7c3240e25583a4b3177158773267d65a"
            or rl.data.digest(args.receipt) != "c04106491edf748d5521250a29744ae3c60392dd6d80ef2e4b81083e251f944b"):
        raise ValueError("Changed survival mix or parity receipt")
    limits = rl.gate(args.receipt)
    torch.manual_seed(args.seed)
    tok = rl.p4_grpo.load_tokenizer(args.init)
    policy = rl.p4_grpo.load_policy(args.init, torch.float32).to(device).train()
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.config.use_cache = False
    ref = rl.p4_grpo.load_policy(args.ref, torch.bfloat16).to(device).eval().requires_grad_(False)
    ref.config.use_cache = False
    return Run(args, engine, policy, ref, tok, pools, mix, limits, panel, waits=waits)


def options(storage, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--approved_wait_sha", required=True, choices=[PROPOSAL])
    parser.add_argument("--resume_from", type=Path, help="Source v2 run containing a passed resume_5")
    parser.add_argument("--length_amend", choices=[monitoring.LENGTH_RULE], default=argparse.SUPPRESS,
                        help="Use the paired p95 bootstrap and 10%% seconds cap at full looks")
    parser.add_argument("--save_resume_10", action="store_true", default=argparse.SUPPRESS,
                        help="Save passing step-10 state if projected end free space stays at least 30 GiB")
    parser.add_argument("--wait_ack_exempt", action="store_true",
                        help="Allow one v2 acknowledgement within 2 s of an explicit wait in reward and paired stops")
    parser.add_argument("--parity_amend", choices=[monitoring.PARITY_RULE], default=argparse.SUPPRESS,
                        help="Apply branch 1 after review of the stored parity draw")
    parser.add_argument("--parity_locate", default=argparse.SUPPRESS,
                        help="Path to the reviewed locate.json for branch 1")
    parser.set_defaults(second_timing_seed=False)
    parser.add_argument("--step_timeout_s", type=float, default=5400.)
    parser.add_argument("--max_wall_s", type=float, default=CAP * 3600)
    opts = parser.parse_args(argv)
    if hasattr(opts, "parity_amend") != hasattr(opts, "parity_locate"):
        parser.error("--parity_amend and --parity_locate must be supplied together")
    if hasattr(opts, "parity_locate") and not Path(opts.parity_locate).is_file():
        parser.error("--parity_locate must name an existing file")
    if not (0 < opts.max_wall_s <= CAP * 3600 and 0 < opts.step_timeout_s <= 5400):
        parser.error("Invalid deadline")
    init = str(storage / "runs/timing/b38/N1d160/final")
    args = rl.parser(storage).parse_args(["--init", init, "--ref", init, "--out", str(opts.out),
                                        "--holdout_lock", paired.LOCK, "--no_branch_save",
                                        "--min_free_gib", "30", "--projection_limit_h", str(CAP)])
    vars(args).update(vars(opts))
    return args


def execute(args, setup_run, engine):
    if args.resume_from:
        started = time.monotonic()
        source = continuation.timing(args.resume_from)

        def resume_setup(a, e):
            run = setup_run(a, e)
            run.source, run.resume_started = source, started
            return run

        code = rl.execute(args, resume_setup, engine, prior_s=source["source_s"])
    else:
        code = rl.execute(args, setup_run, engine)
    # Do not let gpujob3 mark a stopped arm DONE, including simultaneous
    # pressure and budget stops. Preserve the timeout code.
    return code or (rl.PROJECTION if (args.out / "STOP").exists() else 0)


def main():
    storage = Path(rtpaths.root())
    args = options(storage)
    root = storage / "runs/timing/rl_n1d160"
    paired.fresh_output(args.out, root / "main_ab28365", root / "diag_null", args.init.parent,
                        root / "train_code4/lock", storage / "runs/rt_p3/wait_scale2",
                        root / "main_v2_amend", *([args.resume_from] if args.resume_from else []))
    if hasattr(args, "parity_amend"):
        rl.write(args.out / "parity_branch.json",
                 dict(branch=1, rule=args.parity_amend, rule_commit="e8a47b5",
                      locate=args.parity_locate, locate_sha256=rl.data.digest(Path(args.parity_locate))))
    return execute(args, setup, rl.Engine(args))


if __name__ == "__main__":
    raise SystemExit(main())
