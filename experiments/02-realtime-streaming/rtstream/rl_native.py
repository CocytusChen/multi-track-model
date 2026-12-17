"""One-GPU native RL. Launch via scripts/rl_n1d160.sh in the trainer environment."""
from rtstream import paths as rtpaths

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import time

import torch

from analysis.exp02 import rl_native_judge as judge
from analysis.exp02.retention_r1_structure import Segments
from . import p4_grpo, rl_gate, rl_native_data as data, rl_native_monitor as monitor
from . import rl_native_loss as loss, rl_native_reward as reward, rl_native_step5 as step5

PASS = "FIRST_CHECKPOINT_PASSED"
TIMEOUT = 124
PROJECTION = 3
FULL = (0, 10, 20)
REQUIRED_CHECKPOINTS = {5, 10, 15, 20}
SAVE_OVERHEAD = 16 * 2**20  # headers, allocation rounding and non-tensor state
TRANSPORT_ROOT = None  # Override for callers with an isolated transport directory.


def check_at(args, step):
    return step in FULL or step in args.save_at or step == 5 or step % args.monitor_every == 0


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n")
    tmp.replace(path)


class Deadline(BaseException):
    pass


class SaveStop(Exception):
    def __init__(self, receipt, reason="disk"):
        super().__init__(receipt)
        self.marker = dict(receipt, reasons=[reason])


def check_partial_saves(out):
    paths = [p for p in out.glob("ckpt_*.tmp") if p.stem[5:].isdigit()]
    for path in (out / "resume.pt.tmp", out / "resume_10/resume.pt.tmp"):
        if os.path.lexists(path):
            paths.append(path)
    if paths:
        raise FileExistsError("Partial saves found. List these paths for deletion approval:\n"
                              + "\n".join(map(str, sorted(paths))))


def partial_bytes(path):
    if not os.path.lexists(path):
        return 0
    if path.is_symlink() or not path.is_dir():
        return path.lstat().st_size
    # Like du, count allocated 512-byte blocks once per inode, including directories.
    seen = set()
    total = 0
    for item in (path, *path.rglob("*")):
        stat = item.lstat()
        key = stat.st_dev, stat.st_ino
        if key not in seen:
            total += stat.st_blocks * 512
            seen.add(key)
    return total


@contextmanager
def deadline(end, step_timeout=None):
    remaining = end - time.monotonic()
    overall = step_timeout is None or remaining <= step_timeout

    def expired(*_):
        raise Deadline("max_wall_s" if overall else "step_timeout_s")

    if remaining <= 0:
        expired()
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining if overall else step_timeout)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@contextmanager
def defer_alarm():
    old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


class Engine:
    """Own a single rollout or judge subprocess, each in a fresh process group."""
    def __init__(self, args):
        self.args = args
        self.proc = None
        self.generation = 0
        self.startup_s = 0.

    def launch(self, *command):
        with (self.args.out / "worker.log").open("a") as log:
            self.proc = subprocess.Popen([self.args.worker_python, *command], stdout=log, stderr=subprocess.STDOUT,
                                         env=dict(os.environ, RT_MODEL=str(self.args.init)),
                                         start_new_session=True)

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait()
            self.proc = None

    def wait_for(self, path):
        while not path.is_file():
            if self.proc.poll() is not None:
                raise RuntimeError(f"Worker exited before {path.name}, see worker.log")
            time.sleep(.1)

    def draw(self, request):
        if self.proc is None:
            start = time.monotonic()
            self.ctl = self.args.out / f"worker_{self.generation}"
            self.generation += 1
            self.ctl.mkdir()
            self.serial = 0
            torch.cuda.empty_cache()
            self.launch("-m", "rtstream.p4_worker", "--model", request["weights"], "--ctl", self.ctl,
                        "--gpu_mem", str(self.args.gpu_mem))
            self.wait_for(self.ctl / "READY")
            self.startup_s += time.monotonic() - start
        k = self.serial
        self.serial += 1
        write(self.ctl / f"req_{k}.json", dict(request, retain_request=True))
        path = self.ctl / f"res_{k}.json"
        self.wait_for(path)
        result = json.loads(path.read_bytes())
        return result["results"]

    def evaluate(self, directory):
        # The judge uses half the GPU. Release vLLM and unused trainer allocations first.
        (self.ctl / "STOP").touch()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass
        self.close()
        torch.cuda.empty_cache()
        self.launch("-m", "analysis.exp02.rl_native_judge", "judge", directory)
        if self.proc.wait():
            raise RuntimeError("Judge failed, see worker.log")
        self.proc = None
        return judge.load(directory / "verdicts.jsonl")


def stage(args):
    if args.branch_from:
        if (not args.ablation_branch or args.resume_from or args.main_out or args.b_feasibility
                or args.final_resume or args.min_free_gib_save < 25 or args.steps != 20
                or args.save_at != [5, 10, 15, 20] or args.monitor_every != 5):
            raise ValueError("Invalid step-5 ablation schedule, source or save settings")
        step5.decision(args)
        args.aux_s_keep = args.paired_stop = args.no_branch_save = True
    elif args.paired_step5:
        raise ValueError("--paired_step5 requires --branch_from")
    elif args.ablation_branch:
        if not args.main_out or args.b_feasibility or args.steps != 20 or 10 not in args.save_at:
            raise ValueError("ablation_branch needs --main_out and a 20-step training schedule with save 10")
        args.aux_s_keep = True
    elif args.aux_s_keep:
        marker = args.main_out / PASS if args.main_out else None
        if not marker or not marker.is_file():
            raise ValueError(f"--aux_s_keep requires --main_out with {PASS}")
        proof = json.loads(marker.read_text())
        if proof != stage_key(args):
            raise ValueError("Primary first checkpoint marker does not match this launch")


def stage_key(args):
    return dict(init=str(args.init.resolve()), seed=args.seed, first=min(args.save_at),
                holdout_lock=args.holdout_lock,
                timing=data.digest(args.timing_pool), math=data.digest(args.math_pool),
                mix=args.mix, math_mix=args.math_mix, extractor=args.b_gsm8k_extractor,
                steps=args.steps, saves=args.save_at, groups=args.groups_per_step, G=args.G,
                horizon_s=args.horizon_s, weights=[args.w_A, args.w_B, args.w_C])


def gate(path):
    receipt = json.loads(path.read_text())
    config = receipt["config"]
    if (receipt["statement"] != rl_gate.STATEMENT or
            any(config[k] != v for k, v in dict(T_c=.3, T_r=1., exact_r=True, content_draw="full",
                                                split_from="raw", control_k=20).items())):
        raise ValueError("Gate is not for the exact native rollout law")
    limits = receipt["tolerances"]
    for k in rl_gate.TERMS:
        for field in rl_gate.FIELDS:
            if limits[k][field] != rl_gate.tolerance(receipt["calibration"][k][field]):
                raise ValueError("Frozen gate tolerance mismatch")
    return limits


def locked_panel(args, hold, info):
    panel, greedy, split, sha = data.write_panel(args.out, hold, info, args.seed)
    if sha != args.holdout_lock:
        raise ValueError(f"--holdout_lock mismatch: expected {args.holdout_lock}, computed {sha}")
    return panel, greedy, split


class Sampler:
    def __init__(self, args, engine, tok, weights):
        self.args, self.engine, self.tok, self.weights = args, engine, tok, weights
        self.parser = Segments(tok)

    def draw(self, specs, tag, seed, n=1):
        a = self.args
        req = dict(weights=str(self.weights), specs=[dict(s, horizon_s=a.horizon_s) for s in specs],
                   n=n, seed=seed, content_seed=seed, T_c=0. if tag == "greedy" else .3, T_r=1.,
                   tag=tag, reward="parity" if tag == "parity" else "native_abc",
                   observe_c3=tag == "parity", max_model_tokens=a.max_model_tokens,
                   timing_labels=str(a.labels), b_gsm8k_extractor=a.b_gsm8k_extractor)
        rows = self.engine.draw(req)
        if (len(rows) != n * len(specs) or any(
                r["spec"]["id"] != specs[i // n]["id"] or r["gid"] != i // n or not r.get("exact_r")
                or (tag != "greedy" and r.get("content_draw") != "full") for i, r in enumerate(rows))):
            raise ValueError("Worker returned unexpected episodes")
        return rows

    def sample(self, specs, tag):
        # Identical ID order, chunking and RNG slots at all saves, including step zero.
        for start in range(0, len(specs), self.args.eval_batch):
            chunk = specs[start:start + self.args.eval_batch]
            for row in self.draw(chunk, tag, self.args.seed + 100000 + start):
                yield monitor.episode(row, self.parser, self.tok, judge_only=tag == "judge_only")


class Run(Sampler):
    def __init__(self, args, engine, policy, ref, tok, pools, mix, limits, monitoring):
        super().__init__(args, engine, tok, args.init)
        self.policy, self.ref = policy, ref
        self.buckets, self.hold, excluded, _ = pools
        self.mix = mix
        self.aux = data.survival_batches(mix, excluded)
        self.aux_used = 0
        self.previous_delta = 0.
        self.baseline_items, self.baseline_greedy = [], []
        self.update_times = []
        self.limits, self.out = limits, args.out
        self.transport_dir = self.transport = None
        self.opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(.9, .99), weight_decay=0., foreach=False)
        self.history, self.candidates = [], []
        self.step, self.initial, self.base, self.previous_gap = 0, None, None, None
        self.device = next(policy.parameters()).device.type
        self.panel, self.greedy, self.pool_info = monitoring
        self.started = time.monotonic()
        write(self.out / "run_info.json", dict(args=vars(args), mix=mix, mix_sha=data.digest(mix),
                                              gate_sha=data.digest(args.receipt), tolerances=limits,
                                              T_c=.3, T_r=1., exact_r=True, content_draw="full"))
        write(self.out / "selection.json", monitor.selection([]))

    def log(self, event, **values):
        entry = dict(event=event, step=self.step, wall_s=time.monotonic() - self.started, **values)
        with (self.out / "rl_log.jsonl").open("a") as f:
            print(json.dumps(entry, allow_nan=False), file=f)

    def feasibility(self):
        args = argparse.Namespace(**vars(self.args))
        args.groups_per_step, args.mix, args.math_mix = 32, [0, 1, 0], [0, 1]
        specs = data.sample(self.buckets, args, 0)
        rows = self.draw(specs, "b_feasibility", args.seed, 8)
        hits = [sum(r["terms"]["correct"] for r in rows[i:i+8]) for i in range(0, len(rows), 8)]
        report = dict(seed=args.seed, G=8, groups=len(specs), mixed=sum(0 < h < 8 for h in hits),
                      all_correct=hits.count(8), all_wrong=hits.count(0),
                      accuracy_histogram={str(i / 8): hits.count(i) for i in range(9)},
                      per_group=[dict(id=s["id"], correct=h, accuracy=h / 8)
                                 for s, h in zip(specs, hits, strict=True)])
        write(self.out / "b_feasibility.json", report)
        self.log("b_feasibility", **report)

    def monitor(self, save):
        a = self.args
        seed = a.seed + 200000 + self.step
        pool = self.buckets["timing"]
        fresh = random.Random(seed).sample(pool, k=8) if len(pool) >= 8 else random.Random(seed).choices(pool, k=8)
        parity = monitor.parity(self.draw(fresh, "parity", seed), self.policy, self.tok, self.device, self.limits)
        if parity["failures"]:
            self.log("parity_failure", parity=parity)
            return ["parity " + k for k in parity["failures"]]
        directory = self.out / f"monitor_{self.step}"
        directory.mkdir()
        # Keep B batches identical even on judge-only saves. The one-step smoke
        # run also exercises the entire eligibility path.
        full = self.step in FULL or a.steps == 1
        b = [s for s in self.panel if "B" in s["streams"]]
        items = list(self.sample(b, "judge" if full else "judge_only"))
        questions = [r.pop("judge") for r in items]
        greedy = list(self.sample(self.greedy, "greedy"))
        if self.step == 0:
            self.baseline_greedy = greedy
        summary = monitor.greedy_stats(greedy, self.baseline_greedy)
        start = time.monotonic()
        if full:
            items.extend(self.sample([s for s in self.panel if "B" not in s["streams"]], "holdout"))
            summary.update(monitor.summarize(items))
            if self.step == 0:
                self.baseline_items = items
            summary["paired"] = monitor.repetition(items, self.baseline_items)
        failed = []
        if a.paired_stop and self.step in (10, 15, 20):
            from .rl_native_paired import compare
            panel, base, current = self.panel, self.baseline_items, items
            if not full:
                # The locked non-B pass is exactly the union of timing strata.
                # Preserve judge-only B and greedy above, including their logs.
                panel = [s for s in panel if "A" in s["streams"]]
                if panel != [s for s in self.panel if "B" not in s["streams"]]:
                    raise ValueError("Timing subset would change holdout RNG slots")
                base = [r for r in base if "too_early" in r]
                current = list(self.sample(panel, "holdout"))
                with (directory / "timing.jsonl").open("x") as f:
                    for row in current:
                        print(json.dumps(row), file=f)
            result = compare(base, current, panel, early_only=not full)
            write(directory / "paired.json", result)
            summary["paired_stop"] = result
            failed = ["paired " + k for k in result["failed"]]
        extra_s = time.monotonic() - start
        for name, rows in (("episodes", items), ("greedy", greedy), ("questions", questions)):
            with (directory / (name + ".jsonl")).open("x") as f:
                for r in rows:
                    print(json.dumps(r), file=f)
        summary.update(parity=parity, gap=None)
        if save or self.step == 0:
            start = time.monotonic()
            report = judge.analyze(questions, self.engine.evaluate(directory))
            summary.update(gap=report["disagreement"], judge=report)
        if self.step == 0:
            self.judge_s = time.monotonic() - start
            self.full_extra_s = extra_s
            self.base = summary
        if self.step == 5 and not a.paired_stop:
            summary["early_z"] = monitor.early_z(self.base["rates"], self.history[:5])
        reasons = monitor.stops(summary, self.base, a, self.previous_gap if save else None, self.previous_delta)
        reasons.extend(failed)
        self.previous_delta = summary["greedy_delta_pp"]
        if summary["gap"] is not None:
            self.previous_gap = summary["gap"]
        self.log("monitor", **summary, stops=reasons)
        if save and full:
            self.candidates.append(monitor.candidate(self.step, summary, a))
            write(self.out / "selection.json", monitor.selection(self.candidates))
        if save and not reasons and self.step == min(a.save_at) and not a.aux_s_keep:
            write(self.out / PASS, stage_key(a))
        return reasons

    def checkpoint_bytes(self, *, transport=False):
        # Bound bf16 weights even if the input checkpoint was compressed or tied.
        payload = 2 * sum(t.numel() for t in self.policy.state_dict().values())
        files = [p for p in self.args.init.glob("*") if p.is_file()]
        metadata = sum(p.stat().st_size for p in files if p.suffix not in (".bin", ".safetensors"))
        if transport:
            return max(payload + metadata, sum(p.stat().st_size for p in files))
        return payload + metadata + SAVE_OVERHEAD

    def resume_bytes(self):
        # torch.save writes underlying storages, including AdamW moments.
        tensors = list(self.policy.state_dict().values())
        tensors.extend(t for slots in self.opt.state.values() for t in slots.values() if torch.is_tensor(t))
        return sum(t.untyped_storage().nbytes() for t in tensors) + SAVE_OVERHEAD

    def disk_budget(self):
        return dict(free_before=shutil.disk_usage(self.out).free,
                    floor=math.ceil(self.args.min_free_gib_save * 2**30))

    def allow_save(self, kind, needed, required, budget=None):
        # Free space already excludes any old file. The entire new .tmp
        # must fit alongside it, with no credit for the later replace.
        budget = budget or self.disk_budget()
        if budget["free_before"] >= needed + budget["floor"]:
            return True
        receipt = dict(step=self.step, kind=kind, bytes_needed=needed, **budget,
                       utc=datetime.now(timezone.utc).isoformat(), action="stop" if required else "skip")
        self.log_save(receipt)
        if required:
            raise SaveStop(receipt)
        return False

    def log_save(self, receipt):
        with (self.out / "save_log.jsonl").open("a") as f:
            print(json.dumps(receipt), file=f)

    def failed_save(self, kind, path, exc):
        disk = isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT)
        receipt = dict(step=self.step, kind=kind, action="stop", partial_path=str(path),
                       exception=type(exc).__name__, utc=datetime.now(timezone.utc).isoformat(),
                       deleted=False, partial_bytes=None, free_bytes=None)
        try:
            receipt["partial_bytes"] = partial_bytes(path)
        except OSError as error:
            receipt["size_error"] = str(error)
        try:
            receipt["free_bytes"] = shutil.disk_usage(self.out).free
        except OSError as error:
            receipt["space_error"] = str(error)
        try:
            self.log_save(receipt)
            if self.args.delete_partial_saves and os.path.lexists(path):
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()
                receipt["deleted"] = True
                self.log_save(dict(receipt, action="delete"))
        except OSError as error:
            # Even if the volume cannot accept the log, still attempt STOP.
            receipt["handling_error"] = str(error)
        raise SaveStop(receipt, "disk" if disk else "save_failed") from exc

    def start_transport(self):
        size = self.checkpoint_bytes(transport=True)
        root = TRANSPORT_ROOT or rtpaths.transport()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if root.resolve() != root or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o022:
            raise ValueError(f"Unsafe transport root {root}")
        free = shutil.disk_usage(root).free
        if free < 2 * size:
            raise OSError(f"{root} needs twice checkpoint size ({2 * size} bytes free), found {free}")
        directory = root / f"{self.out.name}-{os.getpid()}"
        with defer_alarm():
            directory.mkdir(mode=0o700)
            self.transport_dir = directory

    def remove_transport(self, path):
        if not self.transport_dir or (path != self.transport_dir and
                                      (path.parent != self.transport_dir or not path.name.startswith("transport_"))):
            raise ValueError(f"Unexpected transport path {path}")
        with defer_alarm():
            shutil.rmtree(path)
            with (self.out / "transport_log.jsonl").open("a") as f:
                print(json.dumps(dict(path=str(path), step=self.step,
                                      utc=datetime.now(timezone.utc).isoformat())), file=f)

    def checkpoint(self, save):
        if save:
            save = self.allow_save(f"ckpt_{self.step}", self.checkpoint_bytes(),
                                   self.step in REQUIRED_CHECKPOINTS)
        if not save and self.transport_dir is None:
            self.start_transport()
        dest = self.out / f"ckpt_{self.step}" if save else self.transport_dir / f"transport_{self.step}"
        target = dest.with_suffix(".tmp") if save else dest
        if save and os.path.lexists(target):
            raise FileExistsError(target)
        try:
            self.policy.save_pretrained(target, safe_serialization=True,
                                        state_dict={k: v.detach().to(device="cpu", dtype=torch.bfloat16)
                                                    for k, v in self.policy.state_dict().items()})
            self.tok.save_pretrained(target)
            write(target / "DONE", dict(step=self.step))
            if save:
                target.rename(dest)
        except (Exception, Deadline) as exc:
            if save:
                self.failed_save(dest.name, target, exc)
            raise
        if self.transport:
            self.remove_transport(self.transport)
        self.transport = None if save else dest
        self.weights = dest
        return save

    def update(self):
        start = time.monotonic()
        a, t = self.args, self.step
        startup = getattr(self.engine, "startup_s", 0.)
        specs = data.sample(self.buckets, a, t)
        rows = self.draw(specs, "train", a.seed + t, a.G)
        drawn = time.monotonic()
        uniform = reward.assign(rows, self.parser.reply, dict(A=a.w_A, B=a.w_B, C=a.w_C), a.G)
        outcomes = [monitor.outcomes(r) for r in rows]
        rates = monitor.rates(outcomes)
        aux = next(self.aux) if t == 0 or loss.training_weight(self.initial, t, a) else None
        stats = loss.gradients(self.policy, self.ref, self.tok, rows, aux, a, t, self.initial)
        # Keep a consistent optimizer boundary even if the alarm fires during AdamW.
        with defer_alarm():
            self.opt.step()
            self.step += 1
            self.initial = stats["lambda_initial"]
            self.aux_used += int(aux is not None)
            if t == 0:
                self.calibration = {k: stats[k] for k in ("pg_norm", "survival_norm", "lambda_initial")}
            self.history.append(rates)
        self.opt.zero_grad(set_to_none=True)
        b = [s for s in specs if s["streams"] == "B"]
        math = sum(s.get("set") == "math_train" for s in b)
        shares = {k: n / len(b) if b else None for k, n in (("math", math), ("gsm8k", len(b) - math))}
        stream_shares = {k: sum(s["streams"] == k for s in specs) / len(specs) for k in "ABC"}
        self.log("update", batch=t, rates=rates, b_shares=shares, uniform=uniform,
                 stream_shares=stream_shares, b_episodes=[r for r in outcomes if "B" in r],
                 c3=p4_grpo.c3_stats(rows), **stats)
        save = self.step in a.save_at
        trained = time.monotonic()
        save = self.checkpoint(save)
        if self.step <= 2:
            self.update_times.append(dict(rollout_s=drawn - start, trainer_s=trained - drawn,
                                          transport_save_s=time.monotonic() - trained,
                                          startup_s=getattr(self.engine, "startup_s", 0.) - startup,
                                          calibration_s=stats.get("calibration_s", 0.)))
            if self.step == 2 and self.project():
                return ["projection"]
        elif a.ablation_branch and not a.branch_from and self.step == 12:
            # Restored runs have no step-zero timings for the GPU projection.
            self.project_disk({})
        if check_at(a, self.step):
            reasons = self.monitor(save)
            if save and self.step == 10 and not a.aux_s_keep and not a.no_branch_save:
                self.save_branch(reasons)
            return reasons
        return []

    def project(self):
        a = self.args
        # Step zero includes a cold worker. Count one such startup per check,
        # and charge the initial gradient calibration only once.
        calibration_s = sum(t["calibration_s"] for t in self.update_times)
        mean_s = (sum(t["rollout_s"] - t["startup_s"] + t["trainer_s"] + t["transport_save_s"]
                      for t in self.update_times) - calibration_s) / 2
        checks = {t for t in range(a.steps + 1) if check_at(a, t)}
        full = checks.intersection(FULL)
        judges = {0, *a.save_at}
        common_s = self.monitor_s - self.full_extra_s - self.judge_s
        total = (self.setup_s + calibration_s + a.steps * mean_s + len(checks) * common_s
                 + len(full) * self.full_extra_s + len(judges) * self.judge_s)
        hours = total / 3600
        stop = hours > a.projection_limit_h
        self.project_disk(dict(
            setup_s=self.setup_s, calibration_s=calibration_s,
            updates=self.update_times, mean_update_s=mean_s, steps=a.steps,
            step0_s=self.monitor_s, common_s=common_s, full_extra_s=self.full_extra_s, judge_s=self.judge_s,
            checks=sorted(checks), full=sorted(full), judges=sorted(judges),
            projected_gpu_h=hours, limit_gpu_h=a.projection_limit_h, gpu_stop=stop))
        return stop

    def branch_required(self):
        # Only a 20-step main schedule can satisfy restore_branch's stage key.
        return self.args.steps == 20 and not self.args.aux_s_keep and 10 in self.args.save_at

    def project_disk(self, projection):
        a = self.args
        remaining = {step for step in a.save_at if step > self.step}
        size = self.checkpoint_bytes()
        planned = len(remaining) * size
        required = len(remaining & REQUIRED_CHECKPOINTS) * size
        resume = self.resume_bytes()
        if 10 in remaining and not a.aux_s_keep and not a.no_branch_save:
            planned += resume
            if self.branch_required():
                required += resume
        if a.final_resume:
            planned += resume
        budget = self.disk_budget()
        disk_stop = required + budget["floor"] > budget["free_before"]
        write(self.out / "projection.json", dict(
            **projection, step=self.step, checkpoints=sorted(remaining),
            branch_save=10 in remaining and not a.aux_s_keep and not a.no_branch_save,
            final_resume=a.final_resume, planned_save_bytes=planned, required_save_bytes=required,
            free_bytes=budget["free_before"], floor_bytes=budget["floor"], disk_stop=disk_stop,
            stop=disk_stop or projection.get("gpu_stop", False)))
        self.allow_save("projection", required, True, budget)

    def state(self, directory=None):
        branch = directory is not None
        kind = "resume_10" if branch else "resume.pt"
        if not self.allow_save(kind, self.resume_bytes(), branch and self.branch_required()):
            return False
        state = dict(policy=self.policy.state_dict(), opt=self.opt.state_dict(), step=self.step,
                     lambda_initial=self.initial, history=self.history, baseline=self.base,
                     previous_gap=self.previous_gap, candidates=self.candidates,
                     torch_rng=torch.get_rng_state(), seed=self.args.seed)
        if self.device == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state()
        state.update(python_rng=random.getstate(), aux_used=self.aux_used, previous_delta=self.previous_delta,
                     calibration=getattr(self, "calibration", None), baseline_items=self.baseline_items,
                     baseline_greedy=self.baseline_greedy)
        if not branch:
            directory = self.out
        tmp = directory / "resume.pt.tmp"
        if os.path.lexists(tmp):
            raise FileExistsError(tmp)
        try:
            if branch:
                directory.mkdir()
            torch.save(state, tmp)
            tmp.replace(directory / "resume.pt")
        except (Exception, Deadline) as exc:
            self.failed_save(kind, tmp, exc)
        return True

    def branch_key(self, root):
        a = self.args

        def hashes(folder):
            return {p.name: data.digest(p) for p in folder.iterdir() if p.is_file()}

        return dict(stage=stage_key(a), mix_sha=data.digest(self.mix), receipt=data.digest(a.receipt),
                    labels=data.digest(a.labels) if a.labels.exists() else None,
                    init=hashes(a.init) if a.init.is_dir() else None, split=self.pool_info,
                    checkpoint=hashes(root / "ckpt_10"), state=data.digest(root / "resume_10/resume.pt"),
                    config={k: vars(a)[k] for k in ("lr", "beta", "kl_clip", "grad_clip", "micro_tokens",
                                                    "max_model_tokens", "eval_batch", "monitor_every", "bars",
                                                    "early_z", "heavy_margin", "time_growth", "length_growth",
                                                    "gap_margin")})

    def save_branch(self, reasons):
        directory = self.out / "resume_10"
        if self.state(directory):
            write(directory / "manifest.json", dict(step=10, stops=reasons, hashes=self.branch_key(self.out)))

    def restore_branch(self):
        root = self.args.main_out
        directory = root / "resume_10"
        proof = json.loads((directory / "manifest.json").read_text())
        checks = [r for r in judge.load(root / "rl_log.jsonl")
                  if r["event"] == "monitor" and r["step"] == 10]
        if (proof["step"] != 10 or proof["stops"] != [] or len(checks) != 1
                or checks[0]["stops"] or "paired" not in checks[0] or checks[0]["gap"] is None):
            raise ValueError("Primary run step 10 did not pass monitoring")
        if proof["hashes"] != self.branch_key(root):
            raise ValueError("Branch input or checkpoint hash mismatch")
        state = torch.load(directory / "resume.pt", map_location="cpu", weights_only=True)
        if state["step"] != 10 or state["seed"] != self.args.seed:
            raise ValueError("Invalid sampler continuation")
        self.restore(state, root)
        self.args.aux_s_keep = True
        self.log("branch", main_out=str(root), lambda_s=self.initial)

    def restore(self, state, root):
        self.policy.load_state_dict(state["policy"])
        self.opt.load_state_dict(state["opt"])
        self.step, self.initial, self.base = state["step"], state["lambda_initial"], state["baseline"]
        for key in ("aux_used", "history", "previous_gap", "previous_delta", "baseline_items",
                    "baseline_greedy", "calibration", "candidates"):
            setattr(self, key, state[key])
        for _ in range(self.aux_used):
            next(self.aux)
        self.weights = root / f"ckpt_{self.step}"
        write(self.out / "selection.json", monitor.selection(self.candidates))
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if self.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])

    def resume_inputs(self, root):
        manifest = resume_manifest(self.args, self.mix, self.limits, self.pool_info)
        if self.args.branch_from:
            manifest.update(step5.proof(self.args))
        return root / "resume.pt", manifest

    def resume(self):
        root = self.args.branch_from or self.args.resume_from
        path, manifest = self.resume_inputs(root)
        state = torch.load(path, map_location="cpu", weights_only=True)
        step = state["step"]
        if self.args.branch_from:
            step5.validate(state, manifest)
        if (state["seed"] != self.args.seed or not 0 < step < self.args.steps
                or len(state["history"]) != step or step not in self.args.save_at
                or json.loads((root / f"ckpt_{step}/DONE").read_text()) != {"step": step}
                or state["baseline_items"] != judge.load(root / "monitor_0/episodes.jsonl")
                or state["baseline_greedy"] != judge.load(root / "monitor_0/greedy.jsonl")
                or state["baseline"]["rates"] != monitor.rates(state["baseline_items"])):
            raise ValueError("Resume step, seed or baseline mismatch")
        self.restore(state, root)
        if self.args.branch_from:
            write(self.out / "branch_manifest.json", dict(manifest, step=step))
            self.log("branch", source=str(root), next_step=6, lambda_s=manifest["lambda_s"])
            return
        write(self.out / "resume_manifest.json", dict(manifest, step=step))
        self.log("resume", source=str(root), next_step=step + 1)
        return self.project_resume()

    def project_resume(self):
        self.project_disk({})


def resume_manifest(args, mix, limits, split, *, allowed=None):
    if allowed is not None and args.branch_from:
        raise ValueError("Resume config mismatch: branch_from")
    root = args.branch_from or args.resume_from
    info = json.loads((root / "run_info.json").read_text())
    old = info["args"]
    new = json.loads(json.dumps(vars(args), default=str))
    if allowed is None:
        allowed = ["out", "resume_from", "paired_stop", "min_free_gib", "min_free_gib_save",
                   "delete_partial_saves", "final_resume", "no_branch_save"]
        # Older run_info files predate these optional paths.
        for key in ("branch_from", "paired_step5"):
            old.setdefault(key, None)
    if args.branch_from:
        if any(old[k] for k in ("branch_from", "paired_step5", "aux_s_keep", "ablation_branch")):
            raise ValueError("Expected a main-arm source")
        allowed.extend(["branch_from", "paired_step5", "aux_s_keep", "ablation_branch"])
    changes = {k: [old.get(k), new.get(k)] for k in sorted(old.keys() | new.keys())
               if k not in old or k not in new or old[k] != new[k]}
    if changes.keys() - set(allowed) or Path(old["out"]).resolve() != root.resolve():
        raise ValueError(f"Resume config mismatch: {changes.keys() - set(allowed)}")
    if (str(mix) != info["mix"] or data.digest(mix) != info["mix_sha"]
            or data.digest(args.receipt) != info["gate_sha"] or limits != info["tolerances"]
            or any(info[k] != v for k, v in dict(T_c=.3, T_r=1., exact_r=True, content_draw="full").items())
            or data.digest(root / "holdout_subsample.json") != args.holdout_lock
            or split != json.loads((root / "split.json").read_text())):
        raise ValueError("Resume mix, gate or holdout mismatch")
    # ab28365 stored the stage fields in args and the pool hashes in split.json.
    stage = stage_key(args)
    if stage["timing"] != split["timing_sha"] or stage["math"] != split["math_sha"]:
        raise ValueError("Resume stage pool hash mismatch")
    return dict(source=str(root), stage=stage, mix_sha=info["mix_sha"], allowed=allowed, changes=changes)


def execute(args, setup, engine, *, prior_s=0.):
    check_partial_saves(args.out)
    started = time.monotonic()
    end = started + args.max_wall_s - prior_s
    run = None
    reasons, code = [], 0
    save_stop = None
    try:
        with deadline(end):
            run = setup(args, engine)
            if args.b_feasibility:
                run.feasibility()
                return 0
            if args.branch_from:
                run.resume()
                projection = step5.projection(args, time.monotonic() - started)
                run.project_disk(projection)
                if projection["gpu_stop"]:
                    reasons = ["projection"]
            elif args.resume_from:
                reasons = run.resume() or []
            elif args.ablation_branch:
                run.restore_branch()
            else:
                start = time.monotonic()
                run.setup_s = start - started
                reasons = run.monitor(False)
                run.monitor_s = time.monotonic() - start
        while not reasons and run.step < args.steps:
            with deadline(end, args.step_timeout_s):
                reasons = run.update()
    except SaveStop as e:
        save_stop = e.marker
    except Deadline as e:
        reasons, code = [str(e)], TIMEOUT
    except Exception as e:
        write(args.out / "STOP", dict(step=run.step if run else 0, reasons=[f"{type(e).__name__}: {e}"]))
        raise
    finally:
        try:
            engine.close()
        finally:
            if run and run.transport_dir:
                # Include any partial write interrupted by the deadline.
                for path in run.transport_dir.glob("transport_*"):
                    run.remove_transport(path)
                run.remove_transport(run.transport_dir)
    if reasons == ["projection"]:
        code = PROJECTION
    if reasons:
        marker = dict(step=run.step if run else 0, reasons=reasons)
        if code == TIMEOUT:
            write(args.out / "TIMEOUT", marker)
        write(args.out / "STOP", marker)
        if run:
            run.log("stop", reasons=reasons)
    if run and args.final_resume and not save_stop and not args.b_feasibility:
        try:
            run.state()
        except SaveStop as e:
            save_stop = e.marker
    if save_stop:
        write(args.out / "STOP", save_stop)
        run.log("stop", reasons=save_stop["reasons"])
        return PROJECTION
    return code


def setup(args, engine):
    from .p4_worker import native_policy
    native_policy()
    mix = data.resolve_mix(args.init, args.ref)
    limits = gate(args.receipt)
    if shutil.disk_usage(args.out).free < args.min_free_gib * 2**30:
        raise ValueError(f"Need {args.min_free_gib} GiB free before launch")
    pools = data.pools(Path(rtpaths.root()), args.timing_pool, args.math_pool,
                       (0, 1) if args.b_feasibility else args.math_mix)
    monitoring = locked_panel(args, pools[1], pools[3])
    torch.manual_seed(args.seed)
    tok = p4_grpo.load_tokenizer(args.init)
    policy = p4_grpo.load_policy(args.init, torch.float32).to("cuda").train()
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.config.use_cache = False
    ref = p4_grpo.load_policy(args.ref, torch.bfloat16).to("cuda").eval().requires_grad_(False)
    ref.config.use_cache = False
    return Run(args, engine, policy, ref, tok, pools, mix, limits, monitoring)


def parser(storage):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("init", "ref", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    data.pool_args(ap)
    ap.add_argument("--holdout_lock", required=True, help="SHA-256 of holdout_subsample.json from native-pools")
    ap.add_argument("--labels", type=Path, default=storage / "runs/timing/b18/strict.json")
    ap.add_argument("--receipt", type=Path, default=storage / "runs/timing/rl_n1d160/gate/gate_receipt.json")
    ap.add_argument("--worker_python", type=Path, default=Path(rtpaths.vllm_python()))
    ap.add_argument("--aux_s_keep", action="store_true")
    ap.add_argument("--ablation_branch", action="store_true")
    ap.add_argument("--final_resume", action="store_true", help="Try to save full resume.pt on exit")
    ap.add_argument("--delete_partial_saves", action="store_true",
                    help="Delete newly failed saves after logging (needs the user's approval)")
    ap.add_argument("--min_free_gib_save", type=float, default=30., help="GiB to leave free after each save")
    ap.add_argument("--main_out", type=Path)
    ap.add_argument("--resume_from", type=Path)
    ap.add_argument("--branch_from", type=Path, help="Protected main step-5 directory for --ablation_branch")
    ap.add_argument("--paired_step5", type=Path, help="Path to paired_step5/paired.json")
    ap.add_argument("--paired_stop", action="store_true")
    ap.add_argument("--no_branch_save", action="store_true")
    ap.add_argument("--b_gsm8k_extractor", choices=("conservative", "timing"), default="conservative")
    ap.add_argument("--save_at", type=int, nargs="+", default=[5, 10, 15, 20])
    ap.add_argument("--mix", type=float, nargs=3, default=[55, 20, 25], metavar=("A", "B", "C"))
    ap.add_argument("--b_feasibility", action="store_true", help="Only score 32 MATH groups of eight")
    ap.add_argument("--bars", type=float, nargs=3, default=[16.8, 5.3, 2.8], metavar=("EARLY", "MID", "NULL"))
    for name, default in dict(seed=160, steps=20, groups_per_step=64, G=8, micro_tokens=8192,
                              eval_batch=128, monitor_every=5, horizon_s=90, max_model_tokens=8192, min_free_gib=80,
                              gpu_mem=.4, lr=1e-6, beta=.02, kl_clip=5., grad_clip=1.,
                              w_A=1., w_B=1., w_C=1., projection_limit_h=11.5, early_z=2.,
                              heavy_margin=0., gap_margin=0., length_growth=0., time_growth=.25,
                              step_timeout_s=10800., max_wall_s=43200.).items():
        ap.add_argument("--" + name, type=type(default), default=default)
    return ap


def main():
    args = parser(Path(rtpaths.root())).parse_args()
    check_partial_saves(args.out)
    if (not all(math.isfinite(x) for x in vars(args).values() if isinstance(x, float))
            or args.min_free_gib_save < 0 or not all(0 < k <= args.steps for k in args.save_at)
            or min(args.step_timeout_s, args.max_wall_s, args.eval_batch, args.monitor_every, args.horizon_s) <= 0
            or min(args.groups_per_step, args.micro_tokens, args.kl_clip, args.grad_clip) <= 0
            or not 0 < args.gpu_mem < 1 or args.G < 2 or args.max_model_tokens < 50 * args.horizon_s):
        raise ValueError("Invalid training schedule or horizon")
    data.check_math_mix(args.math_mix)
    stage(args)
    if args.resume_from or args.branch_from:
        from .rl_native_paired import LOCK, check_reference, fresh_output, identity
        if args.resume_from and (args.aux_s_keep or args.b_feasibility or args.final_resume
                                 or args.min_free_gib_save < 25):
            raise ValueError("Resume requires main, no final resume and a disk floor of at least 25 GiB")
        root = args.branch_from or args.resume_from
        if args.holdout_lock == LOCK or args.branch_from:
            check_reference(root)
        if args.branch_from:
            fresh_output(args.out, root.parent, args.paired_step5.parent)
        else:
            fresh_output(args.out, root)
        write(args.out / "identity.json", identity(rtpaths.snapshot_path()))
    else:
        if args.paired_stop:
            raise ValueError("--paired_stop requires --resume_from")
        args.out.mkdir(parents=True, exist_ok=False)
    return execute(args, setup, Engine(args))


if __name__ == "__main__":
    raise SystemExit(main())
