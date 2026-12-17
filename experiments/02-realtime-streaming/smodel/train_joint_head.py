"""Full-parameter joint training and gradient-matched lambda calibration."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter
import copy
from dataclasses import asdict, dataclass
import errno
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
from statistics import median
from tempfile import TemporaryDirectory
import time

import torch
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from analysis.exp02 import decision_head as h0, decision_head_h1b as capped
from rtstream.decision_head_h1 import hidden_head_logits, load_head
from smodel import joint_head_ce, joint_head_data as data
from smodel.model import hidden_states, load_single_model, token_loss_from_hidden
from smodel.train import bt_parameter_groups

TAPS = {"A": "last", "B": "L21"}
BODY_LR = 1e-5
WEIGHT_DECAY = 1e-4
CLIP = .5
GUARD_INTERVAL = 50
NATIVE_GUARD_INTERVAL = 10
CE_LIMIT = .03
# Row order from the original B35 loader at f7a9374, checked against A's step 1–50 token counts and mix.
B35_FIRST_50_BATCH_SHA256 = "02d8ebaa51f5a0eaad0e6fd6562eeb96fb44d259c1f4045f1a81d402d036dc93"


def run_arm(name):
    """Resolve the base arm of an untagged or tagged run directory name."""
    if not re.fullmatch(r"[AB](?:_[A-Za-z0-9][A-Za-z0-9_-]*)?", name):
        raise ValueError(f"Expected A, B, or a tagged arm directory name, got {name!r}")
    return name[0]


def training_paths(root, arm, tag):
    name = f"{arm}_{tag}" if tag is not None else arm
    run_arm(name)
    return root / name, root / arm / "calib.json"


def batch_order_digest(batches, accumulation, steps=50):
    blocks = h0.chunks(islice(batches, steps * accumulation), accumulation)
    ids = [[[row["id"] for row in micro_batch] for micro_batch in block] for block in blocks]
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def verify_b35_batch_order(batches):
    digest = batch_order_digest(batches, accumulation=8)
    if digest != B35_FIRST_50_BATCH_SHA256:
        raise ValueError(f"First 50 optimizer steps differ from B35's row order: {digest}")
    return digest


def validate_lambda_override(override, tag):
    if override is not None and (not math.isfinite(override) or override < 0 or (override == 0 and tag is None)):
        raise ValueError("--lambda-value must be finite and nonnegative, and zero requires --tag")


def calibrated_lambda(path, metadata, override, tag, *, legacy_defaults=None):
    saved = h0.read_json(path)
    coefficient = saved["lambda"]
    identity = {**(legacy_defaults or {}), **saved}
    if any(identity.get(k) != v for k, v in metadata.items()) or not math.isfinite(coefficient) or coefficient <= 0:
        raise ValueError("Calibration identity or lambda differs from this training run")
    validate_lambda_override(override, tag)
    return coefficient if override is None else override


class CappedBodyGradients:
    """Accumulate the weighted S body gradient in one extra buffer per parameter."""

    def __init__(self, body):
        self.body = tuple(body)
        self.s_gradients = [None] * len(self.body)

    def backward(self, ce, weighted_s):
        if ce.requires_grad:
            ce.backward(retain_graph=weighted_s is not None)
        if weighted_s is None:
            return
        # Swapping references keeps both accumulations at parameter precision without copying a full gradient.
        ce_gradients = [p.grad for p in self.body]
        for param, grad in zip(self.body, self.s_gradients, strict=True):
            param.grad = grad
        try:
            weighted_s.backward()
        finally:
            self.s_gradients = [p.grad for p in self.body]
            for param, grad in zip(self.body, ce_gradients, strict=True):
                param.grad = grad

    @torch.no_grad()
    def merge(self, s_cap_ratio=1.):
        ce_norm = torch.nn.utils.get_total_norm(
            [p.grad for p in self.body if p.grad is not None], error_if_nonfinite=True).item()
        s_norm = torch.nn.utils.get_total_norm(
            [g for g in self.s_gradients if g is not None], error_if_nonfinite=True).item()
        scale = min(1., s_cap_ratio * ce_norm / s_norm) if s_norm else 1.
        for param, grad in zip(self.body, self.s_gradients, strict=True):
            if grad is None:
                continue
            if param.grad is None:
                param.grad = grad.mul_(scale)
            else:
                param.grad.add_(grad, alpha=scale)
        self.s_gradients.clear()
        return dict(body_ce_grad_norm=ce_norm, body_lambda_s_grad_norm=s_norm, grad_cap_scale=scale)


def decoder_states(model, batch, tap):
    """Return the final norm and the one-based block output used by B34e."""
    if tap == "last":
        hidden = hidden_states(model, batch, ms=False)
        return hidden, hidden
    if tap != "L21":
        raise ValueError(f"Unknown joint head tap {tap!r}")
    tapped = None

    def capture(module, inputs, output):
        nonlocal tapped
        tapped = output[0] if isinstance(output, tuple) else output

    handle = model.model.layers[20].register_forward_hook(capture)
    try:
        final = hidden_states(model, batch, ms=False)
    finally:
        handle.remove()
    if tapped is None:
        raise RuntimeError("Qwen3 did not run block 21")
    return final, tapped


def losses(model, head, batch, device, tap, *, ce=True, survival=True):
    tokens = {name: value.to(device) for name, value in batch.tokens.items()}
    active_s = survival and batch.survival is not None
    final, tapped = decoder_states(model, tokens, tap if active_s else "last")
    zero = final.new_zeros((), dtype=torch.float32)
    ce_loss, info = token_loss_from_hidden(model, final, tokens) if ce else (zero, {})
    if not active_s:
        return ce_loss, zero, info.get("n_tok", 0)
    pack = batch.survival
    selected = tapped[batch.row_index.to(device), batch.token_index.to(device)]
    with torch.autocast(device.type, enabled=False):
        if head is None:
            from smodel.joint_head_native import native_logits

            z = native_logits(model.lm_head, selected)
        else:
            z = hidden_head_logits(head, selected)
        overdue = tuple(t.to(device) for t in pack.overdue) if pack.overdue is not None else None
        values = capped.normalized_loss(z, pack.survival.to(device), pack.survival_episode.to(device),
                                        pack.windows.to(device), pack.window_episode.to(device),
                                        pack.factors.to(device), episode_norm="none", overdue=overdue)
    return ce_loss, values.mean(), info.get("n_tok", 0)


def forward_losses(model, head, batch, device, tap, **options):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return losses(model, head, batch, device, tap, **options)


def calibration_result(ce_records, s_records):
    """Match the median paired ratio and report the mean component losses."""
    ratios = []
    for ce, s in zip(ce_records, s_records, strict=True):
        if not (math.isfinite(ce["grad_norm"]) and math.isfinite(s["grad_norm"])
                and ce["grad_norm"] > 0 and s["grad_norm"] > 0):
            raise ValueError("Calibration requires positive, finite body gradient norms")
        ratios.append(ce["grad_norm"] / s["grad_norm"])
    coefficient = median(ratios)
    mean_ce = sum(r["loss"] for r in ce_records) / len(ratios)
    mean_s = sum(r["loss"] for r in s_records) / len(ratios)
    if not (math.isfinite(coefficient) and math.isfinite(mean_ce) and mean_ce > 0 and math.isfinite(mean_s)):
        raise ValueError("Invalid joint-head calibration losses")
    return {"lambda": coefficient, "ce": mean_ce, "s": mean_s, "lambda_s_over_ce": coefficient * mean_s / mean_ce,
            "ce_batches": ce_records, "s_batches": s_records}


def calibrate(model, head, batches, pad, device, tap):
    records = [], []
    start = time.monotonic()
    for pair_index, examples in enumerate(batches, 1):
        # Match the training mixture and isolate each objective on the same tokens.
        batch = data.collate(examples, pad)
        for index, ce_only in enumerate((True, False)):
            model.zero_grad(set_to_none=True)
            if head is not None:
                head.zero_grad(set_to_none=True)
            pair = forward_losses(model, head, batch, device, tap, ce=ce_only, survival=not ce_only)
            value = pair[0 if ce_only else 1]
            value.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            norm = torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True)
            records[index].append(dict(loss=value.item(), grad_norm=norm.item()))
        if pair_index == 2:
            print(dict(calibration_pairs=pair_index, wall=time.monotonic() - start), flush=True)
    model.zero_grad(set_to_none=True)
    if head is not None:
        head.zero_grad(set_to_none=True)
    return calibration_result(*records)


def save_head(path, head, tap, **metadata):
    width = head[0].in_features
    saved = dict(metadata, arm="hidden", inputs=width, tap=tap,
                 state_dict={k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in head.state_dict().items()})
    if head.feature_mean is not None:
        saved["normalization"] = dict(mean=head.feature_mean.detach().cpu(), scale=head.feature_scale.detach().cpu())
    tmp = path.with_suffix(".pt.tmp")
    torch.save(saved, tmp)
    tmp.replace(path)


def save_hf(staging, model, tokenizer):
    model.config.use_cache = True
    model.to(device="cpu", dtype=torch.bfloat16)
    model.tie_weights()
    model.save_pretrained(staging, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(staging)


def save_final(out, model, tokenizer, head, tap, details, *, partial=False, name="final"):
    final = out / name
    staging = out / f"{name}.tmp"
    save_hf(staging, model, tokenizer)
    staging.rename(final)
    if head is not None:
        save_head(out / "head.pt", head, tap, steps=details["step"])
    marker = "STOPPED_CE.json" if details["stopped"] else "DONE_PARTIAL.json" if partial else "DONE"
    if marker == "DONE" or name != "final":
        h0.save_json(final / marker, details)
    h0.save_json(out / marker, details)


@torch.no_grad()
def save_intermediate(out, model, tokenizer, head, tap, device, metrics, coefficient, info):
    import numpy as np
    from safetensors import SafetensorError

    from analysis.exp02 import decision_head_layer_extract as lx

    step = metrics["step"]
    dest = out / f"ckpt_step{step}"
    minimum = int(os.environ.get("SAVE_AT_STEP_MIN_GIB", 30))

    def skip():
        receipt = dict(step=step, free_bytes=shutil.disk_usage(out).free, min_gib=minimum)
        try:
            h0.save_json(dest.with_suffix(".SKIPPED.json"), receipt)
        except OSError as error:
            if error.errno not in (errno.ENOSPC, errno.EDQUOT):
                raise
            print(f"Insufficient space for skip receipt: {receipt}", flush=True)
        return False

    try:
        lx.disk_guard(out, min_gib=minimum)
    except RuntimeError:
        return skip()

    # A bf16 round trip would lose optimizer precision. Copy each unique parameter
    # directly to the host, preserving ties and isolating HF's config mutations.
    devices = [device] if device.type == "cuda" else []
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices), TemporaryDirectory(dir=out) as tmp:
            staging = Path(tmp) / dest.name
            params = {id(p): torch.nn.Parameter(p.to("cpu", torch.bfloat16, copy=True), requires_grad=False)
                      for p in model.parameters()}
            save_hf(staging, copy.deepcopy(model, memo=params), tokenizer)
            if head is not None:
                save_head(staging / "head.pt", head, tap, steps=step)
            receipt = dict(step=step, ce=metrics["ce"], s=metrics["s"], lambda_value=coefficient,
                           model_sha256=h0.sha256(staging / "model.safetensors"),
                           data_sha256=info.get("data_sha256"), positions_sha256=info["positions_sha256"],
                           git_commit=info["git_commit"])
            h0.save_json(staging / "DONE", receipt)
            staging.rename(dest)
    except (OSError, SafetensorError, RuntimeError) as error:
        # A concurrent writer can fill the disk after the guard. Safetensors
        # and torch.save can wrap the underlying OS error.
        if (getattr(error, "errno", None) not in (errno.ENOSPC, errno.EDQUOT)
                and "No space left on device" not in str(error) and "Disk quota exceeded" not in str(error)):
            raise
        return skip()
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return True


def ce_guard(baseline, measured):
    if not math.isfinite(baseline) or baseline <= 0:
        raise ValueError("Invalid BT baseline CE")
    return not math.isfinite(measured) or measured > baseline * (1 + CE_LIMIT)


def read_guard_reference(path):
    reference = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if "heldout_ce" not in row:
                continue
            step, value = row["step"], row["heldout_ce"]
            if step in reference:
                raise ValueError(f"Duplicate held-out CE for step {step} in {path}")
            reference[step] = value
    return reference


def guard_reference_ce(reference, step, *, interpolate=False):
    if interpolate and step not in reference:
        left = max((k for k in reference if k < step), default=None)
        right = min((k for k in reference if k > step), default=None)
        if left is not None and right is not None:
            low, high = guard_reference_ce(reference, left), guard_reference_ce(reference, right)
            return low + (high - low) * ((step - left) / (right - left))
    if step not in reference:
        raise ValueError(f"Guard reference is missing heldout_ce at step {step}")
    value = reference[step]
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid guard reference heldout_ce at step {step}")
    return value


def content_reference_ce(baseline, reference, step):
    """Rebase the total-CE trajectory onto step-zero CE over classes b and c."""
    relative = guard_reference_ce(reference, step, interpolate=True) / guard_reference_ce(reference, 0)
    return baseline * relative


def check_step0(out, measured, reference, tolerance):
    """B3 progress mode: the absolute reference only applies if our step-0 CE is the reference's step-0 CE."""
    if not (math.isfinite(reference) and reference > 0 and tolerance is not None and tolerance >= 0):
        raise ValueError("Invalid step-0 reference or tolerance")
    difference = abs(measured - reference) / reference
    result = dict(heldout_ce=measured, reference_ce=reference, relative_difference=difference,
                  tolerance=tolerance, passed=difference <= tolerance)
    info_path = out / "run_info.json"
    info = h0.read_json(info_path) if info_path.exists() else {}
    info["step0_check"] = result
    h0.save_json(info_path, info)
    if not result["passed"]:
        raise RuntimeError(f"Step-0 held-out CE {measured:.6f} differs from the guard reference's step-0 CE "
                           f"{reference:.6f} by {difference:.2e} (relative; limit {tolerance:g}). Stopped before "
                           f"step 1; both values are in {info_path} (step0_check)")
    return result


def validate_run_limits(guard_interval, ce_log_interval, max_steps):
    if guard_interval < 1 or ce_log_interval < 0 or (ce_log_interval and guard_interval % ce_log_interval):
        raise ValueError("--guard-interval must be positive and --ce-log-interval must be zero or divide it")
    if max_steps is not None and max_steps < 1:
        raise ValueError("--max-steps must be positive")


def validate_trajectory(every, native, guard_interval):
    if every is not None:
        if not native:
            raise ValueError("--trajectory-every requires --native training")
        if every <= 0 or every % guard_interval:
            raise ValueError("--trajectory-every must be a positive multiple of --guard-interval")


def validate_save_steps(requested, limit):
    if not requested:
        return
    if len(set(requested)) != len(requested) or any(type(n) is not int or n <= 0 for n in requested):
        raise ValueError("--save-at-step requires unique positive integers")
    if limit is not None and max(requested) >= limit:
        raise ValueError(f"--save-at-step must be strictly below the last step ({limit})")


@torch.no_grad()
def heldout_ce(model, head, batches, pad, device, tap):
    model.eval()
    numerator, denominator = 0., 0.
    try:
        for examples in batches:
            batch = data.collate(examples, pad, survival=False)
            ce, _, n = forward_losses(model, head, batch, device, tap, survival=False)
            weights = batch.tokens.get("token_weights")
            weight = weights[batch.tokens["labels"] != -100].sum().item() if weights is not None and n else n
            numerator += ce.item() * weight
            denominator += weight
    finally:
        model.train()
    if denominator <= 0:
        raise ValueError("CE guard sample has no teacher targets")
    return numerator / denominator


RESUME_DIR = "resume"
RESUME_MIN_GIB = 30
RESUME_CHECK_REL = 1e-3            # first guard CE after a resume vs the stopped run, within 0.1%


def resume_estimate(model):
    """Bytes of a resume state: unique parameters plus AdamW's two moments (same dtype), and a small margin."""
    return 3 * sum(p.numel() * p.element_size() for p in model.parameters()) + 2 ** 24


def save_resume(out, model, optimizer, schedule, device, *, step, capped_steps, wall):
    """Full training state at `step` (model, optimizer, scheduler, RNG, data position = step, guard bookkeeping),
    written to resume/state.pt.tmp and renamed over resume/state.pt: only the latest is kept. Skipped (recorded)
    if free disk would fall below RESUME_MIN_GIB after the write."""
    import numpy as np

    folder = out / RESUME_DIR
    folder.mkdir(exist_ok=True)
    estimate, free = resume_estimate(model), shutil.disk_usage(out).free
    entry = dict(step=step, estimate_bytes=estimate, free_bytes=free)
    # the registered saves have priority; keep room for the next bf16 HF save as well.
    reserve = RESUME_MIN_GIB * 2 ** 30 + sum(p.numel() * 2 for p in model.parameters())
    entry["reserve_bytes"] = reserve
    if free - estimate < reserve:
        entry.update(saved=False, reason=f"free disk after the write would be < {RESUME_MIN_GIB} GiB "
                                         "plus the next model save")
    else:
        start = time.monotonic()
        state = dict(step=step, capped_steps=capped_steps, wall=wall, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                     rng=dict(torch=torch.get_rng_state(), python=random.getstate(), numpy=np.random.get_state(),
                              cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else None))
        tmp = folder / "state.pt.tmp"
        try:
            torch.save(state, tmp)
            os.replace(tmp, folder / "state.pt")
            entry.update(saved=True, bytes=(folder / "state.pt").stat().st_size, seconds=time.monotonic() - start)
        except (OSError, RuntimeError) as error:
            if (getattr(error, "errno", None) not in (errno.ENOSPC, errno.EDQUOT)
                    and "No space left on device" not in str(error) and "Disk quota exceeded" not in str(error)):
                raise
            entry.update(saved=False, reason=f"disk full during the write: {error}")
    with (folder / "log.jsonl").open("a") as stream:
        print(json.dumps(entry), file=stream, flush=True)
    print(f"resume state: {entry}", flush=True)
    return entry


def load_resume(out, model, optimizer, schedule, device):
    import numpy as np

    state = torch.load(out / RESUME_DIR / "state.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    rng = state["rng"]
    torch.set_rng_state(rng["torch"].cpu())
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    if device.type == "cuda" and rng["cuda"] is not None:
        torch.cuda.set_rng_state_all([t.cpu() for t in rng["cuda"]])
    return state["step"], state["capped_steps"], state["wall"]


def truncate_log(path, step):
    """Drop log lines past the resume step (written after the state, before the stop). Returns the kept rows."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    kept = [r for r in rows if r["step"] <= step]
    if [r["step"] for r in kept] != list(range(step + 1)):
        raise ValueError(f"{path}: steps 0..{step} are not all logged once; cannot resume")
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in kept))
    tmp.replace(path)
    return kept, [r for r in rows if r["step"] > step]


def train_epoch(model, head, tokenizer, batches, guard, out, device, tap, coefficient, *,
                micro_batch=8, global_batch=64, decision_head_lr=1e-4, guard_interval=GUARD_INTERVAL,
                ce_log_interval=0, max_steps=None, no_save=False, guard_reference=None, grad_cap=False,
                s_cap_ratio=1., content_markers=None, trajectory_every=None, save_at_step=None, native=None,
                kl_reference=None, reference_ce=None, ce_stop=True, stop_dir=None, required_saves=False,
                baseline_reference=None, baseline_rel_tol=None, control_save=False, resume_every=None,
                resume=False):
    """reference_ce: callable step -> guard CE (B3 progress mode). ce_stop=False logs guard_exceeded but never
    stops (B3's lambda-zero control). control_save (with no_save): the control keeps its no-save identity (no mid
    save, DONE_PARTIAL.json) but writes its last weights to final/ (marker final/DONE_PARTIAL.json). stop_dir: on a CE stop, save the model there (e.g. stopped_at_{step})
    instead of final/. required_saves: a save_at_step checkpoint that cannot be written stops the run.
    baseline_reference: the reference's step-0 CE; our step-0 CE must agree within baseline_rel_tol (relative)
    or the run stops before step 1. Both values are recorded in run_info.json as step0_check.
    resume_every: save the full training state every N steps (resume/state.pt, latest only). resume: continue
    from that state (data position, schedule, RNG and guard bookkeeping restored; the log is cut back to its step;
    the registered saves and guard are unchanged; each resume is recorded in run_info.json "resumes")."""
    validate_run_limits(guard_interval, ce_log_interval, max_steps)
    validate_trajectory(trajectory_every, head is None, guard_interval)
    pad = tokenizer.pad_token_id if tokenizer is not None else 0
    accumulation = global_batch // micro_batch
    steps = math.ceil(len(batches) / accumulation)
    limit = min(steps, max_steps) if max_steps is not None else steps
    if native == "N1d160" and (steps != 216 or max_steps != 160):
        raise ValueError("N1d160 requires 160 steps of a 216-step epoch")
    if save_at_step:
        from analysis.exp02.mix_export import code_commit
        from smodel.joint_head_native import position_digest

        validate_save_steps(save_at_step, limit)
        info_path = out / "run_info.json"
        info = h0.read_json(info_path) if info_path.exists() else {}
        if resume:
            if (info.get("save_at_step") != sorted(save_at_step) or info.get("git_commit") != code_commit()
                    or info.get("positions_sha256") != position_digest(batches)):
                raise ValueError("Resume: save steps, code commit or batch positions differ from the stopped run")
        else:
            if "positions_sha256" not in info:
                info["positions_sha256"] = position_digest(batches)
            info.update(save_at_step=sorted(save_at_step), saved_steps=[], git_commit=code_commit())
            h0.save_json(info_path, info)
    reference = read_guard_reference(guard_reference) if guard_reference is not None else None
    if content_markers is not None and reference is None:
        raise ValueError("The relative content guard requires a total CE reference")
    if reference_ce is not None and (reference is not None or content_markers is not None or trajectory_every):
        raise ValueError("A guard reference function excludes a reference log, the content guard and trajectories")
    groups = bt_parameter_groups(model, BODY_LR, BODY_LR, WEIGHT_DECAY)
    body = [p for group in groups for p in group["params"]]
    if head is not None:
        groups.append(dict(params=list(head.parameters()), lr=decision_head_lr, weight_decay=WEIGHT_DECAY,
                           name="decision_head"))
    params = [p for group in groups for p in group["params"]]
    optimizer = torch.optim.AdamW(groups, lr=BODY_LR, betas=(.9, .95), fused=device.type == "cuda")
    schedule = get_cosine_schedule_with_warmup(optimizer, math.ceil(.1 * steps), steps)
    start_step = capped_steps = 0
    wall_offset = 0.
    if resume:
        start_step, capped_steps, wall_offset = load_resume(out, model, optimizer, schedule, device)
        if not 0 < start_step < limit:
            raise ValueError(f"Resume state at step {start_step} is outside 1..{limit - 1}")
    model.train()
    if head is not None:
        head.train()
    guard = joint_head_ce.guard_batches(guard, micro_batch)

    def measure():
        if content_markers is None:
            return heldout_ce(model, head, guard, pad, device, tap), {}, None
        split = joint_head_ce.heldout_split(model, guard, pad, device, content_markers)
        content = split["nondecision"]["mean_ce"]
        decision = split["decision"]["mean_ce"]
        if content is None or decision is None:
            raise ValueError("The relative content guard needs decision and non-decision targets")
        return content, dict(heldout_content_ce=content if math.isfinite(content) else None,
                             heldout_decision_ce=decision if math.isfinite(decision) else None), split

    def snapshot(step, split):
        from rtstream.format import Ids
        from smodel.joint_head_trajectory import capture

        markers = content_markers if content_markers is not None else Ids.of(tokenizer)
        return capture(model, guard, pad, device, markers, out, step, trajectory_every, split)

    t0 = time.monotonic() - wall_offset
    log_path = out / "train_log.jsonl"
    if resume:
        if trajectory_every or content_markers is not None or kl_reference is not None:
            raise ValueError("Resume supports the B3 arm only (no trajectories, content guard or KL)")
        kept, dropped_rows = truncate_log(log_path, start_step)
        dropped = len(dropped_rows)
        stopped_guard = {r["step"]: r["heldout_ce"] for r in dropped_rows if r.get("heldout_ce") is not None}
        baseline = kept[0]["heldout_ce"]
        info_path = out / "run_info.json"
        info = h0.read_json(info_path)
        info.setdefault("resumes", []).append(dict(
            from_step=start_step, dropped_log_lines=dropped, time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            saved_steps_before=info.get("saved_steps", []), stopped_run_guard_ce=stopped_guard))
        h0.save_json(info_path, info)
        print(f"resumed at step {start_step} (dropped {dropped} later log lines)", flush=True)
    resume_check_pending = resume
    with log_path.open("a" if resume else "x", buffering=1) as log:
        def record(**values):
            print(json.dumps(values, allow_nan=False), file=log, flush=True)

        if not resume:
            baseline, split_metrics, split = measure()
            ce_guard(baseline, baseline)
            if trajectory_every:
                split_metrics.update(snapshot(0, split))
                split_metrics["guard_reference_ce"] = (baseline if content_markers is not None or reference is None
                                                       else guard_reference_ce(reference, 0))
            record(step=0, heldout_ce=baseline, **split_metrics, wall=time.monotonic() - t0)
            if baseline_reference is not None:
                check_step0(out, baseline, baseline_reference, baseline_rel_tol)
        stopped = False
        for step, block in enumerate(islice(h0.chunks(batches, accumulation), start_step, limit), start_step + 1):
            guard_step = step % guard_interval == 0
            if guard_step:
                if content_markers is not None:
                    guard_ce = content_reference_ce(baseline, reference, step)
                elif reference_ce is not None:
                    guard_ce = reference_ce(step)
                else:
                    guard_ce = baseline if reference is None else guard_reference_ce(reference, step)
            start = time.monotonic()
            sums, composition = Counter(), Counter()
            optimizer.zero_grad(set_to_none=True)
            packed = [data.collate(examples, pad) for examples in block]
            counts = [len(batch.survival.factors) if batch.survival is not None else 0 for batch in packed]
            episodes = sum(counts)
            component_grads = CappedBodyGradients(body) if grad_cap else None
            for examples, batch, count in zip(block, packed, counts, strict=True):
                ce, s, n = forward_losses(model, head, batch, device, tap)
                # BT averages the micro-batch CE means. S weights each episode equally
                # across the optimizer batch, including the last partial batch.
                ce_term = ce / len(block)
                if component_grads is not None:
                    s_term = coefficient * s * (count / max(1, episodes)) if coefficient and s.requires_grad else None
                    component_grads.backward(ce_term, s_term)
                elif coefficient == 0:
                    if ce_term.requires_grad:
                        ce_term.backward()
                else:
                    (ce_term + coefficient * s * (count / max(1, episodes))).backward()
                sums.update(ce=ce.item(), s=s.item() * count, ce_tokens=n,
                            input_tokens=batch.tokens["attention_mask"].sum().item())
                composition.update(r["kind"] for r in examples)
            cap_metrics = {}
            if component_grads is not None:
                cap_metrics = component_grads.merge(s_cap_ratio)
                capped_steps += cap_metrics["grad_cap_scale"] < 1.
                cap_metrics["fraction_steps_capped"] = capped_steps / step
            if kl_reference is not None:
                from smodel.joint_head_checkin_p2 import replay_kl

                cap_metrics.update(replay_kl(model, kl_reference, block, pad, device))
            grad_norm = torch.nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True).item()
            lr = schedule.get_last_lr()
            optimizer.step()
            schedule.step()
            wall = time.monotonic() - t0
            survival_mean = sums["s"] / max(1, episodes)
            metrics = dict(step=step, ce=sums["ce"] / len(block), s=survival_mean,
                           lambda_s=coefficient * survival_mean, grad_norm=grad_norm,
                           body_lr=lr[0], decision_head_lr=lr[-1],
                           composition=dict(rollout=composition["rollout"],
                                            teacher=composition.total() - composition["rollout"],
                                            teacher_kinds={k: n for k, n in composition.items() if k != "rollout"}),
                           ce_tokens=sums["ce_tokens"], input_tokens=sums["input_tokens"], episodes=episodes,
                           wall=wall, step_wall=time.monotonic() - start, **cap_metrics)
            if head is None:
                del metrics["decision_head_lr"]
            final_snapshot = trajectory_every and step == limit
            if guard_step or final_snapshot or (ce_log_interval and step % ce_log_interval == 0):
                optimizer.zero_grad(set_to_none=True)
                if guard_step:
                    measured, split_metrics, split = measure()
                    exceeded = ce_guard(guard_ce, measured)
                    stopped = exceeded and ce_stop
                else:
                    devices = [device] if device.type == "cuda" else []
                    with torch.random.fork_rng(devices=devices):
                        measured, split_metrics, split = measure()
                metrics["heldout_ce"] = measured if math.isfinite(measured) else None
                metrics.update(split_metrics)
                if trajectory_every and (step % trajectory_every == 0 or final_snapshot or stopped):
                    metrics.update(snapshot(step, split))
                    metrics["guard_reference_ce"] = guard_ce if guard_step else None
                if guard_step and resume_check_pending:
                    # The first guard CE after a resume must repeat the stopped run's value at that step.
                    resume_check_pending = False
                    info = h0.read_json(out / "run_info.json")
                    entry = info["resumes"][-1]
                    before = entry["stopped_run_guard_ce"].get(str(step), entry["stopped_run_guard_ce"].get(step))
                    check = dict(step=step, heldout_ce=measured, stopped_run_heldout_ce=before,
                                 tolerance=RESUME_CHECK_REL)
                    if before is None:
                        check.update(passed=None, note="the stopped run did not reach this guard step")
                    else:
                        check.update(relative_difference=abs(measured - before) / before,
                                     passed=abs(measured - before) / before <= RESUME_CHECK_REL)
                    entry["first_guard_check"] = check
                    h0.save_json(out / "run_info.json", info)
                    print(f"resume check: {check}", flush=True)
                    if check["passed"] is False:
                        record(**metrics)
                        raise RuntimeError(f"Resume check failed at step {step}: held-out CE {measured:.6f} vs the "
                                           f"stopped run's {before:.6f} (limit {RESUME_CHECK_REL:.1%}); see "
                                           "run_info.json resumes")
                if guard_step:
                    metrics["stopped_ce"] = stopped
                    if not ce_stop:
                        metrics["guard_exceeded"] = exceeded
                    if reference is not None or reference_ce is not None:
                        metrics["guard_reference_ce"] = guard_ce
            record(**metrics)
            if save_at_step and (step in save_at_step or stopped):
                # Trajectory capture adds metadata at step zero. Keep it on updates.
                info = h0.read_json(info_path)
                saved = step in save_at_step and save_intermediate(
                    out, model, tokenizer, head, tap, device, metrics, coefficient, info)
                if (native == "checkin_p2" or required_saves) and step in save_at_step and not saved:
                    raise RuntimeError(f"Required step-{step} checkpoint could not be saved")
                if saved:
                    info["saved_steps"].append(step)
                if stopped:
                    info["not_reached_ce_stop"] = [n for n in info["save_at_step"] if n > step]
                if saved or stopped:
                    h0.save_json(info_path, info)
            if stopped:
                break
            if resume_every and step % resume_every == 0 and step < limit:
                optimizer.zero_grad(set_to_none=True)
                save_resume(out, model, optimizer, schedule, device, step=step, capped_steps=capped_steps,
                            wall=time.monotonic() - t0)
    optimizer.zero_grad(set_to_none=True)
    del optimizer, schedule
    details = dict(step=step, total_steps=steps, stopped=stopped, baseline_ce=baseline,
                   wall=time.monotonic() - t0, tap=tap)
    if native == "N1d160":
        details.update(max_steps=max_steps, schedule_steps=steps, parent_recipe="N1d")
    if stopped:
        details.update(heldout_ce=metrics["heldout_ce"], relative_rise_limit=CE_LIMIT, **split_metrics)
        if reference is not None or reference_ce is not None:
            details["guard_reference_ce"] = guard_ce
    if grad_cap:
        details["fraction_steps_capped"] = capped_steps / step
    if device.type == "cuda":
        details["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
    if no_save:
        h0.save_json(out / "DONE_PARTIAL.json", details)
        if stopped:
            h0.save_json(out / "STOPPED_CE.json", details)
        elif control_save:
            # the lambda-zero control's end weights, read if the candidate fails a retention gate.
            save_final(out, model, tokenizer, head, tap, details, partial=True)
            h0.save_json(out / "final" / "DONE_PARTIAL.json", details)
    elif stopped and stop_dir is not None:
        # The model at the trip step, under its own name: final/ only ever holds a completed epoch.
        name = stop_dir.format(step=step)
        details["saved"] = name
        save_final(out, model, tokenizer, head, tap, details, name=name)
        info_path = out / "run_info.json"
        info = h0.read_json(info_path) if info_path.exists() else {}
        info["ce_stop"] = {k: details.get(k) for k in ("step", "heldout_ce", "guard_reference_ce",
                                                         "relative_rise_limit", "saved")}
        h0.save_json(info_path, info)
    else:
        intended_end = limit if native == "N1d160" else steps
        save_final(out, model, tokenizer, head, tap, details, partial=step < intended_end)
    return details


def init_path(timing, arm):
    return (timing / "b34/h1b/fit_cap/mlp-hidden" if arm == "A" else timing / "b35/init_L21") / "head.pt"


def initial_model(base, init, tap, *, continued=False, restricted=False):
    """Load a frozen initializer or the unfused body and head from one joint run."""
    head, saved = load_head(init)
    if (saved["arm"] != "hidden" or saved.get("tap", "last") != tap
            or restricted and saved.get("query") != "restricted"):
        raise ValueError("Incompatible joint head type, tap or query")
    if continued:
        if base != init.parent / "final" or init.name != "head.pt" or "steps" not in saved:
            raise ValueError("Expected final/ and head.pt from a trained joint run")
    elif (saved["inputs"] != 2048 or saved.get("overdue_loss") != "cap" or saved.get("episode_norm") != "none"):
        raise ValueError("Incompatible B35 initial head")
    model = load_single_model(str(base))
    if model.config.hidden_size != saved["inputs"]:
        raise ValueError("Head input width differs from model")
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise ValueError("The BT model must retain its tied input embedding and lm_head")
    return model, head


def verify_reference(path, identity, steps, interval, *, interpolate=False):
    info = h0.read_json(path.with_name("run_info.json"))
    done = h0.read_json(path.with_name("DONE_PARTIAL.json"))
    if (any(info.get(k) != v for k, v in identity.items()) or info["lambda_value"] != 0
            or not info["no_save"] or done["stopped"] or done["step"] != steps or done["total_steps"] != steps):
        raise ValueError("Expected a complete lambda-zero reference from the same initializer and mix")
    reference = read_guard_reference(path)
    for step in range(0, steps + 1, interval):
        guard_reference_ce(reference, step, interpolate=interpolate)


@dataclass(frozen=True)
class RunOptions:
    mix: str = "b35"
    init: str = "default"
    query: str = "unrestricted"


DEFAULT_RUN = RunOptions()
LEGACY_RQ = RunOptions("rq", "restricted", "restricted")


def resolve_options(arm, tag, query, *, mix=None, init=None):
    if mix == "build_b2":
        raise ValueError("build_b2 requires --native checkin_p2")
    legacy = tag == "rq" and arm == "A" and query == "restricted"
    defaults = LEGACY_RQ if legacy else DEFAULT_RUN
    options = RunOptions(defaults.mix if mix is None else mix, defaults.init if init is None else init, query)
    if tag == "rq" and arm == "A" and options != LEGACY_RQ:
        raise ValueError("The reserved rq tag requires arm A, the rq mix, the restricted initializer, and restricted queries")
    if tag == "rq" and arm != "A" and query == "restricted" and mix is None and init is None:
        raise ValueError("The legacy restricted rq invocation requires arm A")
    if options != DEFAULT_RUN and tag is None:
        raise ValueError("Choose --tag for a non-default mix, initializer, or query")
    if options.init == "restricted" and arm != "A":
        raise ValueError("The restricted initializer is only available for arm A")
    if options.mix == "b36" and query != "restricted":
        raise ValueError("B36 uses restricted queries")
    return options


def paths_for_options(timing, arm, tag, options, *, calibrate=False):
    root = timing / ("b36" if options.mix == "b36" else "b35")
    out, calib = training_paths(root, arm, tag)
    tag_calib = out / "calib.json"
    if tag is not None and (calibrate or options != DEFAULT_RUN or tag_calib.exists()):
        calib = tag_calib
    if options.mix == "b36":
        # Both epochs use the same calibration and independently reload A_rqb.
        calib = root / "calib.json"
    init = root / "init_A_restricted/head.pt" if options.init == "restricted" else init_path(timing, arm)
    return out, calib, init


def run_paths(timing, arm, tag, query, *, mix=None, init=None, calibrate=False):
    options = resolve_options(arm, tag, query, mix=mix, init=init)
    return paths_for_options(timing, arm, tag, options, calibrate=calibrate)


def calibration_defaults(root, arm, out, path, options):
    if options == DEFAULT_RUN and path == root / arm / "calib.json":
        return asdict(DEFAULT_RUN)
    if out.name == "A_rq" and options == LEGACY_RQ:
        return {"mix": "rq", "init": "restricted"}
    return {}


def checkin_options(args, timing):
    control = args.lambda_value == 0
    candidate = not args.calibrate and not control
    root = timing / "checkin_p2"
    if (args.arm or args.prepare or args.init or args.mix not in (None, "build_b2")
            or args.max_steps is not None or args.trajectory_every
            or args.query not in (None, "unrestricted") or args.guard_reference
            or args.guard_interval not in (None, 10) or args.ce_log_interval not in (0, 10)
            or args.s_cap_ratio not in (None, 1.) or args.lambda_value not in (None, 0)
            or args.tag != ("control" if control else None) or args.no_save != control
            or args.save_at_step != ([100] if candidate else None)):
        raise ValueError("checkin_p2 requires calibration, --lambda-value 0 --tag control --no-save, "
                         "or a full candidate with --save-at-step 100")
    args.arm = args.native
    args.grad_cap = True
    args.guard_interval = args.ce_log_interval = NATIVE_GUARD_INTERVAL
    if candidate:
        args.guard_reference = root / "control/train_log.jsonl"
    out = root / ("control" if control else "candidate")
    return RunOptions(args.mix or "build_b", "native", "unrestricted"), out, root / "calib.json", None


def b3_options(args, timing):
    """Build-3 arm: calibration, a lambda-zero control (--lambda-value 0 --tag control --no-save [--max-steps N]),
    or the full candidate with the mid and end saves. Every recipe value comes from smodel.joint_head_b3."""
    from smodel import joint_head_b3 as b3

    variant = args.b3_variant or b3.VARIANT
    control = args.lambda_value == 0
    candidate = not args.calibrate and not control
    mode = args.b3_guard or b3.GUARD_MODE
    if variant not in b3.MIXES or mode not in b3.GUARD_MODES:
        raise ValueError("Unknown B3 variant or guard mode")
    if (args.arm or args.prepare or args.init or getattr(args, "init_from", None) or args.mix is not None
            or args.trajectory_every or args.query not in (None, b3.QUERY) or args.guard_reference
            or args.guard_interval not in (None, b3.GUARD_INTERVAL)
            or args.ce_log_interval not in (0, b3.GUARD_INTERVAL)
            or args.s_cap_ratio not in (None, b3.S_CAP_RATIO) or args.lambda_value not in (None, 0)
            or args.tag != ("control" if control else None) or args.no_save != control
            or (args.max_steps is not None and not control)
            or (args.save_at_step and not candidate) or (args.b3_guard is not None and not candidate)
            or (getattr(args, "b3_control_save", False) and not control)
            or (getattr(args, "b3_resume", False) and not candidate)):
        raise ValueError("B3 requires calibration, --lambda-value 0 --tag control --no-save [--max-steps N], "
                         "or the full candidate; the mix, initializer, schedule and guard are fixed")
    args.arm = b3.arm(variant)
    args.b3_variant = variant
    args.b3_guard = mode if candidate else None
    args.grad_cap = b3.GRAD_CAP
    args.s_cap_ratio = b3.S_CAP_RATIO
    args.guard_interval = args.ce_log_interval = b3.GUARD_INTERVAL
    where = b3.paths(timing, variant)
    if candidate and mode == "control":
        args.guard_reference = where["control"] / "train_log.jsonl"
    out = where["calib"].parent if args.calibrate else where["control" if control else "candidate"]
    return RunOptions(f"build3_{variant}", b3.INIT, b3.QUERY), out, where["calib"], None


def native_options(args, timing):
    from smodel.joint_head_native import QUERIES, RERUNS

    if args.native == "checkin_p2":
        return checkin_options(args, timing)
    if args.native == "B3":
        return b3_options(args, timing)
    reference = timing / "b35/A_lam0full/train_log.jsonl"
    query = QUERIES[args.native]
    if (args.arm or args.tag or args.prepare or args.init or args.init_from or args.lambda_value is not None
            or args.mix not in (None, "rq") or args.query not in (None, query)
            or args.guard_reference not in (None, reference) or args.guard_interval not in (None, NATIVE_GUARD_INTERVAL)
            or args.ce_log_interval not in (0, NATIVE_GUARD_INTERVAL)):
        raise ValueError("--native fixes the arm, BT initializer, rq mix, schedule, calibration and 10-step guard")
    args.arm = args.native
    args.guard_reference = reference
    args.grad_cap = True
    args.guard_interval = args.ce_log_interval = NATIVE_GUARD_INTERVAL
    out = timing / "b38" / args.native
    calib = out / "calib.json"
    if args.native == "N1d160":
        if args.max_steps not in (None, 160) or args.no_save:
            raise ValueError("N1d160 requires --max-steps 160 and a saved final checkpoint")
        args.max_steps = 160
        validate_save_steps(args.save_at_step, args.max_steps)
    if args.native in RERUNS:
        parent, ratio = RERUNS[args.native]
        if args.calibrate or args.s_cap_ratio not in (None, ratio):
            raise ValueError(f"{args.native} requires --s-cap-ratio {ratio} and reuses {parent} calibration")
        args.s_cap_ratio = ratio
        calib = out.parent / parent / "calib.json"
        if not calib.is_file():
            raise ValueError(f"{args.native} requires {calib}")
    return RunOptions("rq", "BT", query), out, calib, None


def main():
    from smodel import joint_head_b3, joint_head_native

    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--calibrate", action="store_true")
    phase.add_argument("--prepare", action="store_true")
    parser.add_argument("--arm", choices=TAPS)
    parser.add_argument("--native", choices=(*joint_head_native.QUERIES, "checkin_p2", "B3"))
    parser.add_argument("--b3-variant", choices=tuple(joint_head_b3.MIXES),
                        help="B3 only: k2 (default), k2_released (offline release rebuild), or k1 (lean fallback); "
                             "selects the mix and output directory")
    parser.add_argument("--b3-guard", choices=("progress", "control", "static"),
                        help="B3 candidate only: CE guard reference (default progress: A_lam0full at s x 216/total)")
    parser.add_argument("--b3-resume", action="store_true",
                        help="B3 candidate only: continue a stopped run from candidate/resume/state.pt "
                             "(same code, mix, guard and saves; logged in run_info.json resumes)")
    parser.add_argument("--b3-control-save", action="store_true",
                        help="B3 lambda-zero control only: also save its last weights to control/final/ "
                             "(the run stays --no-save: no mid save, DONE_PARTIAL.json)")
    parser.add_argument("--decision-head-lr", type=float, default=1e-4)
    parser.add_argument("--guard-interval", type=int)
    parser.add_argument("--trajectory-every", type=int, metavar="K",
                        help="Save native features and class CE every K optimizer steps and at exit")
    parser.add_argument("--ce-log-interval", type=int, default=0)
    parser.add_argument("--lambda-value", type=float)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--save-at-step", type=int, nargs="+", action="extend", metavar="N",
                        help="Save HF checkpoints after these unique positive optimizer steps before the last step")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--tag")
    parser.add_argument("--guard-reference", type=Path)
    parser.add_argument("--grad-cap", action="store_true")
    parser.add_argument("--s-cap-ratio", type=float,
                        help="Limit the weighted S gradient to this multiple of the CE norm (default 1, N1c/N2c 0.5)")
    parser.add_argument("--mix", choices=("b35", "rq", "b36", "build_b2"), help="Training mix (default b35)")
    initializer = parser.add_mutually_exclusive_group()
    initializer.add_argument("--init", choices=("default", "restricted"), help="Frozen head initialization")
    initializer.add_argument("--init-from", type=Path,
                             help="HF directory for checkin_p2, otherwise joint run containing final/ and head.pt")
    parser.add_argument("--query", choices=("unrestricted", "restricted"))
    args = parser.parse_args()
    try:
        if args.save_at_step and (args.prepare or args.calibrate):
            raise ValueError("--save-at-step requires training")
        validate_save_steps(args.save_at_step, args.max_steps)
        validate_trajectory(args.trajectory_every, args.native and not args.calibrate, NATIVE_GUARD_INTERVAL)
        if (args.b3_variant or args.b3_guard or args.b3_control_save or args.b3_resume) and args.native != "B3":
            raise ValueError("--b3-variant, --b3-guard, --b3-control-save and --b3-resume require --native B3")
    except ValueError as error:
        parser.error(str(error))
    storage = Path(rtpaths.root())
    torch.set_num_threads(1)
    if args.prepare and not args.native:
        data.prepare(storage)
        return
    if not args.native and (args.arm is None or not math.isfinite(args.decision_head_lr) or args.decision_head_lr <= 0):
        parser.error("Choose an arm and a positive decision head learning rate")
    timing = storage / "runs/timing"
    root, tap = timing / "b35", "last" if args.native else TAPS[args.arm]
    try:
        if args.native:
            options, out, calib_path, init = native_options(args, timing)
        else:
            if args.guard_interval is None:
                args.guard_interval = GUARD_INTERVAL
            options = resolve_options(args.arm, args.tag, args.query or "unrestricted", mix=args.mix,
                                      init="joint" if args.init_from else args.init)
            out, calib_path, init = paths_for_options(timing, args.arm, args.tag, options, calibrate=args.calibrate)
        validate_run_limits(args.guard_interval, args.ce_log_interval, args.max_steps)
        if args.s_cap_ratio is None:
            args.s_cap_ratio = 1.
        if not math.isfinite(args.s_cap_ratio) or args.s_cap_ratio < 0:
            raise ValueError("--s-cap-ratio must be finite and nonnegative")
        if args.s_cap_ratio != 1.:
            args.grad_cap = True
        validate_lambda_override(args.lambda_value, args.tag)
        if args.mix == "b36" and args.init_from is None:
            raise ValueError("B36 requires --init-from")
        if args.calibrate and args.lambda_value is not None:
            raise ValueError("Calibration takes no lambda override")
    except ValueError as error:
        parser.error(str(error))
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Joint calibration and training require exactly one assigned GPU")
    base = timing / "b30/sft_bt_s0/final"
    checkin = args.native == "checkin_p2"
    if checkin:
        base = (args.init_from or timing / "b38/N1d160/final").resolve(strict=True)
        if not (base / "model.safetensors").is_file() or out.resolve() in base.parents:
            raise ValueError("checkin_p2 requires a separate native HF checkpoint directory")
    elif args.init_from:
        run = args.init_from.resolve(strict=True)
        base, init = run / "final", run / "head.pt"
        if not base.is_dir() or not init.is_file() or run == out.resolve():
            raise ValueError("--init-from requires a separate run containing final/ and head.pt")
    out.mkdir(parents=True, exist_ok=True)
    resuming = getattr(args, "b3_resume", False)
    if resuming:
        if not (out / RESUME_DIR / "state.pt").is_file() or not (out / "run_info.json").is_file():
            raise ValueError(f"--b3-resume needs {out}/{RESUME_DIR}/state.pt and run_info.json")
        if any((out / name).exists() for name in ("final", "final.tmp", "DONE", "DONE_PARTIAL.json", "STOPPED_CE.json")):
            raise ValueError(f"{out} already finished or stopped on the CE guard; nothing to resume")
    elif not args.calibrate and any((out / name).exists() for name in
                                    ("train_log.jsonl", "final", "final.tmp", "DONE_PARTIAL.json", "STOPPED_CE.json")):
        raise ValueError(f"Training output already exists at {out}")
    if args.calibrate and (args.native or args.tag is not None) and calib_path.exists():
        raise FileExistsError(f"Tagged calibration already exists at {calib_path}")
    masked_ce = args.native in joint_head_native.MASKED_CE
    b3 = args.native == "B3"
    if args.native:
        if (out / "head.pt").exists():
            raise ValueError("Unexpected decision head in native run")
        if b3:
            batches, guard, stats = joint_head_b3.load_batches(timing, args.b3_variant)
        elif checkin:
            from smodel import joint_head_checkin_p2

            batches, guard, stats = joint_head_checkin_p2.load_batches(timing, option_b=True,
                                                                       splice=options.mix == "build_b2")
        else:
            batches, guard, stats = joint_head_native.load_batches(timing, args.native)
            # N1d verifies the original teacher counts before the held-out exclusion.
            verify_reference(args.guard_reference, dict(tap="last", epochs=1, micro_batch=8, global_batch=64),
                             stats["steps"], args.guard_interval, interpolate=masked_ce)
    elif options.mix == "b36":
        from smodel import joint_head_checkin

        batches, guard, stats = joint_head_checkin.load_batches(timing)
    elif options.mix == "rq" or options.query == "restricted":
        from smodel import joint_head_restricted

        if args.guard_reference is not None and not args.guard_reference.is_absolute() and not args.guard_reference.is_file():
            args.guard_reference = root / args.guard_reference
        batches, guard, stats = joint_head_restricted.load_batches(root, mix=options.mix, query=options.query)
    else:
        rollouts, teachers, guard, stats = data.load_mix(root)
        batches = data.mixed_batches(rollouts, teachers, 8)
    b3_reference = b3_reference_ce = None
    b3_train = {}
    if b3:
        steps = stats["steps"]
        mid = joint_head_b3.mid_save_step(steps)
        if args.save_at_step not in (None, [mid]) or (args.max_steps is not None and args.max_steps > steps):
            parser.error(f"B3 saves at step {mid} of {steps} (round 3/4, half up) and the end; "
                         f"--max-steps (control only) is at most {steps}")
        if args.b3_guard is not None:
            args.save_at_step = [mid]
    try:
        validate_save_steps(args.save_at_step, math.ceil(len(batches) / 8))
    except ValueError as error:
        parser.error(str(error))
    order_digest = verify_b35_batch_order(batches) if options.mix == "b35" else batch_order_digest(batches, accumulation=8)
    if args.native:
        metadata = dict(arm=args.arm, native=args.native, tap=tap, init_sha256=h0.sha256(base / "model.safetensors"),
                        data_sha256=stats["data_sha256"], positions=stats["positions"],
                        positions_sha256=stats["positions_sha256"])
        if checkin:
            metadata.update(init_from=str(base), kl_beta=joint_head_checkin_p2.KL_BETA,
                            guard_sha256=stats["files"]["b36/mix/guard.jsonl.gz"])
        elif b3:
            metadata.update(variant=args.b3_variant, teacher_order_sha256=stats["teacher_order_sha256"],
                            guard_sha256=stats["guard_sha256"])
        elif options.query == "unrestricted":
            metadata["conversions"] = stats["conversions"]
    else:
        metadata = dict(arm=args.arm, tap=tap, init_sha256=h0.sha256(init), data_sha256=stats["data_sha256"])
    if args.init_from and not checkin:
        metadata.update(init_from=str(run), body_sha256={p.name: h0.sha256(p) for p in sorted(base.glob("*.safetensors"))})
    if options.mix == "b36":
        metadata.update(guard_sha256=stats["guard_sha256"], checkin_tail=stats["checkin_tail"])
    if "teacher_order_sha256" in stats and not checkin and not b3:
        metadata.update(teacher_order_sha256=stats["teacher_order_sha256"],
                        fresh_manifest_sha256=stats["fresh_manifest_sha256"])
    calibration_identity = {**metadata, **asdict(options)}
    if args.native in joint_head_native.RERUNS:
        # Verify the parent receipt against the rebuilt data, S targets and BT weights.
        parent, _ = joint_head_native.RERUNS[args.native]
        calibration_identity.update(arm=parent, native=parent)
        if args.native in joint_head_native.N1D_CANDIDATES:
            # The CPU build checks the unsliced, unmodified N1 epoch against both receipts.
            calibration_identity.update(stats["parent"])
    if checkin and args.guard_reference:
        verify_reference(args.guard_reference, dict(calibration_identity, epochs=1, micro_batch=8, global_batch=64,
                                                    guard_interval=10, grad_cap=True, backbone_lr=BODY_LR),
                         stats["steps"], args.guard_interval)
    if options.mix == "b36" and args.guard_reference:
        verify_reference(args.guard_reference, calibration_identity, stats["steps"], args.guard_interval)
    if b3 and not args.calibrate:
        mode = args.b3_guard or joint_head_b3.control_log_mode()
        if mode == "progress":
            b3_reference, reference_log = joint_head_b3.verify_progress_reference(timing)

            def b3_reference_ce(step):
                return joint_head_b3.progress_reference_ce(reference_log, step, stats["steps"])
        elif mode == "control":
            b3_reference = args.guard_reference
            joint_head_b3.verify_control(b3_reference, calibration_identity, stats["steps"], args.guard_interval)
        if mode == "progress":
            b3_train.update(baseline_reference=b3_reference_ce(0), baseline_rel_tol=joint_head_b3.STEP0_REL_TOL)
        if args.b3_control_save:
            b3_train.update(control_save=True)
        if args.b3_guard is not None:      # the candidate: resumable
            b3_train.update(resume_every=joint_head_b3.RESUME_EVERY, resume=bool(args.b3_resume))
        b3_train.update(reference_ce=b3_reference_ce, stop_dir=joint_head_b3.STOP_DIR,
                        ce_stop=args.b3_guard is not None or joint_head_b3.CONTROL_STOPS,
                        required_saves=joint_head_b3.MID_SAVE_REQUIRED)
    legacy_defaults = calibration_defaults(root, args.arm, out, calib_path, options)
    coefficient = None if args.calibrate else calibrated_lambda(
        calib_path, calibration_identity, args.lambda_value, args.tag, legacy_defaults=legacy_defaults)

    torch.manual_seed(0)
    device = torch.device("cuda")
    tk = AutoTokenizer.from_pretrained(base, local_files_only=True)
    if args.native:
        from rtstream.format import Ids

        model, head = load_single_model(str(base)), None
        if Ids.of(tk).r != joint_head_native.R_ID or model.lm_head.weight is not model.get_input_embeddings().weight:
            raise ValueError("Native BT requires the registered [r] token and tied LM head")
    else:
        model, head = initial_model(base, init, tap, continued=bool(args.init_from), restricted=options.init == "restricted")
    model.to(device).train()
    model.tie_weights()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if head is not None:
        head.to(device).train()
    if args.calibrate:
        chosen = random.Random(0).sample(batches, 16)
        result = calibrate(model, head, chosen, tk.pad_token_id, device, tap)
        receipt = calibration_identity if args.native or args.tag is not None else metadata
        h0.save_json(calib_path, dict(result, **receipt, micro_batch=8, seed=0))
        print({k: result[k] for k in ("lambda", "ce", "s", "lambda_s_over_ce")}, flush=True)
        return
    info = dict(metadata, lambda_value=coefficient, micro_batch=8, global_batch=64, epochs=1,
                backbone_lr=BODY_LR, lm_head_lr=BODY_LR, decision_head_lr=args.decision_head_lr,
                warmup_ratio=.1, weight_decay=WEIGHT_DECAY, max_grad_norm=CLIP, scheduler="cosine", bf16=True,
                **{k: stats[k] for k in ("rows", "tokens", "decisions", "episodes", "padded_tokens")})
    if args.native:
        del info["decision_head_lr"]
    if "rollout_composition" in stats:
        info.update(rollout_composition=stats["rollout_composition"], reference_teacher_ce=stats["ce_reference"])
    if options != DEFAULT_RUN or (args.tag is not None and calib_path.parent == out):
        info.update(asdict(options))
    if (args.guard_interval != GUARD_INTERVAL or args.ce_log_interval or args.lambda_value is not None
            or args.max_steps or args.no_save or args.tag or args.guard_reference or args.grad_cap):
        info.update(first_50_batch_order_sha256=order_digest, ce_log_interval=args.ce_log_interval,
                    guard_interval=args.guard_interval,
                    guard_reference=str(args.guard_reference) if args.guard_reference else None,
                    max_steps=args.max_steps, no_save=args.no_save, grad_cap=args.grad_cap, tag=args.tag)
    if args.s_cap_ratio != 1. or masked_ce:
        info["s_cap_ratio"] = args.s_cap_ratio
    content_markers = None
    if b3:
        from analysis.exp02.mix_export import code_commit

        mode = args.b3_guard or joint_head_b3.control_log_mode()
        info.update(variant=args.b3_variant, mix_path=stats["mix"], mix_report_sha256=stats["report_sha256"],
                    micro_batches=stats["micro_batches"], total_steps=stats["steps"],
                    mid_save_step=joint_head_b3.mid_save_step(stats["steps"]), end_save_step=stats["steps"],
                    lambda_source=str(calib_path), parent_recipe="N1d", s_cap_ratio=args.s_cap_ratio,
                    guard_mode=mode if args.b3_guard else f"{mode} (log only, lambda-zero control)",
                    guard_reference=str(b3_reference) if b3_reference else None,
                    guard_reference_sha256=h0.sha256(b3_reference) if b3_reference else None,
                    guard_stops=b3_train["ce_stop"], control_save=bool(args.b3_control_save),
                    guard_limit=CE_LIMIT, stop_dir=joint_head_b3.STOP_DIR, git_commit=code_commit())
        if mode == "progress":
            info.update(progress_mapping=f"s x {joint_head_b3.PROGRESS_REFERENCE_STEPS} / {stats['steps']}, "
                                         "linear between logged steps, held past the last",
                        progress_reference_steps=joint_head_b3.PROGRESS_REFERENCE_STEPS)
    if args.native in joint_head_native.RERUNS:
        info["lambda_source"] = str(calib_path)
        if masked_ce:
            content_markers = Ids.of(tk)
            info.update(masked_ce_tokens=joint_head_ce.mask_decisions(batches, content_markers),
                        deviation=f"{args.native}, CE masked on listening-time decision tokens; "
                                  "content-only relative guard")
        elif args.native in joint_head_native.N1D_CANDIDATES:
            info.update(within_turn=stats["within_turn"], heldout_sha256=stats["heldout_sha256"],
                        deviation="N1d, within-turn teacher re-open as event (R1e)")
            if args.native == "N1d160":
                info.update(parent_recipe="N1d", schedule_steps=stats["steps"],
                            deviation="N1d160, N1d recipe stopped at 160 of 216 steps "
                                      "(full-epoch cosine), selection candidate")
        else:
            info["deviation"] = f"S cap 0.5 x CE after {parent} CE-guard stop at step 30"
    if resuming:
        # Same run: every value recomputed now must equal the stopped run's; later keys (saves, step-0 check,
        # resumes) are kept.
        old = h0.read_json(out / "run_info.json")
        fresh = json.loads(json.dumps(info, default=str))
        changed = sorted(k for k in fresh if old.get(k) != fresh[k])
        if changed:
            raise ValueError(f"Resume: run_info differs from the stopped run in {changed}")
        info = old
    elif b3:
        info["resume_every"] = b3_train.get("resume_every")
    h0.save_json(out / "run_info.json", info)
    print(info, flush=True)
    kl_reference = None
    if checkin:
        kl_reference = load_single_model(str(base)).requires_grad_(False).eval().to(device)
    result = train_epoch(model, head, tk, batches, guard, out, device, tap, coefficient,
                         decision_head_lr=args.decision_head_lr, guard_interval=args.guard_interval,
                         ce_log_interval=args.ce_log_interval, max_steps=args.max_steps, no_save=args.no_save,
                         guard_reference=args.guard_reference, grad_cap=args.grad_cap, s_cap_ratio=args.s_cap_ratio,
                         content_markers=content_markers, trajectory_every=args.trajectory_every,
                         save_at_step=args.save_at_step, native=args.native, kl_reference=kl_reference,
                         **b3_train)
    if result["stopped"]:
        raise SystemExit(f"{out.name} exceeded the CE guard")


if __name__ == "__main__":
    main()
