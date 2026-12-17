"""Collect, extract and fit the H0 [r] row on frozen BT, then gate checkpoint publication."""

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_hf, load_vllm

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import gzip
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
from tempfile import TemporaryDirectory
import time

from analysis.exp02 import timing_policy as policy

RATE = policy.RATE
R_ID = policy.R_ID
HEAD = "lm_head.weight"
EMBED = "model.embed_tokens.weight"
EXCLUDED = -1
OFF_LABEL = -2
SEED = 0
L2_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
REQUIRED_GATES = ("short_silence_auc", "wake_hazard", "pre_r_thought_hazard")


@dataclass(frozen=True)
class Position:
    index: int                 # next-token index, predicted by hidden state index - 1
    type: str
    clock: int
    silence: int               # steps since last delivered arrival, or -1 before any arrival
    policy: str
    phase: str
    label: int
    in_loss: bool
    at_wake: bool
    before_first_open: bool


def decision_label(kind, silence, clock, due, *, mid_input=False, mid_thought=False):
    if mid_thought:
        return 0
    if kind == "R" and RATE // 2 <= silence < RATE:
        return EXCLUDED
    return int(kind == "R" and not mid_input and clock >= due)


def item_splits(items, seed=SEED):
    items = sorted(set(items))
    random.Random(seed).shuffle(items)
    n = round(len(items) / 5)
    return {item: "heldout" if i < n else "fit" for i, item in enumerate(items)}


def policy_context(spec, arrivals, end, labels):
    from rtstream.arrival import sentence_final

    states = list(policy.states(spec, arrivals, labels, end=end, threshold=.5))
    starts = [s.start for s in states]
    prefixes = list(policy.prefixes(spec["units"]))
    mid_input = [i < len(prefixes) - 1 and not sentence_final(p) for i, p in enumerate(prefixes)]
    due_steps = [s.start + policy.draw(spec["id"], s.index, "open") if s.kind == "R" else None for s in states]
    final = next((i for i in reversed(range(len(states))) if states[i].kind == "R"), None)
    all_arrivals = sorted(a[0] for a in arrivals if a[0] <= end)
    nulls = list(policy.null_windows(spec, arrivals, end))

    def at(clock):
        k = bisect_right(starts, clock) - 1
        state = states[k] if k >= 0 else None
        pol = state.kind if state else "none"
        mid = bool(state and mid_input[state.index])
        if any(start <= clock < stop for _, start, stop in nulls):
            pol = "N"
        a = bisect_right(all_arrivals, clock) - 1
        silence = clock - all_arrivals[a] if a >= 0 else -1
        due = due_steps[k] if pol == "R" else None
        return pol, silence, due, mid

    return at, states[final].start if final is not None else None, due_steps[final] if final is not None else None


def model_steps(seq, model, prompt, markers):
    """Yield the mode before each model action, as in the streaming decoder."""
    closes = {*markers.stop, markers.t}
    mode, opened = None, False
    for i in range(prompt, len(seq)):
        if not model[i]:
            continue
        yield i, mode, opened
        token = seq[i]
        if token == markers.r:
            mode, opened = "reply", True
        elif token in closes:
            mode = "think" if token == markers.t else None


def collect_positions(spec, seq, model, clocks, arrivals, prompt, end, markers, is_boundary, is_text, labels):
    if not (0 < prompt <= len(seq) == len(model) == len(clocks)):
        raise ValueError(f"{spec['id']}: misaligned token sequence")
    at, final_r, _ = policy_context(spec, arrivals, end, labels)
    wake_ids = {*markers.wake_k.values(), *markers.now_s.values()}

    def tagged(i, kind, clock, at_wake, opened, teacher_label=None):
        pol, silence, due, mid = at(clock)
        label = teacher_label if teacher_label is not None else decision_label(
            pol, silence, clock, due, mid_input=mid, mid_thought=kind == "mid_thought")
        ambiguous = teacher_label is None and pol == "R" and RATE // 2 <= silence < RATE
        phase = "post_R" if final_r is not None and clock >= final_r else "pre_R"
        return Position(i, kind, clock, silence, pol, phase, label, label >= 0 and not ambiguous, at_wake, not opened)

    result = []
    for i, mode, opened in model_steps(seq, model, prompt, markers):
        token, prev = seq[i], seq[i - 1]
        wake = not model[i - 1] and prev in wake_ids
        in_thought = mode == "think" and model[i - 1] and is_text(prev)
        if mode == "reply":
            result.append(tagged(i, "inside_reply", clocks[i], wake, opened, OFF_LABEL))
            # The raw context after [/] is available even when [/] ends the trace or the environment
            # injects a control token before the next model step.
            if token == markers.end and (i + 1 == len(seq) or not model[i + 1]):
                result.append(tagged(i + 1, "after_reply_end", clocks[i] + 1, False, opened, OFF_LABEL))
        elif in_thought and is_text(token) and not is_boundary(prev):
            result.append(tagged(i, "mid_thought", clocks[i], wake, opened))
        elif opened:
            result.append(tagged(i, "reply_segment", clocks[i], wake, opened, int(token == markers.r)))
        else:
            if wake:
                kind = "wake"
            elif not model[i - 1]:
                kind = "after_input"
            elif in_thought:
                kind = "thought_boundary" if is_boundary(prev) else "thought_end"
            elif mode == "think" or token == markers.r:
                kind = "thought_end"
            else:
                kind = None
            if kind:
                result.append(tagged(i, kind, clocks[i], wake, opened))
    return result


def sample_positions(positions, rng):
    """Uniformly cap interior thought positions, then uniformly cap the row."""
    mid = [p for p in positions if p.type == "mid_thought"]
    rest = [p for p in positions if p.type != "mid_thought"]
    pool = rest + rng.sample(mid, min(16, len(mid)))
    return sorted(rng.sample(pool, min(64, len(pool))), key=lambda p: p.index)


def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_positions_manifest(path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=3) as out:
        for row in rows:
            out.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
    tmp.replace(path)


def sha256(path):
    from analysis.exp02.mix_export import sha256 as digest

    return digest(path)


def export_data(source, n, tok, markers):
    from analysis.exp02 import mix_export as mix, rl_eot_calibration as cal, timing_dagger as td
    from rtstream.timing_rl_pool import family

    stream = source / "streaming.jsonl"
    receipts = td.unique_index(r for r in mix.rows(source / "selection_ids.jsonl") if r["kind"] == "streaming")
    normalize = td.wait_reply_normalizer(receipts, tok)
    dolly_refs, *_ = cal.episode_sources(stream, only_tasks={"dolly"})
    dolly = {sid: family(raw["spec"]) for sid, raw, _ in cal.selected_episodes(dolly_refs, normalize_reply=normalize)}
    groups = defaultdict(list)
    for sid, receipt in receipts.items():
        group = dolly[sid] if receipt["task"] == "dolly" else receipt["task"]
        groups[group].append(sid)
    sizes = {k: len(v) for k, v in groups.items()}
    quotas = td.apportion(sizes, n)
    rng = random.Random(SEED)
    selected = {sid: group for group in sorted(groups) for sid in rng.sample(sorted(groups[group]), quotas[group])}
    print(json.dumps({"export_families": sizes, "export_sample": quotas}), flush=True)
    examples = td.unique_index(row for row in mix.rows(stream) if row["id"] in selected)
    wanted, *_ = cal.episode_sources(stream, only_ids=selected.keys())
    data = {}
    for sid, raw, _ in cal.selected_episodes(wanted, normalize_reply=normalize):
        row = examples.pop(sid)
        tokens, arrivals, end = td.export_tokens(row, receipts[sid], raw, markers)
        data[sid] = (raw["spec"], row["input_ids"], [t.model for t in tokens], [t.clock for t in tokens],
                     arrivals, row["prompt_len"], end, selected[sid])
    if set(data) != set(selected):
        raise ValueError(f"Unresolved export rows: {sorted(selected.keys() - data.keys())[:10]}")
    return data


def collect(storage, run, base, n):
    from transformers import AutoTokenizer

    from analysis.exp02 import rl_eot_calibration as cal
    from analysis.exp02.timing_boundary import boundary_test
    from analysis.exp02.timing_prepare import label_cache
    from rtstream.format import BASE_VOCAB, Ids
    from rtstream.timing_rl_pool import family

    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    markers = Ids.of(tok)
    if markers.r != R_ID:
        raise ValueError("Unexpected [r] tokenizer ID")
    special = set(tok.all_special_ids)
    is_boundary = boundary_test(tok)

    def is_text(token):
        return token < BASE_VOCAB and token not in special

    timing = storage / "runs/timing"
    labels, _ = label_cache(storage, [timing / "b18/strict.json"], threshold=.5)
    export = export_data(timing / "b30/export_bt4/arm_S", n, tok, markers)
    dumps = sorted((timing / "b31/roll_bt/dump").glob("*.jsonl.gz"))
    if not dumps:
        raise ValueError("No B31 BT rollout dumps found")

    rows = []
    balance = defaultdict(lambda: defaultdict(Counter))
    by_family = defaultdict(Counter)
    skipped = Counter()

    def add(source, data):
        spec, seq, model, clocks, arrivals, prompt, end, group = data
        rng = random.Random(f"{SEED}/{source}/{spec['id']}")
        positions = sample_positions(
            collect_positions(spec, seq, model, clocks, arrivals, prompt, end, markers, is_boundary, is_text, labels),
            rng)
        by_family[source][group] += 1
        for p in positions:
            category = str(p.label) if p.in_loss else "off_label" if p.label == OFF_LABEL else "excluded"
            balance[source][p.type][category] += 1
        if not positions:
            skipped[source] += 1
        rows.append(dict(source=source, item=spec["id"], family=group,
                         ids=seq[:positions[-1].index] if positions else [],
                         positions=[asdict(p) for p in positions]))

    for sid in sorted(export):
        add("export", export.pop(sid))
    for path in dumps:
        for trace in cal.rows(path):
            spec = trace["spec"]
            add("rollout", (spec, trace["ids"], [r == "model" for r in trace["roles"]], trace["clock_at"],
                            trace["arrivals"], trace["prompt_len"], trace["clock"],
                            "wait" if policy.wait_rule(spec) else family(spec)))
    if sum(by_family["rollout"].values()) != 2862:
        raise ValueError("Expected 2,862 B31 BT rollouts")
    splits = item_splits(r["item"] for r in rows)
    # Mix rows before sharding so the first GPU shard is representative for throughput.
    random.Random(SEED).shuffle(rows)
    run.mkdir(parents=True, exist_ok=True)
    manifest = run / "positions.jsonl.gz"
    save_positions_manifest(manifest, (dict(row, split=splits[row["item"]]) for row in rows))
    report = dict(rows_by_source={k: sum(v.values()) for k, v in by_family.items()},
                  rows_by_family=by_family, rows_without_positions=skipped, items_by_split=Counter(splits.values()),
                  rows_by_source_and_split={k: Counter(splits[r["item"]] for r in rows if r["source"] == k)
                                            for k in by_family},
                  positions=sum(sum(c.values()) for v in balance.values() for c in v.values()),
                  class_balance=balance, manifest_sha256=sha256(manifest))
    save_json(run / "collect.json", report)
    print(json.dumps(report, indent=2), flush=True)


def chunks(rows, size):
    chunk = []
    for row in rows:
        chunk.append(row)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def read_json(path):
    return json.loads(path.read_text())


def bt_row(base):
    from safetensors import safe_open
    import torch

    tensors = []
    for name in (HEAD, EMBED):
        with safe_open(checkpoint_tensor_file(base, name), framework="pt", device="cpu") as f:
            tensors.append(f.get_slice(name)[R_ID])
    head, embed = tensors
    if head.dtype != torch.bfloat16 or not torch.equal(head.view(torch.int16), embed.view(torch.int16)):
        raise ValueError("Expected identical BF16 BT head and input embedding rows")
    return head.float().numpy()


def row_features(model, ids, index, *, head_chunk=None):
    """Run the decoder once and evaluate the frozen head at selected causal indices only."""
    import torch

    h = model.model(ids, use_cache=False).last_hidden_state[0].index_select(0, index)
    offsets, probs = [], []
    for selected in h.split(head_chunk or len(h)):
        logits = model.lm_head(selected).float()
        r_logits = logits[:, R_ID].clone()
        logits[:, R_ID] = -torch.inf
        log_s = logits.logsumexp(dim=-1)
        offsets.append(log_s)
        probs.append((r_logits - log_s).sigmoid())
    return h, torch.cat(offsets), torch.cat(probs)


def extract(run, base, shard_rows, max_shards):
    from analysis.exp02.rl_eot_calibration import rows

    manifest = run / "positions.jsonl.gz"
    report = read_json(run / "collect.json")
    digest = sha256(manifest)
    if digest != report["manifest_sha256"]:
        raise ValueError("Positions manifest differs from collect report")
    out = run / "feats"
    out.mkdir(exist_ok=True)
    job = dict(manifest_sha256=digest, bt_row_sha256=array_digest(bt_row(base)), shard_rows=shard_rows,
               shards=math.ceil(sum(report["rows_by_source"].values()) / shard_rows))
    extraction_manifest(out, job)
    extract_batches(base, out, rows(manifest), job, max_shards)


def extraction_manifest(out, job):
    metadata = out / "manifest.json"
    if metadata.exists():
        if read_json(metadata) != job:
            raise ValueError("Existing features use a different manifest, BT row or shard size")
    else:
        save_json(metadata, job)

def extract_batches(base, out, rows, job, max_shards, *, head_chunk=None):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM

    model = None
    completed = 0
    for shard, batch in enumerate(chunks(rows, job["shard_rows"])):
        path = out / f"{shard:03d}.npz"
        if path.exists():
            continue
        if max_shards and completed >= max_shards:
            return
        start = time.monotonic()
        if model is None:
            model = load_hf(AutoModelForCausalLM, base, dtype=torch.bfloat16, local_files_only=True,
                                                        attn_implementation="sdpa").to("cuda").eval()
        tags = defaultdict(list)
        hidden, offsets, bt_probs = [], [], []
        with torch.inference_mode():
            for row in batch:
                positions = row["positions"]
                if not positions:
                    continue
                ids = torch.tensor([row["ids"]], device="cuda")
                index = torch.tensor([p["index"] - 1 for p in positions], device="cuda")
                h, log_s, p_bt = row_features(model, ids, index, head_chunk=head_chunk)
                hidden.append(h.to(torch.float16).cpu().numpy())
                offsets.append(log_s.cpu().numpy())
                bt_probs.append(p_bt.cpu().numpy())
                for p in positions:
                    for k, v in p.items():
                        tags[k].append(v)
                    for key in ("source", "family", "item", "split"):
                        tags[key].append(row[key])
        tmp = path.with_suffix(".npz.tmp")
        with tmp.open("wb") as f:
            np.savez(f, h=np.concatenate(hidden), log_s=np.concatenate(offsets), p_bt=np.concatenate(bt_probs),
                     **{k: np.array(v) for k, v in tags.items()})
        tmp.replace(path)
        completed += 1
        print(f"{path.name}  rows={len(batch)} positions={sum(map(len, hidden))} "
              f"prefix_tokens={sum(len(row['ids']) for row in batch)} "
              f"wall_seconds={time.monotonic() - start:.1f}", flush=True)
    save_json(out / "complete.json", job)


def array_digest(x):
    import hashlib

    return hashlib.sha256(x.tobytes()).hexdigest()


def feature_batches(run, base):
    import numpy as np

    root = run / "feats"
    job = read_json(root / "complete.json")
    if (job != read_json(root / "manifest.json") or job["bt_row_sha256"] != array_digest(bt_row(base))
            or job["manifest_sha256"] != read_json(run / "collect.json")["manifest_sha256"]):
        raise ValueError("Features do not match the collected positions or BT row")
    for shard in range(job["shards"]):
        with np.load(root / f"{shard:03d}.npz", allow_pickle=False) as data:
            yield data


def class_weights(y, dtype, loss="balanced"):
    import numpy as np

    if loss == "natural":
        return np.full(len(y), 1 / len(y), dtype=dtype)
    counts = np.bincount(y, minlength=2)
    if len(counts) != 2 or not counts.all():
        raise ValueError("Both classes are required for balanced BCE")
    return (0.5 / counts[y]).astype(dtype)


def offset_logistic(w, h, log_s, y, weights, anchor, l2):
    """Weighted BCE and analytic gradient for the offset logistic head."""
    import numpy as np
    from scipy.special import expit

    z = h @ w.astype(h.dtype) - log_s
    signed = 2 * y - 1
    margin = -signed * z
    diff = w - anchor
    loss = np.sum(weights * np.logaddexp(0, margin), dtype=np.float64) + l2 * (diff @ diff)
    grad = h.T @ (-signed * weights * expit(margin)) + 2 * l2 * diff
    return float(loss), grad


def observed_reply_targets(types, labels, in_loss):
    """At H0's raw post-close prefixes the trace emits no model [r].

    An immediate model decision after [/] already appears as a reply_segment
    with its observed action. The raw off-label contexts end or inject env tokens.
    """
    import numpy as np

    after_end = types == "after_reply_end"
    segment = types == "reply_segment"
    if np.any(segment & ~np.isin(labels, (0, 1))):
        raise ValueError("Missing observed action on a reply-segment decision")
    return np.where(after_end, 0, labels), in_loss | after_end | segment


def fit_arrays(run, base, *, h0b=False):
    import numpy as np

    h, offsets, labels, items = [], [], [], []
    counts = defaultdict(Counter)
    for data in feature_batches(run, base):
        y, in_loss = data["label"], data["in_loss"]
        if h0b:
            typ = data["type"]
            y, in_loss = observed_reply_targets(typ, y, in_loss)
            for name in ("after_reply_end", "reply_segment"):
                slot = (data["split"] == "fit") & (typ == name)
                counts[name].update({str(i): int((y[slot] == i).sum()) for i in (0, 1)})
        keep = (data["split"] == "fit") & in_loss
        h.append(data["h"][keep])
        offsets.append(data["log_s"][keep])
        labels.append(y[keep])
        items.append(data["item"][keep])
    return np.concatenate(h), np.concatenate(offsets), np.concatenate(labels), np.concatenate(items), counts


def bf16_row(w):
    import numpy as np
    import torch

    return torch.as_tensor(np.asarray(w, dtype=np.float32)).to(torch.bfloat16)


def optimizer_status(result):
    import numpy as np

    return dict(converged=bool(result.success), iterations=int(result.nit), evaluations=int(result.nfev),
                status=int(result.status), message=str(result.message), gradient_inf_norm=float(np.abs(result.jac).max()))


def require_converged(result, report, out):
    if not result.success:
        save_json(out / "report.json", dict(report, converged=False, failure=optimizer_status(result)))
        raise RuntimeError(f"L-BFGS did not converge after {result.nit} iterations: {result.message}")


def fit(run, base, *, h0b=False, loss="balanced", max_iter=120):
    import numpy as np
    from scipy.optimize import minimize

    h, log_s, y, items, reply_counts = fit_arrays(run, base, h0b=h0b)
    anchor = bt_row(base).astype(np.float64)
    fold = item_splits(items)
    val = np.array([fold[i] == "heldout" for i in items])
    h_train, h_val = h[~val].astype(np.float32), h[val].astype(np.float32)
    train_y, val_y = y[~val], y[val]
    train_s, val_s = log_s[~val], log_s[val]
    train_weights, val_weights = (class_weights(z, h_train.dtype, loss) for z in (train_y, val_y))
    out = (run / "h0b" if h0b else run) / "fit"
    out.mkdir(parents=True, exist_ok=True)
    validation = []
    report = dict(loss=loss, max_iter=max_iter, validation=validation, n_fit=len(y), n_validation=int(val.sum()),
                  n_fit_items=len(fold), n_validation_items=sum(v == "heldout" for v in fold.values()),
                  fit_class_counts=np.bincount(y).tolist(), validation_class_counts=np.bincount(val_y).tolist(),
                  features=read_json(run / "feats/complete.json"))
    if h0b:
        report["fit_reply_class_counts"] = reply_counts
        print(json.dumps({k: report[k] for k in ("fit_class_counts", "fit_reply_class_counts")}), flush=True)

    def solve(x, offset, target, weights, l2, start, scale):
        if h0b:
            target = target.astype(x.dtype)  # Keep both matrix-vector products in BLAS float32.

            def objective(v):
                loss_value, gradient = offset_logistic(anchor + scale * v, x, offset, target, weights, anchor, l2)
                return loss_value, scale * gradient

            result = minimize(objective, (start - anchor) / scale, jac=True, method="L-BFGS-B",
                              options=dict(maxiter=max_iter, maxfun=max_iter * 10, ftol=1e-9, gtol=1e-6))
            result.x = anchor + scale * result.x
        else:
            result = minimize(offset_logistic, start, (x, offset, target, weights, anchor, l2),
                              jac=True, method="L-BFGS-B", options=dict(maxiter=max_iter, ftol=1e-8, gtol=1e-6))
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all() or not np.isfinite(result.jac).all():
            raise RuntimeError(f"L-BFGS failed: {result.message}")
        return result

    # Rescale poorly conditioned dimensions without changing the model or the L2 penalty in weight space.
    scale = 1 / np.maximum(.25, np.sqrt(np.einsum("ij,ij->j", h_train, h_train, dtype=np.float64) / len(h_train))) if h0b else None
    start = anchor
    metric = f"{loss}_bce"
    for l2 in reversed(L2_GRID) if h0b else L2_GRID:
        result = solve(h_train, train_s, train_y, train_weights, l2, start, scale)
        if h0b:
            require_converged(result, dict(report, failed_l2=l2), out)
            start = result.x
        elif result.status not in (0, 1):
            raise RuntimeError(f"L-BFGS failed: {result.message}")
        w_val = bf16_row(result.x).float().numpy()
        val_bce, _ = offset_logistic(w_val, h_val, val_s, val_y.astype(h_val.dtype) if h0b else val_y,
                                     val_weights, anchor, 0)
        stats = dict(l2=l2, **{metric: val_bce}, **optimizer_status(result))
        validation.append(stats)
        print(json.dumps(stats), flush=True)
    l2 = min(validation, key=lambda row: row[metric])["l2"]
    del h_train, h_val
    x = h.astype(np.float32)
    del h
    result = solve(x, log_s, y, class_weights(y, x.dtype, loss), l2, anchor, scale)
    if h0b:
        require_converged(result, dict(report, l2=l2, failed_phase="refit"), out)
    elif result.status not in (0, 1):
        raise RuntimeError(f"L-BFGS failed: {result.message}")
    w = result.x.astype(np.float32)
    w_checkpoint = bf16_row(w).float().numpy()
    tmp = out / "w.npy.tmp"
    with tmp.open("wb") as f:
        np.save(f, w)
    tmp.replace(out / "w.npy")
    report.update(l2=l2, selection=f"BF16-row {loss} BCE on a 20% validation fold within fit items",
                  fit_objective=float(result.fun), **optimizer_status(result),
                  bt_row_norm=float(np.linalg.norm(anchor)), row_norm=float(np.linalg.norm(w_checkpoint)),
                  row_delta_norm=float(np.linalg.norm(w_checkpoint - anchor)), w_sha256=sha256(out / "w.npy"))
    save_json(out / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)


def gate_metrics(data, p):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    silence, pol, typ = (data[k] for k in ("silence", "policy", "type"))
    wake = data["at_wake"] & data["before_first_open"]
    short = wake & (silence >= RATE // 2) & (silence < 2 * RATE) & np.isin(pol, ("R", "N"))
    bt = data["p_bt"]

    def auc(mask):
        r = pol[mask] == "R"
        return dict(n_r=int(r.sum()), n_n=int((~r).sum()),
                    h0=float(roc_auc_score(r, p[mask])) if r.any() and not r.all() else None,
                    bt=float(roc_auc_score(r, bt[mask])) if r.any() and not r.all() else None)

    def means(mask):
        if not mask.any():
            return dict(n=0, h0=None, bt=None, delta=None)
        a, b = (float(x[mask].mean(dtype=np.float64)) for x in (p, bt))
        return dict(n=int(mask.sum()), h0=a, bt=b, delta=a - b)

    discrimination = auc(short)
    discrimination["by_silence_s"] = {f"{start / RATE:g}-{(start + RATE // 2) / RATE:g}":
        auc(short & (silence >= start) & (silence < start + RATE // 2))
        for start in range(RATE // 2, 2 * RATE, RATE // 2)}
    n_wake = means(wake & (pol == "N"))
    post_wake = means(wake & (pol == "R") & (data["phase"] == "post_R") & (silence >= RATE)
                      & (silence < 2 * RATE))
    pre_thought = means((typ == "mid_thought") & (data["phase"] == "pre_R"))
    reply = typ == "reply_segment"
    y = data["label"][reply] == 1
    reply_report = dict(n=len(y), n_r=int(y.sum()), threshold=.5, **{
        name: float(((score[reply] >= .5) == y).mean()) if len(y) else None for name, score in (("h0", p), ("bt", bt))})

    return dict(
        short_silence_auc=dict(discrimination, passed=discrimination["h0"] is not None
                               and discrimination["h0"] >= .95, minimum=.95),
        wake_hazard=dict(n_wake=n_wake, post_r_wake_1_to_2_s=post_wake, n_maximum=.0187, post_r_minimum=.7,
                         passed=bool(n_wake["n"] and post_wake["n"]
                                     and n_wake["h0"] <= .0187 and post_wake["h0"] >= .7)),
        pre_r_thought_hazard=dict(pre_thought, passed=bool(pre_thought["n"] and pre_thought["h0"] <= pre_thought["bt"])),
        off_label=dict(inside_reply=means(typ == "inside_reply"), after_reply_end=means(typ == "after_reply_end"),
                       reply_segment_accuracy=reply_report))


def evaluated_row(run, base, *, h0b=False):
    import numpy as np

    fit_dir = (run / "h0b" if h0b else run) / "fit"
    path = fit_dir / "w.npy"
    report = read_json(fit_dir / "report.json")
    digest = sha256(path)
    if (digest != report.get("w_sha256") or report["features"] != read_json(run / "feats/complete.json")
            or (h0b and report["converged"] is not True)):
        raise ValueError("Fit report does not match the saved row and features")
    w = np.load(path, allow_pickle=False)
    anchor = bt_row(base)
    if w.shape != anchor.shape or not np.isfinite(w).all() or not bf16_row(w).isfinite().all():
        raise ValueError("Invalid fitted row")
    return w, digest, array_digest(anchor)


def gates(run, base):
    import numpy as np
    from scipy.special import expit

    w, digest, anchor = evaluated_row(run, base)
    w = bf16_row(w).float().numpy()
    tags = defaultdict(list)
    prediction = []
    for data in feature_batches(run, base):
        keep = data["split"] == "heldout"
        for k in ("silence", "policy", "type", "at_wake", "before_first_open", "phase", "label", "p_bt"):
            tags[k].append(data[k][keep])
        prediction.append(expit(data["h"][keep].astype(np.float32) @ w - data["log_s"][keep]))
    p = np.concatenate(prediction)
    report = gate_metrics({k: np.concatenate(v) for k, v in tags.items()}, p)
    passed = all(report[name]["passed"] for name in REQUIRED_GATES)
    report.update(passed=passed, heldout_positions=len(p), w_sha256=digest, bt_row_sha256=anchor)
    save_json(run / "gates.json", report)
    for name in REQUIRED_GATES:
        print(f'{"PASS" if report[name]["passed"] else "FAIL"} {name}')
    print(f"REPORT off_label {json.dumps(report['off_label'])}")
    return passed


def checkpoint_tensor_file(base, tensor):
    index = base / "model.safetensors.index.json"
    name = read_json(index)["weight_map"][tensor] if index.is_file() else "model.safetensors"
    if Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError(f"Unexpected checkpoint shard name {name}")
    return base / name


def row_location(path):
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    tensor = header[HEAD]
    rows, width = tensor["shape"]
    start, stop = tensor["data_offsets"]
    if tensor["dtype"] != "BF16" or R_ID >= rows or stop - start != rows * width * 2:
        raise ValueError("Invalid BF16 lm_head tensor layout")
    return 8 + size + start + R_ID * width * 2, width * 2


def verify_checkpoint_bytes(base, dest, patched, offset, row):
    """Compare every byte of every safetensors shard except the designated row."""
    for original in sorted(base.glob("*.safetensors")):
        copy = dest / original.name
        with original.open("rb") as a, copy.open("rb") as b:
            size = original.stat().st_size
            if copy.stat().st_size != size:
                raise ValueError(f"{copy}: shard length changed")
            for start in range(0, size, 8 << 20):
                before, after = a.read(8 << 20), b.read(8 << 20)
                if original == patched:
                    lo, hi = max(0, offset - start), min(len(after), offset + len(row) - start)
                    if lo < hi:
                        row_start = start + lo - offset
                        expected = row[row_start:row_start + hi - lo]
                        if after[lo:hi] != expected:
                            raise ValueError(f"{copy}: wrong BF16 row")
                        before = before[:lo] + expected + before[hi:]
                if before != after:
                    raise ValueError(f"{copy}: unrelated bytes changed at chunk offset {start}")


def write_checkpoint(base, dest, w, gate_report, w_digest):
    if (gate_report.get("passed") is not True or gate_report.get("w_sha256") != w_digest
            or gate_report.get("bt_row_sha256") != array_digest(bt_row(base))
            or any(gate_report.get(name, {}).get("passed") is not True for name in REQUIRED_GATES)):
        raise ValueError("Matching PASS results for all three offline gates are required")
    publish_checkpoint(base, dest, w, w_digest)


def publish_checkpoint(base, dest, w, w_digest, *, metadata=None):
    import torch

    if dest.exists():
        raise FileExistsError(f"Checkpoint already exists: {dest}")
    if not (base / "DONE").is_file():
        raise ValueError("BT checkpoint has no DONE marker")
    config = read_json(base / "config.json")
    if config.get("model_type") != "qwen3" or config.get("tie_word_embeddings") is not True:
        raise ValueError("Expected the tied BT Qwen3 configuration")
    patched = checkpoint_tensor_file(base, HEAD)
    offset, length = row_location(patched)
    quantized = bf16_row(w)
    row = quantized.view(torch.int16).numpy().tobytes()
    if tuple(quantized.shape) != (length // 2,) or not quantized.isfinite().all():
        raise ValueError("Invalid BF16 head row")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="write_", dir=dest.parent) as temp:
        stage = Path(temp) / "final"
        shutil.copytree(base, stage, ignore=shutil.ignore_patterns("DONE"))
        config["tie_word_embeddings"] = False
        save_json(stage / "config.json", config)
        with (stage / patched.name).open("r+b") as f:
            f.seek(offset)
            f.write(row)
        verify_checkpoint_bytes(base, stage, patched, offset, row)
        done = dict(w_sha256=w_digest, head_row_sha256=array_digest(quantized.view(torch.int16).numpy()))
        if metadata is not None:
            save_json(stage / "decision_head.json", metadata)
            done.update(metadata)
        save_json(stage / "DONE", done)
        stage.rename(dest)


def loaded_vllm_rows(model):
    import torch

    head, embed = model.lm_head.weight, model.model.embed_tokens.weight
    if model.config.tie_word_embeddings or head.data_ptr() == embed.data_ptr():
        raise ValueError("vLLM tied the head and input embeddings")
    return [x[R_ID].detach().cpu().contiguous().view(torch.int16).numpy().tobytes() for x in (head, embed)]


def vllm_smoke(run):
    import torch
    from safetensors import safe_open
    from vllm import LLM, SamplingParams

    dest = run / "bt_h0/final"
    done = read_json(dest / "DONE")
    llm = load_vllm(LLM, model=str(dest), dtype="bfloat16", tensor_parallel_size=1, gpu_memory_utilization=.5,
              enforce_eager=True, max_model_len=128, disable_log_stats=True)
    actual, = llm.apply_model(loaded_vllm_rows)
    expected = []
    for name in (HEAD, EMBED):
        with safe_open(checkpoint_tensor_file(dest, name), framework="pt", device="cpu") as f:
            expected.append(f.get_slice(name)[R_ID].view(torch.int16).numpy().tobytes())
    if actual != expected:
        raise ValueError("vLLM did not load the distinct checkpoint rows byte-for-byte")
    output, = llm.generate(["Hello"], SamplingParams(temperature=0, max_tokens=1, ignore_eos=True), use_tqdm=False)
    if len(output.outputs[0].token_ids) != 1:
        raise ValueError("vLLM failed one-token generation")
    save_json(run / "vllm_load.json", dict(passed=True, checkpoint=done, token=output.outputs[0].token_ids[0]))
    print("PASS vLLM untied Qwen3 load and one-token generation", flush=True)


def own_n_wake(path, out):
    from analysis.exp02.rl_eot_calibration import rows

    total, top_total, count = 0.0, 0.0, 0
    for row in rows(path):
        for _, p, kind, _, pos, _, in_top in row["steps"]:
            if kind == "N" and pos == "wake":
                total += p
                top_total += p * in_top
                count += 1
    mean = total / count if count else None
    report = dict(n=count, mean_p=mean, top20_mean_p=top_total / count if count else None,
                  maximum=.0187, passed=bool(count and mean <= .0187))
    save_json(out, report)
    print(f'{"PASS" if report["passed"] else "FAIL"} N-wake hazard {json.dumps(report)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "extract", "fit", "gates", "trace-prepare", "trace-extract",
                                         "gates2", "write", "vllm-smoke", "own-n-wake"))
    parser.add_argument("--export-rows", type=int, default=6000)
    parser.add_argument("--shard-rows", type=int)
    parser.add_argument("--max-shards", type=int, default=0, help="cap new extraction shards in this invocation")
    parser.add_argument("--variant", choices=("h0", "h0b"), help="fit or write variant")
    parser.add_argument("--loss", choices=("balanced", "natural"), help="fit loss (default: balanced)")
    parser.add_argument("--max-iter", type=int, help="H0b L-BFGS iteration limit (default and minimum: 2000)")
    parser.add_argument("--row", choices=("bt", "h0b"), help="query a gates2 operating point")
    parser.add_argument("--bias", type=float, help="query a gates2 point or select the checkpoint's RT_R_BIAS")
    args = parser.parse_args()
    storage = Path(rtpaths.root())
    run = storage / "runs/timing/b33"
    base = storage / "runs/timing/b30/sft_bt_s0/final"
    if args.export_rows < 1 or (args.shard_rows is not None and args.shard_rows < 1) or args.max_shards < 0:
        parser.error("Row counts must be positive and the shard cap must be nonnegative")
    if args.bias is not None and not math.isfinite(args.bias):
        parser.error("--bias must be finite")
    if args.row is not None and args.phase not in ("gates2", "write"):
        parser.error("--row applies to gates2 or write")
    if args.bias is not None and args.phase not in ("gates2", "write"):
        parser.error("--bias applies to gates2 or write")
    if (args.loss is not None or args.max_iter is not None) and args.phase != "fit":
        parser.error("--loss and --max-iter apply to fit")
    if args.variant is not None and args.phase not in ("fit", "write"):
        parser.error("--variant applies to fit or write")
    if args.phase in ("trace-prepare", "trace-extract", "gates2", "write"):
        from analysis.exp02 import decision_head_trace

    if args.phase == "collect":
        collect(storage, run, base, args.export_rows)
    elif args.phase == "extract":
        extract(run, base, args.shard_rows or 900, args.max_shards)
    elif args.phase == "fit":
        modern = args.loss == "natural" or args.max_iter is not None
        h0b = args.variant == "h0b" or modern
        if args.variant == "h0" and modern:
            parser.error("H0 reproduction uses default balanced loss and 120 iterations")
        if args.max_iter is not None and args.max_iter < 2000:
            parser.error("--max-iter must be at least 2000")
        fit(run, base, h0b=h0b, loss=args.loss or "balanced",
            max_iter=(args.max_iter or 2000) if h0b else 120)
    elif args.phase == "gates":
        if not gates(run, base):
            raise SystemExit(1)
    elif args.phase == "write":
        if args.variant == "h0b" or args.row == "h0b" or args.bias is not None:
            if args.row == "bt" or args.variant == "h0" or args.bias is None:
                parser.error("H0b write requires --bias and the H0b row")
            decision_head_trace.write_h0b(run, base, args.bias)
        else:
            if args.row is not None:
                parser.error("BT is already published")
            w, digest, _ = evaluated_row(run, base)
            write_checkpoint(base, run / "bt_h0/final", w, read_json(run / "gates.json"), digest)
    elif args.phase == "trace-prepare":
        decision_head_trace.trace_prepare(storage, run, base)
    elif args.phase == "trace-extract":
        decision_head_trace.trace_extract(run, base, args.shard_rows or 60, args.max_shards)
    elif args.phase == "gates2":
        if (args.row is None) != (args.bias is None):
            parser.error("Give both --row and --bias to query an operating point")
        if not decision_head_trace.gates2(run, base, args.row, args.bias):
            raise SystemExit(1)
    elif args.phase == "vllm-smoke":
        vllm_smoke(run)
    elif args.phase == "own-n-wake":
        own_n_wake(run / "hazard/own_H0.jsonl", run / "hazard/n_wake.json")


if __name__ == "__main__":
    main()
