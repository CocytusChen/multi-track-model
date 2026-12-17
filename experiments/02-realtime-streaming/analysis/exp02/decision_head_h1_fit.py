"""CPU training and scoring for B34 H1."""

from collections import Counter, defaultdict
import math
import random

import numpy as np
import torch
from torch.nn import functional as F

from analysis.exp02 import decision_head as h0, decision_head_trace as b33
from analysis.exp02.decision_head_h1 import ARMS, OVERDUE, POSITION_TYPES, PROBE, RATE, SURVIVE, WINDOW
from rtstream.decision_head_h1 import CausalDecisionHead, DecisionMLP, load_head

BATCH_EPISODES = 32
GATE_KEYS = ("item", "policy", "clock", "t_open", "mid_sentence", "r_start", "at_wake", "before_post_r_open",
             "before_first_open", "silence", "gate_step", "immediate_after_reply", "p_bt", "is_opening",
             "end", "target")


def survival_loss(logits, targets, windows, episodes):
    """Mean negative episode log likelihood. Windows are padded rows of step indices with -1 sentinels."""
    loss = F.softplus(logits[targets == SURVIVE]).sum() + F.softplus(-logits[targets == OVERDUE]).sum()
    if windows.numel():
        window_logits = logits[windows.clamp_min(0)].masked_fill(windows < 0, -torch.inf)
        log_survival = F.logsigmoid(-window_logits)
        before = F.pad(log_survival.cumsum(dim=1)[:, :-1], (1, 0))
        log_events = F.logsigmoid(window_logits) + before
        loss = loss - log_events.logsumexp(dim=1).sum()
    return loss / episodes


def window_indices(window_ids):
    groups = defaultdict(list)
    for i in np.flatnonzero(window_ids >= 0):
        groups[window_ids[i]].append(i)
    result = np.full((len(groups), max(map(len, groups.values()), default=0)), -1, dtype=np.int64)
    for row, indices in zip(result, groups.values(), strict=True):
        row[:len(indices)] = indices
    return torch.from_numpy(result)


def timing_features(data):
    elapsed = np.column_stack([data[k] for k in ("silence", "segment_elapsed", "r_elapsed")]).astype(np.float32)
    # Preserve the -1 sentinel separately from zero seconds.
    elapsed = np.where(elapsed < 0, -1.0, np.log1p(np.maximum(elapsed, 0) / RATE))
    kind = np.eye(len(POSITION_TYPES), dtype=np.float32)[data["position_type"]]
    return np.column_stack((elapsed, data["prefix_mid_sentence"].astype(np.float32), kind))


def feature_manifest(run, base):
    root = run / "feats"
    job = h0.read_json(root / "complete.json")
    if (job != h0.read_json(root / "manifest.json") or job["bt_row_sha256"] != h0.array_digest(h0.bt_row(base))
            or job["manifest_sha256"] != h0.read_json(run / "collect.json")["manifest_sha256"]):
        raise ValueError("Features do not match the H1 collection and BT")
    return job


def feature_paths(run, job):
    return [run / "feats" / f"{shard:03d}.npz" for shard in range(job["shards"])]


def spans(item, source, episode):
    if not len(item):
        return []
    starts = np.flatnonzero(np.r_[True, (item[1:] != item[:-1]) | (source[1:] != source[:-1])
                                  | (episode[1:] != episode[:-1]), True])
    return [slice(a, b) for a, b in zip(starts[:-1], starts[1:])]


def sub_batches(data, fit_side, rng):
    split, item = data["split"], data["item"]
    keep = (split == "fit") & (data["target"] != PROBE)
    selected = np.flatnonzero(keep)
    item, source, episode = item[keep], data["source"][keep], data["episode"][keep]
    groups = defaultdict(list)
    for span in spans(item, source, episode):
        groups[fit_side[item[span.start]]].append(selected[span])
    for name in ("fit", "heldout"):
        rng.shuffle(groups[name])
        for batch in h0.chunks(groups[name], BATCH_EPISODES):
            yield name, batch


def episode_logits(head, x, clocks, lengths, arm):
    if arm != "causal":
        return head(x)
    return torch.cat([head(seq, times) for seq, times in zip(x.split(lengths), clocks.split(lengths), strict=True)])


def fit_epoch(head, arm, optimizer, paths, fit_side, rng):
    scores, counts = defaultdict(float), Counter()
    rng.shuffle(paths)
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            data = {key: shard[key] for key in ("split", "item", "source", "episode", "target", "window", "clock")}
            hidden = shard["h"]
            extra = timing_features(shard) if arm != "hidden" else None
        for split, batch in sub_batches(data, fit_side, rng):
            keep = np.concatenate(batch)
            x = hidden[keep].astype(np.float32)
            if extra is not None:
                x = np.concatenate((x, extra[keep]), axis=1)
            # Window ordinals are trace-local. Give each episode its own IDs in this batch.
            window_ids = data["window"][keep].copy()
            offset = 0
            next_id = 0
            for episode in batch:
                local = window_ids[offset:offset + len(episode)]
                mask = local >= 0
                ids, inverse = np.unique(local[mask], return_inverse=True)
                local[mask] = next_id + inverse
                next_id += len(ids)
                offset += len(episode)
            training = split == "fit"
            head.train(training)
            with torch.set_grad_enabled(training):
                z = episode_logits(head, torch.from_numpy(x), torch.from_numpy(data["clock"][keep]),
                                   list(map(len, batch)), arm)
                numerator = survival_loss(z, torch.from_numpy(data["target"][keep]), window_indices(window_ids), 1)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    (numerator / BATCH_EPISODES).backward()
                    optimizer.step()
            scores[split] += numerator.item()
            counts[split] += len(batch)
    if not all(counts[k] for k in ("fit", "heldout")):
        raise ValueError("Both fit-side folds must contain decision episodes")
    return {k: scores[k] / counts[k] for k in counts}, dict(counts)


def fit(args):
    torch.set_num_threads(args.threads)
    if args.epochs < 1 or args.patience < 1:
        raise ValueError("Epochs and patience must be positive")
    job = feature_manifest(args.run, args.base)
    paths = feature_paths(args.run, job)
    fit_items = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            fit_items.update(np.unique(data["item"][data["split"] == "fit"]))
    fit_side = h0.item_splits(fit_items)
    if args.arm == "causal":
        report = h0.read_json(args.run / "gates.json")
        if report["features"] != job or any(
                report["arms"][arm]["rollout"]["passed"] or
                report["arms"][arm]["head_sha256"] != h0.sha256(args.run / "fit" / arm / "head.pt")
                for arm in ARMS):
            raise ValueError("The causal arm requires both fitted MLPs to miss the matching rollout gates")
    with np.load(paths[0], allow_pickle=False) as data:
        hidden_width = data["h"].shape[1]
    for arm in (args.arm,) if args.arm else ARMS:
        torch.manual_seed(0)
        rng = random.Random(0)
        inputs = hidden_width + (0 if arm == "hidden" else 4 + len(POSITION_TYPES))
        head = (CausalDecisionHead if arm == "causal" else DecisionMLP)(inputs)
        optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
        out = args.run / "fit" / arm
        out.mkdir(parents=True, exist_ok=True)
        history = []
        best, best_epoch = math.inf, 0
        for epoch in range(1, args.epochs + 1):
            values, episodes = fit_epoch(head, arm, optimizer, paths.copy(), fit_side, rng)
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError(f"{arm}: nonfinite episode loss")
            history.append(dict(epoch=epoch, train=values["fit"], validation=values["heldout"]))
            print(arm, history[-1], flush=True)
            if values["heldout"] < best:
                best, best_epoch = values["heldout"], epoch
                tmp = out / "head.pt.tmp"
                torch.save(dict(arm=arm, inputs=inputs, state_dict=head.state_dict(), features=job,
                                epoch=epoch, validation_loss=best), tmp)
                tmp.replace(out / "head.pt")
            if epoch - best_epoch >= args.patience:
                break
        h0.save_json(out / "report.json", dict(arm=arm, features=job, history=history, best_epoch=best_epoch,
                    validation_loss=best, early_stopped=epoch < args.epochs, episodes=episodes,
                    validation_items=sorted(i for i, fold in fit_side.items() if fold == "heldout")))


def gate_metrics(data, p, items, *, query=None):
    from sklearn.metrics import roc_auc_score
    is_decision = data["target"] != PROBE
    dense = data["gate_step"] & is_decision
    metrics = b33.trace_metrics({k: data[k][dense] for k in GATE_KEYS}, p[dense], items)
    state, silence = data["policy"], data["silence"]
    short = (data["at_wake"] & data["before_first_open"] & (silence >= RATE // 2)
             & (silence < 2 * RATE) & np.isin(state, ("R", "N")))
    if query is not None:
        short &= query
    r = state[short] == "R"
    after = data["immediate_after_reply"]

    def mean(values, mask):
        return float(values[mask].mean(dtype=np.float64)) if mask.any() else None

    actual_after, bt_after = mean(p, after), mean(data["p_bt"], after)
    metrics.update(auc=float(roc_auc_score(r, p[short])) if r.any() and not r.all() else None,
                   auc_n_r=int(r.sum()), auc_n_n=int((~r).sum()), after_reply_end=actual_after,
                   after_reply_end_bt=bt_after, after_reply_end_n=int(after.sum()),
                   after_reply_end_ratio=actual_after / bt_after if bt_after else None)

    deadline = data["r_start"] + 3 * RATE // 2
    from_r = (data["r_start"] >= 0) & is_decision
    # Compare every observed opportunity through the deadline, including an observed
    # opening step. Teacher forcing cannot supply the continuation after such an opening.
    r_items = np.unique(data["item"][from_r])
    eligible = from_r & (data["clock"] >= data["r_start"]) & (data["clock"] <= deadline)
    eligible &= data["before_post_r_open"] & (state == "R")
    with np.errstate(divide="ignore"):
        log_survival = np.log1p(-p[eligible].astype(np.float64))
    by_item = np.searchsorted(r_items, data["item"][eligible])
    products = np.exp(np.bincount(by_item, weights=log_survival, minlength=len(r_items)))
    observed_open = eligible & data["is_opening"]
    observed_deadline = from_r & (data["end"] >= deadline)
    metrics.update(too_late=float(100 * products.mean()) if len(products) else None,
                   too_late_n=int(len(r_items)), too_late_opened_by_deadline=int(observed_open.sum()),
                   too_late_trace_end_before_deadline=int(len(r_items) - len(np.unique(data["item"][observed_deadline]))))
    flags = b33.gate_flags(metrics)
    return dict(metrics=metrics, gates=flags, passed=all(flags.values()))


def predict(head, arm, shard, keep):
    from scipy.special import expit
    hidden = shard["h"][keep].astype(np.float32)
    x = torch.from_numpy(hidden if arm == "hidden" else np.concatenate((hidden, timing_features(shard)[keep]), axis=1))
    clocks = torch.from_numpy(shard["clock"][keep])
    episode = shard["episode"][keep]
    lengths = [s.stop - s.start for s in spans(shard["item"][keep], shard["source"][keep], episode)]
    with torch.inference_mode():
        return expit(episode_logits(head, x, clocks, lengths, arm).numpy().astype(np.float64))


def gates(args):
    torch.set_num_threads(args.threads)
    job = feature_manifest(args.run, args.base)
    heads, result = {}, {}
    candidates = (args.arm,) if args.arm else (*ARMS, "causal")
    for arm in candidates:
        path = args.run / "fit" / arm / "head.pt"
        if not path.exists() and arm == "causal" and not args.arm:
            continue
        head, saved = load_head(path)
        if saved["features"] != job or saved["arm"] != arm:
            raise ValueError(f"Stale {arm} head")
        heads[arm] = head
        result[arm] = {"head_sha256": h0.sha256(path), "validation_loss": saved["validation_loss"]}
    tags, scores = defaultdict(list), defaultdict(list)
    for path in feature_paths(args.run, job):
        with np.load(path, allow_pickle=False) as data:
            keep = data["split"] == "heldout"
            for key in (*GATE_KEYS, "source"):
                tags[key].append(data[key][keep])
            for arm, head in heads.items():
                scores[arm].append(predict(head, arm, data, keep))
    tags = {k: np.concatenate(v) for k, v in tags.items()}
    for arm, parts in scores.items():
        p = np.concatenate(parts)
        for source, items in h0.read_json(args.run / "collect.json")["heldout_items"].items():
            mask = tags["source"] == source
            data = {k: v[mask] for k, v in tags.items()}
            if set(data["item"]) - set(items):
                raise ValueError(f"Unexpected held-out {source} trace")
            result[arm][source] = gate_metrics(data, p[mask], items)
    prior = args.run / "gates.json"
    if args.arm and prior.exists():
        previous = h0.read_json(prior)
        if previous["features"] == job:
            result = dict(previous["arms"], **result)
    report = dict(features=job, arms=result)
    h0.save_json(prior, report)
    names = ("too_early", "mid", "post_r_wake", "auc", "after_reply_end_ratio", "too_late")
    lines = ["| Arm | Metric | Held-out BT rollouts | Held-out teacher traces |",
             "|---|---|---:|---:|"]
    for arm, row in result.items():
        for name in names:
            vals = [row.get(src, {}).get("metrics", {}).get(name) for src in ("rollout", "export")]
            cells = " | ".join("—" if val is None else f"{val:.6g}" for val in vals)
            lines.append(f"| {arm} | {name} | {cells} |")
        lines.append(f"| {arm} | All gates | " + " | ".join(
            ("PASS" if row[src]["passed"] else "FAIL") if src in row else "—" for src in ("rollout", "export")) + " |")
    table = "\n".join(lines) + "\n"
    (args.run / "gates.md").write_text(table)
    print(table, end="", flush=True)


def smoke(args):
    from rtstream.vllm_decision_head_h1 import smoke as run_smoke

    run_smoke(args.run, args.base, feature_manifest(args.run, args.base))
