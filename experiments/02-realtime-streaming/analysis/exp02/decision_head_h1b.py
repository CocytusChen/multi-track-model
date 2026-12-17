"""Fit H1b on the B34 episodes and score the corrected eval hazard gates.

For episode e, S contains survival steps. Each reached event window W is
a set of eligible opening steps. If an episode has overdue R steps, merge
all of them and the in-window steps of their R candidates into one W.
Check-in and other in-window opportunities retain their own windows.
With h_t = sigmoid(z_t), the episode negative log likelihood is

    -sum_{t in S} log(1-h_t)
    -sum_W log(sum_{t in W} h_t prod_{s in W, s<t}(1-h_s)).

The inner sum is 1 - prod_{t in W}(1-h_t): one first opening anywhere in
the window, including overdue steps if reached. Average the loss equally
over nonempty episodes. The default `count` mode first divides each episode
by |S| + number of nonempty windows. The `none` mode uses the episode sum.

The capped overdue variant keeps the original R windows. For overdue
decisions O in (R + 1.5 s, R + 2.5 s], add -a sum_{t in O} log(h_t),
where a = min(1, number of reached R windows / |O|) when O is nonempty.
"""

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.exp02 import decision_head as h0, decision_head_h1_fit as h1_fit, decision_head_trace as b33
from analysis.exp02 import decision_head_h1b_tags as tags, timing_eval as ev
from analysis.exp02.decision_head_h1 import OVERDUE, POSITION_TYPES, PROBE, RATE, SURVIVE, WINDOW, query_points
from rtstream.decision_head_h1 import DecisionMLP, load_head

ARMS = ("linear-hidden", "mlp-hidden", "linear-causal-timing", "mlp-causal-timing", "oracle-timing")
CAP_ARMS = ("oracle-timing", "linear-hidden", "mlp-hidden", "mlp-causal-timing")
CAUSAL_FIELDS = ("silence", "segment_elapsed", "position_type", "prefix_mid_sentence")
TRAIN_FIELDS = ("source", "item", "split", "episode", "target", "window", "clock", "r_elapsed")
BATCH_SIZE = 32


class OffsetLinear(nn.Module):
    """The H0b parametrization with a learned intercept and optional timing coefficients."""

    def __init__(self, row, inputs):
        super().__init__()
        self.linear = nn.Linear(inputs, 1, dtype=torch.float32)
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.weight[0, :len(row)] = torch.as_tensor(row, dtype=torch.float32)
            self.linear.bias.zero_()

    def forward(self, x, log_s):
        return self.linear(x).squeeze(-1) - log_s


def causal_features(data):
    silence, segment, position, mid = (data[key] for key in CAUSAL_FIELDS)
    elapsed = np.column_stack((silence, segment)).astype(np.float32)
    elapsed = np.where(elapsed < 0, -1.0, np.log1p(np.maximum(elapsed, 0) / RATE))
    kind = np.eye(len(POSITION_TYPES), dtype=np.float32)[position]
    return np.column_stack((elapsed, mid.astype(np.float32), kind))


def arm_features(data, arm):
    if arm == "oracle-timing":
        return h1_fit.timing_features(data)
    if "causal-timing" in arm:
        return causal_features(data)
    return None


def validate_targets(target, window, r_elapsed):
    if not np.all(np.isin(target, (SURVIVE, WINDOW, OVERDUE, PROBE))):
        raise ValueError("Unknown B34 target")
    if np.any((target == WINDOW) != (window >= 0)) or np.any((target == OVERDUE) & (r_elapsed <= 3 * RATE // 2)):
        raise ValueError("Inconsistent B34 event-window tags")


def target_windows(target, window, clock, r_elapsed):
    """Regroup one episode's stored targets, retaining the positive positions."""
    validate_targets(target, window, r_elapsed)
    real = target != PROBE
    overdue = target == OVERDUE
    windows = window.copy()
    if overdue.any():
        start = clock - r_elapsed
        extended = overdue | ((target == WINDOW) & (r_elapsed >= 0) & np.isin(start, start[overdue]))
        windows[extended] = max(int(windows.max()) + 1, 0)
    return real & (windows < 0), [np.flatnonzero(windows == w) for w in np.unique(windows[windows >= 0])]


def capped_targets(target, window, r_elapsed):
    # B36 tags check-in steps with r_elapsed = -1. Their 10–12 s cutoff is
    # applied by listening_positions. Keep the two event budgets independent.
    checkin = (target == OVERDUE) & (r_elapsed == -1)
    validate_targets(np.where(checkin, SURVIVE, target), window, r_elapsed)
    windows = [np.flatnonzero(window == w) for w in np.unique(window[window >= 0])]
    overdue = np.flatnonzero((target == OVERDUE) & ~checkin & (r_elapsed <= 5 * RATE // 2))
    r_events = len(np.unique(window[(target == WINDOW) & (r_elapsed >= 0)]))
    weight = min(1.0, r_events / len(overdue)) if len(overdue) else 0.0
    if checkin.any():
        extra = np.flatnonzero(checkin)
        reached = len(np.unique(window[(target == WINDOW) & (r_elapsed == -1)]))
        weight = np.repeat([weight, min(1., reached / len(extra))], [len(overdue), len(extra)])
        overdue = np.concatenate((overdue, extra))
    return target == SURVIVE, windows, overdue, weight


def normalized_loss(logits, survive, survival_episode, windows, window_episode, factors, *,
                    episode_norm="count", overdue=None):
    """Return one NLL per episode, optionally divided by the likelihood factor count."""
    losses = torch.zeros_like(factors)
    losses = losses.index_add(0, survival_episode, F.softplus(logits[survive]))
    if windows.numel():
        z = logits[windows.clamp_min(0)].masked_fill(windows < 0, -torch.inf)
        before = F.pad(F.logsigmoid(-z).cumsum(dim=1)[:, :-1], (1, 0))
        events = (F.logsigmoid(z) + before).logsumexp(dim=1)
        losses = losses.index_add(0, window_episode, -events)
    if overdue is not None:
        positions, episodes, weights = overdue
        losses = losses.index_add(0, episodes, weights * F.softplus(-logits[positions]))
    return losses / factors if episode_norm == "count" else losses


@dataclass
class Episode:
    indices: np.ndarray
    survival: np.ndarray
    windows: list
    source: str
    overdue: np.ndarray | None = None
    overdue_weight: float | np.ndarray = 0.0


@dataclass
class Batch:
    keep: np.ndarray
    survival: torch.Tensor
    survival_episode: torch.Tensor
    windows: torch.Tensor
    window_episode: torch.Tensor
    factors: torch.Tensor
    overdue: tuple | None


def pack(episodes):
    start = 0
    survival, survival_episode, windows, window_episode, factors = [], [], [], [], []
    overdue, overdue_episode, overdue_weights = [], [], []
    for i, episode in enumerate(episodes):
        survival.append(start + episode.survival)
        survival_episode.extend([i] * len(episode.survival))
        windows.extend(start + w for w in episode.windows)
        window_episode.extend([i] * len(episode.windows))
        factors.append(len(episode.survival) + len(episode.windows))
        if np.any(episode.overdue_weight):
            overdue.extend(start + episode.overdue)
            overdue_episode.extend([i] * len(episode.overdue))
            overdue_weights.extend(np.broadcast_to(episode.overdue_weight, episode.overdue.shape))
        start += len(episode.indices)
    padded = np.full((len(windows), max(map(len, windows), default=0)), -1, dtype=np.int64)
    for row, steps in zip(padded, windows, strict=True):
        row[:len(steps)] = steps
    extra = (torch.tensor(overdue, dtype=torch.long), torch.tensor(overdue_episode, dtype=torch.long),
             torch.tensor(overdue_weights, dtype=torch.float32)) if overdue else None
    return Batch(np.concatenate([e.indices for e in episodes]), torch.from_numpy(np.concatenate(survival)),
                 torch.tensor(survival_episode, dtype=torch.long), torch.from_numpy(padded),
                 torch.tensor(window_episode, dtype=torch.long), torch.tensor(factors, dtype=torch.float32), extra)


def steps_for_shard(path, fit_side, overdue_loss="window", *, restricted=False):
    with np.load(path, allow_pickle=False) as shard:
        data = {key: shard[key] for key in TRAIN_FIELDS}
        eligible = data["target"] != PROBE
        if restricted:
            eligible &= query_points(shard["type"])
    keep = np.flatnonzero(eligible)
    groups = defaultdict(list)
    for span in h1_fit.spans(data["item"][keep], data["source"][keep], data["episode"][keep]):
        i = keep[span]
        item, source, split = (data[key][i[0]] for key in ("item", "source", "split"))
        split = "heldout" if split == "heldout" else fit_side[item]
        target, window, clock, elapsed = (data[key][i] for key in ("target", "window", "clock", "r_elapsed"))
        if overdue_loss == "cap":
            survives, windows, overdue, weight = capped_targets(target, window, elapsed)
            episode = Episode(i, np.flatnonzero(survives), windows, source, overdue, weight)
        else:
            survives, windows = target_windows(target, window, clock, elapsed)
            episode = Episode(i, np.flatnonzero(survives), windows, source)
        groups[split].append(episode)
    return groups


def h0b_row(timing, base):
    w, _, _ = h0.evaluated_row(timing / "b33", base, h0b=True)
    return h0.bf16_row(w).float().numpy()


def head_for(arm, row, inputs):
    return OffsetLinear(row, inputs) if arm.startswith("linear") else DecisionMLP(inputs)


def forward(head, arm, x, offset):
    return head(x, offset) if arm.startswith("linear") else head(x)


def training_inputs(path, arm):
    with np.load(path, allow_pickle=False) as shard:
        hidden = shard["h"]
        extra = arm_features(shard, arm)
        log_s = shard["log_s"] if arm.startswith("linear") else None

    def gather(keep):
        x = hidden[keep].astype(np.float32)
        if extra is not None:
            x = np.concatenate((x, extra[keep]), axis=1)
        offset = torch.from_numpy(log_s[keep]) if log_s is not None else None
        return torch.from_numpy(x), offset

    return gather


def epoch(head, arm, optimizer, shards, rng, episode_norm, *, read_inputs=training_inputs):
    rng.shuffle(shards)
    losses, counts = Counter(), Counter()
    for path, groups in shards:
        gather = read_inputs(path, arm)
        for split in ("fit", "validation"):
            episodes = groups[split].copy()
            if split == "fit":
                rng.shuffle(episodes)
            for batch_episodes in h0.chunks(episodes, BATCH_SIZE):
                batch = pack(batch_episodes)
                x, offset = gather(batch.keep)
                training = split == "fit"
                with torch.set_grad_enabled(training):
                    z = forward(head, arm, x, offset)
                    values = normalized_loss(z, batch.survival, batch.survival_episode, batch.windows,
                                             batch.window_episode, batch.factors, episode_norm=episode_norm,
                                             overdue=batch.overdue)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        (values.sum() / BATCH_SIZE).backward()
                        nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
                        optimizer.step()
                losses[split] += values.sum().item()
                counts[split] += len(values)
    return {name: losses[name] / counts[name] for name in ("fit", "validation")}


def fit_root(args):
    if args.overdue_loss == "cap":
        return args.out / "fit_cap"
    return args.out / ("fit_sum" if args.episode_norm == "none" else "fit")


def fit_head(args, head, arm, shards, counts, dest, metadata, *, read_inputs=training_inputs):
    rng = random.Random(0)
    lr = .003 if arm.startswith("linear") else .0003
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=.01)
    dest.mkdir(parents=True, exist_ok=True)
    history, best, best_epoch = [], math.inf, 0
    parameters = sum(p.numel() for p in head.parameters())
    for i in range(1, args.epochs + 1):
        values = epoch(head, arm, optimizer, shards.copy(), rng, args.episode_norm, read_inputs=read_inputs)
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError(f"{arm}: nonfinite loss")
        history.append(dict(epoch=i, **values))
        if values["validation"] < best:
            best, best_epoch = values["validation"], i
            saved = dict(metadata, epoch=i, validation_loss=best, state_dict=head.state_dict(),
                         episode_norm=args.episode_norm, overdue_loss=args.overdue_loss)
            tmp = dest / "head.pt.tmp"
            torch.save(saved, tmp)
            tmp.replace(dest / "head.pt")
        stopped = i - best_epoch >= args.patience
        h0.save_json(dest / "report.json", dict(arm=arm, parameters=parameters, lr=lr, weight_decay=.01,
                     clip_norm=1., epochs=history, best_epoch=best_epoch, validation_loss=best,
                     early_stopped=stopped, complete=stopped or i == args.epochs, episodes=counts,
                     episode_norm=args.episode_norm, overdue_loss=args.overdue_loss))
        print(arm, history[-1], flush=True)
        if stopped:
            break


def fit(args):
    timing, run, out = args.timing, args.run, args.out
    job = h1_fit.feature_manifest(run, args.base)
    verified = h0.read_json(out / "tags/manifest.json")["b34"]
    if verified["features"] != job:
        raise ValueError("No matching verified B34 side tables")
    paths = h1_fit.feature_paths(run, job)
    fit_items = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            fit_items.update(np.unique(data["item"][data["split"] == "fit"]))
    side = {item: "validation" if role == "heldout" else "fit" for item, role in h0.item_splits(fit_items).items()}
    shards = [(path, steps_for_shard(path, side, args.overdue_loss)) for path in paths]
    counts = defaultdict(Counter)
    for _, groups in shards:
        for split, episodes in groups.items():
            counts[split].update(e.source for e in episodes)
    counts_root = fit_root(args) if args.episode_norm == "none" else out
    counts_root.mkdir(parents=True, exist_ok=True)
    h0.save_json(counts_root / "episode_counts.json", dict(episodes=counts, validation_items=sorted(
        item for item, split in side.items() if split == "validation"), features=job))
    if args.overdue_loss == "cap":
        stats = defaultdict(Counter)
        for _, groups in shards:
            for split, episodes in groups.items():
                for episode in episodes:
                    c = stats[split]
                    c["within_cap_steps"] += len(episode.overdue)
                    weights = np.asarray(episode.overdue_weight)
                    c["weighted_episodes"] += bool(weights.any())
                    c["downweighted_episodes"] += bool(((weights > 0) & (weights < 1)).any())
                    c["zero_weight_episodes_with_overdue"] += bool(len(episode.overdue) and not weights.any())
        h0.save_json(counts_root / "overdue_counts.json", stats)
    print("Episodes", dict(counts), flush=True)
    row = h0b_row(timing, args.base)
    for arm in (args.arm,) if args.arm else (CAP_ARMS if args.overdue_loss == "cap" else ARMS):
        torch.manual_seed(0)
        inputs = len(row) + (10 if arm == "oracle-timing" else 9 if "causal-timing" in arm else 0)
        head = head_for(arm, row, inputs)
        metadata = dict(arm="hidden" if arm == "mlp-hidden" else arm, h1b_arm=arm, inputs=inputs, features=job)
        fit_head(args, head, arm, shards, counts, fit_root(args) / arm, metadata)


def hazard_metrics(data, p, items):
    """Eval state timing with the existing dense trace gate's cohort and horizon."""
    p = np.asarray(p, dtype=np.float64)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid hazard probabilities")
    by_item = {k: i for i, k in enumerate(items)}
    group = np.array([by_item[i] for i in data["item"]], dtype=np.int64)
    elapsed = data["clock"] - data["onset"]
    state, present, checkin = (data[k] for k in ("kind", "state_present", "checkin"))
    with np.errstate(divide="ignore"):
        log_survival = np.log1p(-p)

    def trace_rate(mask):
        per_item = np.bincount(group[mask], weights=log_survival[mask], minlength=len(items))
        return float(-100 * np.expm1(per_item).mean())

    early = ev.is_too_early(present, state, elapsed, checkin)
    explicit = state == "explicit"
    n_late = present & (state == "N") & (elapsed >= 400)
    return dict(too_early=trace_rate(early), n_early_steps=int(early.sum()),
                null_violation=trace_rate(explicit), opening_n_after_8s=trace_rate(n_late))


def h1_metrics(data, p, items, *, query=None):
    legacy = h1_fit.gate_metrics(data, p, items, query=query)
    dense = data["gate_step"] & (data["target"] != PROBE)
    m = dict(legacy["metrics"])
    m.update(hazard_metrics({k: data[k][dense] for k in ("item", "clock", *tags.TAG_KEYS)}, p[dense], items))
    flags = b33.gate_flags(m)
    return dict(metrics=m, gates=flags, passed=all(flags.values()), original_passed=legacy["passed"],
                original_too_early=legacy["metrics"]["too_early"])


def load_b34_scores(args, old):
    run, out, base = args.run, args.out, args.base
    job = h1_fit.feature_manifest(run, base)
    verified = h0.read_json(out / "tags/manifest.json")["b34"]
    if verified["features"] != job:
        raise ValueError("Stale B34 side tables")
    row = h0b_row(args.timing, base)
    heads, metadata, keys, logits = {}, {}, defaultdict(list), defaultdict(list)
    for arm in ("hidden", "timing") if old else (CAP_ARMS if args.overdue_loss == "cap" else ARMS):
        root = (run / "fit" if old else fit_root(args)) / arm
        path = root / "head.pt"
        if old:
            head, saved = load_head(path)
        else:
            report = h0.read_json(root / "report.json")
            if not report["complete"] or report.get("episode_norm", "count") != args.episode_norm:
                raise ValueError(f"Incomplete fit for {arm}")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved.get("episode_norm", "count") != args.episode_norm:
                raise ValueError(f"Episode normalization differs for {arm}")
            if saved.get("overdue_loss", "window") != args.overdue_loss:
                raise ValueError(f"Overdue loss differs for {arm}")
            head = head_for(arm, row, saved["inputs"])
            head.load_state_dict(saved["state_dict"])
        if saved["features"] != job:
            raise ValueError(f"Stale head for {arm}")
        heads[arm] = head.eval()
        metadata[arm] = dict(head_sha256=h0.sha256(path), parameters=sum(p.numel() for p in head.parameters()),
                             validation_loss=saved["validation_loss"])
    for idx, path in enumerate(h1_fit.feature_paths(run, job)):
        with np.load(path, allow_pickle=False) as data:
            joined = tags.read_tags(out, "b34", idx, data, verified["shards"][idx])
            keep = data["split"] == "heldout"
            for key in (*h1_fit.GATE_KEYS, "source"):
                keys[key].append(data[key][keep])
            for key, values in joined.items():
                keys[key].append(values[keep])
            hidden = data["h"][keep].astype(np.float32)
            log_s = torch.from_numpy(data["log_s"][keep])
            with torch.inference_mode():
                for arm, head in heads.items():
                    extra = (h1_fit.timing_features(data) if arm == "timing" else arm_features(data, arm))
                    x = hidden if extra is None else np.concatenate((hidden, extra[keep]), axis=1)
                    logits[arm].append(forward(head, arm, torch.from_numpy(x), log_s).numpy().astype(np.float64))
    return ({k: np.concatenate(v) for k, v in keys.items()}, {k: np.concatenate(v) for k, v in logits.items()}, metadata)


METRICS = ("too_early", "null_violation", "opening_n_after_8s", "mid", "post_r_wake", "auc", "after_reply_end_ratio")


def cell(value):
    return "—" if value is None else f"{value:.6g}"


def bias_table(points, cols=METRICS):
    lines = ["| Arm | Bias | Cohort | " + " | ".join(cols) + " | Old early | Verdict |",
             "|---|---:|---|" + "---:|" * (len(cols) + 1) + "---|"]
    for entry in points:
        scores = " | ".join(cell(entry["metrics"][metric]) for metric in cols)
        verdict = "PASS" if entry["passed"] else "FAIL"
        lines.append(f"| {entry['row']} | {entry['bias']:+g} | {entry['source']} | {scores} | "
                     f"{cell(entry['original_too_early'])} | {verdict} |")
    return "\n".join(lines) + "\n"


def comparison_table(points):
    lookup = {(p["row"], p["bias"], p["source"]): p for p in points}
    lines = ["| Arm | Bias | Gate | Held-out BT rollouts | Held-out teacher traces |",
             "|---|---:|---|---:|---:|"]
    for p in points:
        if p["source"] != "rollout":
            continue
        arm, bias = p["row"], p["bias"]
        teacher = lookup[arm, bias, "export"]
        for metric in (*METRICS, "too_late"):
            lines.append(f"| {arm} | {bias:+g} | {metric} | {cell(p['metrics'][metric])} | "
                         f"{cell(teacher['metrics'][metric])} |")
        flags = ["PASS" if row["passed"] else "FAIL" for row in (p, teacher)]
        lines.append(f"| {arm} | {bias:+g} | All gates | {flags[0]} | {flags[1]} |")
    return "\n".join(lines) + "\n"


def sweep_results(points):
    rollout = [p for p in points if p["source"] == "rollout"]
    best = {arm: b33.best_operating_point([p for p in rollout if p["row"] == arm])
            for arm in dict.fromkeys(p["row"] for p in rollout)}
    passing = {source: [{"row": p["row"], "bias": p["bias"]} for p in points
                        if p["source"] == source and p["passed"]]
               for source in ("rollout", "export")}
    return dict(best_rollout=best, passing_points=passing)


def sweep_results_table(summary):
    columns = ("too_early", "mid", "post_r_wake", "auc", "after_reply_end_ratio", "too_late")
    lines = ["## Best rollout operating points", "",
             "| Arm | Bias | Gates passed | Too early % | Mid × 1.6 % | Post-R wake | AUC | After-close / BT | Too late % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, point in summary["best_rollout"].items():
        metrics = point["metrics"]
        cells = " | ".join(cell(metrics[k]) for k in columns)
        passed = sum(point["gates"].values())
        lines.append(f"| {arm} | {point['bias']:+g} | {passed}/{len(b33.GATES)} | {cells} |")
    for source, label in (("rollout", "Held-out BT rollouts"), ("export", "Held-out teacher traces")):
        passed = ", ".join(f"{p['row']} at {p['bias']:+g}" for p in summary["passing_points"][source])
        lines.extend(("", f"**{label}.** " + (f"Passing points are {passed}." if passed else "No operating point passed.")))
    return "\n".join(lines) + "\n"


def gates_b34(args, *, old):
    from scipy.special import expit
    data, logits, metadata = load_b34_scores(args, old)
    points = []
    items_by_source = h0.read_json(args.run / "collect.json")["heldout_items"]
    for name in ("rollout", "export"):
        keep = data["source"] == name
        cohort = {k: v[keep] for k, v in data.items()}
        for arm, z in logits.items():
            for bias in (0.,) if old else b33.BIAS_GRID:
                points.append(dict(row=arm, source=name, bias=bias,
                                   **h1_metrics(cohort, expit(z[keep] + bias), items_by_source[name])))
    stem = "h1_corrected" if old else "gates"
    report = dict(heads=metadata, operating_points=points, thresholds=b33.GATES)
    table = comparison_table(points)
    if not old and args.episode_norm == "none":
        stem = "gates_cap" if args.overdue_loss == "cap" else "gates_sum"
        summary = sweep_results(points)
        report.update(episode_norm=args.episode_norm, **summary)
        table = sweep_results_table(summary) + "\n## Full bias sweep\n\n" + table
        if args.overdue_loss == "cap":
            oracle_passed = any(p["row"] == "oracle-timing" for p in summary["passing_points"]["rollout"])
            report.update(overdue_loss="cap", oracle_rollout_passed=oracle_passed,
                          other_arms_interpretable=oracle_passed)
            note = ("The oracle passes on held-out BT rollouts." if oracle_passed else
                    "The oracle fails on held-out BT rollouts. The other arms are uninterpretable under this control.")
            table = note + "\n\n" + table
    h0.save_json(args.out / f"{stem}.json", report)
    (args.out / f"{stem}.md").write_text(table)


def gates_b33(args):
    from scipy.special import expit
    run, out, base = args.timing / "b33", args.out, args.base
    selection = h0.read_json(run / "h0b/trace_collect.json")
    weights = {"bt": h0.bt_row(base), "h0b": h0b_row(args.timing, base)}
    verified = h0.read_json(out / "tags/manifest.json")["b33b"]
    if verified["features"] != h0.read_json(run / "h0b/trace_feats/complete.json"):
        raise ValueError("Stale B33b side tables")
    joined = defaultdict(list)

    def shards():
        for i, data in enumerate(b33.trace_batches(run, base)):
            for key, v in tags.read_tags(out, "b33b", i, data, verified["shards"][i]).items():
                joined[key].append(v)
            yield data

    dense, z = b33.score_batches(shards(), weights, (
        "item", "policy", "clock", "t_open", "r_start", "mid_sentence", "at_wake", "before_post_r_open"))
    dense.update({k: np.concatenate(v) for k, v in joined.items()})
    sampled, sampled_z = b33.score_batches(
        h0.feature_batches(run, base), weights,
        ("silence", "policy", "type", "at_wake", "before_first_open", "phase", "label"), sampled=True)
    points = b33.bias_sweep(dense, selection["items"], sampled, z, sampled_z)
    for point in points:
        point.update(source="rollout", original_passed=point["passed"], original_too_early=point["metrics"]["too_early"])
        point["metrics"].update(hazard_metrics(dense, expit(z[point["row"]] + point["bias"]), selection["items"]))
        point["gates"] = b33.gate_flags(point["metrics"])
        point["passed"] = all(point["gates"].values())
    h0.save_json(out / "gates2_corrected.json", dict(operating_points=points, thresholds=b33.GATES,
                                                   **b33.sweep_summary(points)))
    (out / "gates2_corrected.md").write_text(bias_table(points))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("tags", "corrected", "fit", "gates"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--episode-norm", choices=("count", "none"), default="count",
                        help="Episode NLL normalization for fit and gates")
    parser.add_argument("--overdue-loss", choices=("window", "cap"), default="window",
                        help="Merge overdue R into the event window or use capped per-step terms")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error("epochs and patience must be positive")
    if args.overdue_loss == "cap" and (args.episode_norm != "none" or args.phase not in ("fit", "gates")):
        parser.error("The capped overdue loss requires fit or gates with --episode-norm none")
    if args.overdue_loss == "cap" and args.arm and args.arm not in CAP_ARMS:
        parser.error("The selected arm is outside the capped overdue experiment")
    storage = Path(rtpaths.root())
    args.timing = storage / "runs/timing"
    args.run = args.timing / "b34"
    args.out = args.run / "h1b"
    args.base = args.timing / "b30/sft_bt_s0/final"
    torch.set_num_threads(args.threads)
    if args.phase == "tags":
        tags.reconstruct(storage, args.out, args.base)
    elif args.phase == "corrected":
        gates_b33(args)
        gates_b34(args, old=True)
    elif args.phase == "fit":
        fit(args)
    else:
        gates_b34(args, old=False)


if __name__ == "__main__":
    main()
