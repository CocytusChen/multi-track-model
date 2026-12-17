"""Fit arrival-conditioned and middle-layer heads on the capped B34d objective."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from analysis.exp02 import decision_head as h0, decision_head_h1_fit as h1_fit, decision_head_trace as b33
from analysis.exp02 import decision_head_h1b as h1b, decision_head_h1b_tags as tags
from analysis.exp02 import decision_head_arrival_index as idx, decision_head_layer_extract as lx
from analysis.exp02.decision_head_h1 import PROBE
from rtstream.decision_head_h1 import DecisionMLP

ARRIVAL_ARMS = ("mlp-arrival", "mlp-arrival-only")
MLPS = ("mlp-current", *ARRIVAL_ARMS)
LAYERS = (*lx.MIDDLE, "last")
ORACLE = ("oracle", "last")
GATES = {k: v for k, v in b33.GATES.items() if k != "after_reply_end_ratio"}
GATES["reopen_pct"] = ("<=", 1.0)


def gather_arrivals(keep, existing, extra, hidden, supplemental):
    """Gather exact anchors; only a true pre-input row gets the zero vector."""
    selected, additional = existing[keep], extra[keep]
    out = np.zeros((len(keep), hidden.shape[1]), dtype=np.float32)
    present = selected >= 0
    out[present] = hidden[selected[present]]
    present = additional >= 0
    if present.any():
        if supplemental is None:
            raise ValueError("An in-reply arrival state needs the caller's supplemental extraction")
        out[present] = supplemental[additional[present]]
    return out


def reopen_metrics(data, p, items):
    """Trace mean of the probability of at least one reopening on after-close probes."""
    item_id = {item: i for i, item in enumerate(items)}
    probe = data["immediate_after_reply"] & (data["target"] == PROBE)
    ids = np.array([item_id[i] for i in data["item"][probe]], dtype=np.intp)

    def estimate(prob):
        with np.errstate(divide="ignore"):
            s = np.log1p(-prob[probe].astype(np.float64))
        by_item = np.bincount(ids, weights=s, minlength=len(items))
        return 100 * float((-np.expm1(by_item)).mean())

    rate, bt = estimate(p), estimate(data["p_bt"])
    return dict(reopen_pct=rate, reopen_bt_pct=bt, reopen_ratio=rate / bt if bt else None,
                reopen_n_probes=int(probe.sum()), reopen_n_traces=len(items))


def gate_flags(metrics):
    return {name: metrics[name] is not None and
            (metrics[name] <= limit if op == "<=" else metrics[name] >= limit)
            for name, (op, limit) in GATES.items()}


def score(data, logits, items, bias, *, query=None):
    p = expit(logits + bias)
    if query is not None:
        p[~query] = 0.
    metrics = h1b.h1_metrics(data, p, items, query=query)["metrics"]
    metrics.update(reopen_metrics(data, p, items))
    flags = gate_flags(metrics)
    return dict(metrics=metrics, gates=flags, passed=all(flags.values()), bias=bias)


class Features:
    """Read aligned frozen rows and, when needed, the arrival/layer supplements."""

    def __init__(self, args):
        self.run = args.run
        self.job = h1_fit.feature_manifest(args.run, args.base)
        self.width = h0.read_json(args.base / "config.json")["hidden_size"]
        self.paths = h1_fit.feature_paths(args.run, self.job)
        self.index_root = args.run / "h1b/arrival/index"
        receipt = self.index_root / "manifest.json"
        self.plan = h0.read_json(receipt)
        self.digest = h0.sha256(receipt)
        if self.job != self.plan["features"] or len(self.plan["shards"]) != self.job["shards"]:
            raise ValueError("Stale arrival join")
        self.roots = {}
        self.indices = {}

    def require(self, layer, arrival):
        if layer != "last":
            if layer not in self.roots:
                self.roots[layer] = lx.verify_layer_complete(self.run, self.plan, self.digest, layer)
        elif arrival and lx.extra_required(self.plan) and layer not in self.roots:
            self.roots[layer] = lx.verify_layer_complete(self.run, self.plan, self.digest, layer)

    def index(self, s, frozen):
        if s not in self.indices:
            self.indices[s] = idx.read_index(self.index_root, self.plan["shards"][s], frozen)
        return self.indices[s]

    def activation(self, s, frozen, layer, arrival):
        self.require(layer, arrival)
        if layer == "last" and not arrival:
            return frozen["h"], None, None
        index = self.index(s, frozen)
        if layer not in self.roots:
            return frozen["h"], None, index
        with np.load(self.roots[layer] / self.paths[s].name, allow_pickle=False) as data:
            hidden, extra = lx.verify_layer_shard(data, frozen, index, self.width, extra_only=layer == "last")
        return frozen["h"] if layer == "last" else hidden, extra, index

    def inputs(self, path, arm, layer):
        s = int(path.stem)
        with np.load(path, allow_pickle=False) as frozen:
            hidden, extra, index = self.activation(s, frozen, layer, arm in ARRIVAL_ARMS)
            timing = h1b.causal_features(frozen)

        def get(keep):
            return tensor_inputs(keep, arm, hidden, timing, extra, index), None

        return get


def tensor_inputs(keep, arm, hidden, timing, extra, index):
    parts = []
    if arm != "mlp-arrival-only":
        parts.append(hidden[keep].astype(np.float32))
    if arm in ARRIVAL_ARMS:
        parts.append(gather_arrivals(keep, index["existing_row"], index["extra_row"], hidden, extra))
    parts.append(timing[keep])
    return torch.from_numpy(np.concatenate(parts, axis=1))


def stage_tasks(phase):
    if phase == "arrival":
        return [(arm, "last") for arm in ARRIVAL_ARMS]
    return [(arm, layer) for layer in LAYERS for arm in MLPS]


def head_path(args, arm, layer):
    if layer == "last" and arm in ("oracle", "mlp-current"):
        original = "oracle-timing" if arm == "oracle" else "mlp-causal-timing"
        return args.out / "fit_cap" / original
    if layer == "last":
        return args.out / "arrival/fit" / arm
    return args.out / "layers/fit" / layer / arm


def checkpoint_metadata(features, arm, layer):
    inputs = features.width * (2 if arm == "mlp-arrival" else 1) + 9
    return dict(arm=arm, layer=layer, inputs=inputs, features=features.job,
                arrival_manifest_sha256=features.digest)


def read_checkpoint(args, features, arm, layer):
    root = head_path(args, arm, layer)
    path = root / "head.pt"
    report = h0.read_json(root / "report.json")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    identity = checkpoint_metadata(features, arm, layer)
    if root.parent == args.out / "fit_cap":
        original = "oracle-timing" if arm == "oracle" else "mlp-causal-timing"
        identity = dict(arm=original, inputs=features.width + (10 if arm == "oracle" else 9),
                        features=features.job)
    if (not report["complete"] or saved.get("episode_norm") != "none" or saved.get("overdue_loss") != "cap"
            or any(saved.get(k) != v for k, v in identity.items())):
        raise ValueError(f"Incomplete or incompatible checkpoint {path}")
    return path, saved, report


def fit(args, phase):
    features = Features(args)
    tasks = stage_tasks(phase)
    # Check every required extraction before training any multi-layer arm.
    for arm, layer in tasks:
        features.require(layer, arm in ARRIVAL_ARMS)
    split = h0.read_json(args.out / "fit_cap/episode_counts.json")
    validation = set(split["validation_items"])
    items = set()
    for path in features.paths:
        with np.load(path, allow_pickle=False) as data:
            items.update(np.unique(data["item"][data["split"] == "fit"]))
    side = {item: "validation" if item in validation else "fit" for item in items}
    shards = [(path, h1b.steps_for_shard(path, side, "cap")) for path in features.paths]
    counts = defaultdict(Counter)
    for _, groups in shards:
        for fold, episodes in groups.items():
            counts[fold].update(e.source for e in episodes)
    if counts != split["episodes"]:
        raise ValueError("Episode split differs from B34d")
    args.overdue_loss, args.episode_norm = "cap", "none"
    for arm, layer in tasks:
        root = head_path(args, arm, layer)
        if (root / "report.json").is_file() and h0.read_json(root / "report.json")["complete"]:
            read_checkpoint(args, features, arm, layer)
            print(f"{arm}/{layer} reuses {root / 'head.pt'}", flush=True)
            continue
        torch.manual_seed(0)
        metadata = checkpoint_metadata(features, arm, layer)
        head = DecisionMLP(metadata["inputs"])
        print(f"Fitting {arm}/{layer}", flush=True)

        def read_inputs(path, arm_name):
            return features.inputs(path, arm_name, layer)

        h1b.fit_head(args, head, arm, shards, counts, root, metadata, read_inputs=read_inputs)


def logits_for(args, features, tasks):
    verified = h0.read_json(args.out / "tags/manifest.json")["b34"]
    if verified["features"] != features.job:
        raise ValueError("The corrected gate tags differ from B34")
    all_heads, descriptions = {}, {}
    for arm, layer in tasks:
        features.require(layer, arm in ARRIVAL_ARMS)
        path, saved, report = read_checkpoint(args, features, arm, layer)
        head = DecisionMLP(saved["inputs"])
        head.load_state_dict(saved["state_dict"])
        all_heads[arm, layer] = head.eval()
        descriptions[f"{arm}/{layer}"] = dict(path=str(path), sha256=h0.sha256(path), parameters=report["parameters"],
                                               validation_loss=report["validation_loss"])
    columns, logits = defaultdict(list), defaultdict(list)
    for s, path in enumerate(features.paths):
        with np.load(path, allow_pickle=False) as frozen:
            joined = tags.read_tags(args.out, "b34", s, frozen, verified["shards"][s])
            keep = np.flatnonzero(frozen["split"] == "heldout")
            for key in (*h1_fit.GATE_KEYS, "source"):
                columns[key].append(frozen[key][keep])
            for key, values in joined.items():
                columns[key].append(values[keep])
            timing = h1b.causal_features(frozen)
            for layer in dict.fromkeys(layer for _, layer in all_heads):
                names = [name for name in all_heads if name[1] == layer]
                h, extra, index = features.activation(s, frozen, layer, any(arm in ARRIVAL_ARMS for arm, _ in names))
                with torch.inference_mode():
                    for arm, _ in names:
                        if arm == "oracle":
                            x = torch.from_numpy(np.concatenate((h[keep].astype(np.float32),
                                                                 h1_fit.timing_features(frozen)[keep]), axis=1))
                        else:
                            x = tensor_inputs(keep, arm, h, timing, extra, index)
                        logits[arm, layer].append(all_heads[arm, layer](x).numpy().astype(np.float64))
        print(f"Scored feature shard {s + 1}/{len(features.paths)}", flush=True)
    return {k: np.concatenate(v) for k, v in columns.items()}, {
        k: np.concatenate(v) for k, v in logits.items()}, descriptions


def render(points, best, status):
    columns = ("too_early", "mid", "post_r_wake", "auc", "reopen_pct", "reopen_ratio", "after_reply_end_ratio", "too_late")
    labels = "Too early % | Mid × 1.6 % | Post-R wake | AUC | Reopen % | Reopen / BT | Mean probe / BT | Too late %"
    tail = "---:|" * len(columns) + "---|"
    lines = ["# B34e gates", "", status, "",
             "Best bias is selected on BT rollouts by gate count and normalized miss. The teacher verdict uses that same bias.", "",
             f"| Arm | Layer | Bias | {labels} | BT gates | Teacher gates |",
             "|---|---|---:|" + "---:|" * (len(columns) + 2)]
    lookup = {(p["arm"], p["layer"], p["bias"], p["source"]): p for p in points}
    for p in best.values():
        teacher = lookup[p["arm"], p["layer"], p["bias"], "export"]
        values = " | ".join(h1b.cell(p["metrics"][k]) for k in columns)
        lines.append(f"| {p['arm']} | {p['layer']} | {p['bias']:+g} | {values} | "
                     f"{sum(p['gates'].values())}/{len(GATES)} | {sum(teacher['gates'].values())}/{len(GATES)} |")
    lines += ["", "## Full bias sweep", "",
              f"| Arm | Layer | Bias | Source | {labels} | Verdict |",
              "|---|---|---:|---|" + tail]
    for p in points:
        values = " | ".join(h1b.cell(p["metrics"][k]) for k in columns)
        result = "PASS" if p["passed"] else "FAIL"
        lines.append(f"| {p['arm']} | {p['layer']} | {p['bias']:+g} | {p['source']} | {values} | {result} |")
    return "\n".join(lines) + "\n"


def write_gates(root, points, heads, status):
    best = {}
    for key in heads:
        best[key] = b33.best_operating_point([p for p in points if p["row"] == key and p["source"] == "rollout"], GATES)
    passes = {source: [{"row": p["row"], "bias": p["bias"]} for p in points if p["source"] == source and p["passed"]]
              for source in ("rollout", "export")}
    h0.save_json(root / "gates.json", dict(status=status, heads=heads, thresholds=GATES, operating_points=points,
                                         best_rollout=best, passing_points=passes))
    (root / "gates.md").write_text(render(points, best, status))


def gates(args, phase, oracle_only=False):
    previous = args.out / phase / "gates.json"
    if oracle_only and previous.exists() and set(h0.read_json(previous)["heads"]) - {"oracle/last"}:
        raise ValueError("The arrival report already contains scored arrival arms")
    features = Features(args)
    tasks = [ORACLE] if oracle_only else [ORACLE, *stage_tasks(phase)]
    data, logits, heads = logits_for(args, features, tasks)
    items_by_source = h0.read_json(args.run / "collect.json")["heldout_items"]
    points = []
    for source, items in items_by_source.items():
        keep = data["source"] == source
        cohort = {k: v[keep] for k, v in data.items()}
        for (arm, layer), z in logits.items():
            for bias in b33.BIAS_GRID:
                points.append(dict(row=f"{arm}/{layer}", arm=arm, layer=layer, source=source,
                                   **score(cohort, z[keep], items, bias)))
    status = ("Oracle reference is complete. The arrival arms require the missing arrival anchors."
              if oracle_only else "All arms scored with the absolute after-reply reopening gate.")
    write_gates(args.out / phase, points, heads, status)
    if phase == "layers":
        keep = [p for p in points if p["layer"] == "last" and p["arm"] != "mlp-current"]
        write_gates(args.out / "arrival", keep, {p["row"]: heads[p["row"]] for p in keep}, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "extract-layers", "fit-arrival", "gates-arrival", "fit-layers",
                                          "gates-layers"))
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--oracle-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.max_shards < 0:
        parser.error("Use positive epochs and patience, and a nonnegative shard limit")
    if args.oracle_only and args.phase != "gates-arrival":
        parser.error("--oracle-only is only for gates-arrival")
    storage = Path(rtpaths.root())
    args.run = storage / "runs/timing/b34"
    args.base = storage / "runs/timing/b30/sft_bt_s0/final"
    args.out = args.run / "h1b"
    torch.set_num_threads(args.threads)
    if args.phase == "prepare":
        idx.prepare(storage)
    elif args.phase == "extract-layers":
        lx.extract(args)
    elif args.phase.startswith("fit-"):
        fit(args, args.phase.removeprefix("fit-"))
    else:
        gates(args, args.phase.removeprefix("gates-"), args.oracle_only)


if __name__ == "__main__":
    main()
