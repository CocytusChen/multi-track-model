"""Dense BT rollout positions and held-out H0b operating-point gates."""

from collections import Counter, defaultdict
import math

from analysis.exp02 import decision_head as h0
from analysis.exp02 import timing_policy as policy

RATE = policy.RATE
BIAS_GRID = tuple(i / 2 for i in range(-4, 5))
GATES = {
    "too_early": ("<=", 14.0),
    "mid": ("<=", 4.0),
    "auc": (">=", .95),
    "post_r_wake": (">=", .7),
    "after_reply_end_ratio": ("<=", 2.0),
}


def trace_positions(trace, markers, is_boundary, is_text, labels, *, full_horizon=False):
    spec, seq, clocks = (trace[k] for k in ("spec", "ids", "clock_at"))
    model = [role == "model" for role in trace["roles"]]
    prompt, end = trace["prompt_len"], trace["clock"]
    if not (0 < prompt <= len(seq) == len(model) == len(clocks)):
        raise ValueError(f"{spec['id']}: misaligned rollout")
    at, final_r, final_due = h0.policy_context(spec, trace["arrivals"], end, labels)
    cutoff = min(end, final_due + 3 * RATE // 2) if final_due is not None and not full_horizon else end
    wakes = {*markers.wake_k.values(), *markers.now_s.values()}
    after_close = False
    post_r_opened = False
    positions = []
    for i, mode, _ in h0.model_steps(seq, model, prompt, markers):
        clock = clocks[i]
        if clock > cutoff:
            break
        if mode == "reply":
            after_close = seq[i] == markers.end
            continue
        prev = seq[i - 1]
        is_wake = not model[i - 1] and prev in wakes
        is_opening = seq[i] == markers.r
        if is_wake:
            kind = "wake"
        elif not model[i - 1]:
            kind = "after_input"
        elif after_close:
            kind = "after_reply_end"
        elif mode == "think" and is_text(prev):
            if is_boundary(prev):
                kind = "thought_boundary"
            else:
                kind = "mid_thought" if is_text(seq[i]) else "thought_end"
        elif mode == "think":
            kind = "thought_end"
        else:
            kind = "other"
        after_close = False
        state, silence, due, mid = at(clock)
        positions.append(dict(index=i, clock=clock, type=kind, at_wake=is_wake,
                              policy="N" if state == "none" else state, silence=silence,
                              mid_sentence=mid, is_opening=is_opening, before_post_r_open=not post_r_opened,
                              r_start=final_r if final_r is not None else -1, t_open=due if due is not None else -1,
                              final_t_open=final_due if final_due is not None else -1))
        if is_opening and final_r is not None and clock >= final_r:
            post_r_opened = True
    return positions


def trace_prepare(storage, run, base):
    from transformers import AutoTokenizer

    from analysis.exp02.rl_eot_calibration import rows
    from analysis.exp02.timing_boundary import boundary_test
    from analysis.exp02.timing_prepare import label_cache
    from rtstream.format import BASE_VOCAB, Ids
    from rtstream.timing_rl_pool import family

    out = run / "h0b"
    out.mkdir(exist_ok=True)
    original = run / "positions.jsonl.gz"
    original_sha = h0.sha256(original)
    if original_sha != h0.read_json(run / "collect.json")["manifest_sha256"]:
        raise ValueError("H0 item split manifest differs from the collection report")
    heldout = {r["item"] for r in rows(original) if r["source"] == "rollout" and r["split"] == "heldout"}
    if not heldout:
        raise ValueError("The H0 holdout contains no BT rollout items")
    timing = storage / "runs/timing"
    labels_path = timing / "b18/strict.json"
    labels, _ = label_cache(storage, [labels_path], threshold=.5)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    markers = Ids.of(tok)
    if markers.r != h0.R_ID:
        raise ValueError("Unexpected [r] tokenizer ID")
    special = set(tok.all_special_ids)
    is_boundary = boundary_test(tok)

    def is_text(token):
        return token < BASE_VOCAB and token not in special

    traces = {}
    counts = Counter()
    dumps = sorted((timing / "b31/roll_bt/dump").glob("*.jsonl.gz"))
    for path in dumps:
        for trace in rows(path):
            spec = trace["spec"]
            sid = spec["id"]
            if sid not in heldout:
                continue
            if sid in traces:
                raise ValueError(f"Duplicate held-out rollout for {sid}")
            positions = trace_positions(trace, markers, is_boundary, is_text, labels)
            prefix = trace["ids"][:positions[-1]["index"]] if positions else []
            traces[sid] = dict(source="rollout", item=sid, family=family(spec),
                               split="heldout", ids=prefix, positions=positions)
            counts["prefix_tokens"] += len(prefix)
            counts["positions"] += len(positions)
            counts["openings"] += sum(p["is_opening"] for p in positions)
            counts["no_positions"] += not positions
    if heldout != traces.keys():
        raise ValueError(f"Missing held-out BT rollouts: {sorted(heldout - traces.keys())[:10]}")
    manifest = out / "trace_positions.jsonl.gz"
    h0.save_positions_manifest(manifest, (traces[sid] for sid in sorted(heldout) if traces[sid]["positions"]))
    report = dict(items=sorted(heldout), trace_count=len(heldout), scored_rows=len(heldout) - counts["no_positions"],
                  counts=dict(counts), source_dumps={str(p): h0.sha256(p) for p in dumps},
                  labels_sha256=h0.sha256(labels_path), h0_manifest_sha256=original_sha,
                  manifest_sha256=h0.sha256(manifest))
    h0.save_json(out / "trace_collect.json", report)
    print(f"Prepared {len(heldout)} held-out rollouts. {dict(counts)}", flush=True)


def trace_extract(run, base, shard_rows, max_shards):
    from analysis.exp02.rl_eot_calibration import rows

    root = run / "h0b"
    manifest = root / "trace_positions.jsonl.gz"
    report = h0.read_json(root / "trace_collect.json")
    digest = h0.sha256(manifest)
    if digest != report["manifest_sha256"] or report["scored_rows"] < 1:
        raise ValueError("Expected a complete, nonempty held-out BT rollout manifest")
    out = root / "trace_feats"
    out.mkdir(exist_ok=True)
    job = dict(manifest_sha256=digest, bt_row_sha256=h0.array_digest(h0.bt_row(base)), shard_rows=shard_rows,
               shards=math.ceil(report["scored_rows"] / shard_rows))
    h0.extraction_manifest(out, job)
    h0.extract_batches(base, out, rows(manifest), job, max_shards, head_chunk=128)


def trace_metrics(data, p, items):
    """Mean cumulative opening hazard over all held-out items, including traces with no eligible steps."""
    import numpy as np

    p = np.asarray(p, dtype=np.float64)
    state, clock, t_open = (data[key] for key in ("policy", "clock", "t_open"))
    early = np.isin(state, ("N", "explicit")) | ((state == "R") & (clock < t_open))
    mid = data["mid_sentence"]
    if not items or len(set(items)) != len(items) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid trace cohort or step probabilities")
    by_item = {key: i for i, key in enumerate(items)}
    group = np.array([by_item[key] for key in data["item"]], dtype=np.intp)
    with np.errstate(divide="ignore"):
        log_survival = np.log1p(-p)

    def hazard(mask):
        per_item = np.bincount(group[mask], weights=log_survival[mask], minlength=len(items))
        return float(-np.expm1(per_item).mean() * 100)

    since_r = clock - data["r_start"]
    wake = (data["at_wake"] & data["before_post_r_open"] & (state == "R") & (data["r_start"] >= 0)
            & (since_r >= RATE) & (since_r < 2 * RATE))
    mid_hazard = hazard(mid)
    return dict(too_early=hazard(early), mid=1.6 * mid_hazard, mid_uncorrected=mid_hazard,
                post_r_wake=float(p[wake].mean()) if wake.any() else None,
                n_wake=int(wake.sum()), n_early_steps=int(early.sum()), n_mid_steps=int(mid.sum()), n_traces=len(items))


def gate_flags(metrics):
    return {name: metrics[name] is not None and
            (metrics[name] <= limit if op == "<=" else metrics[name] >= limit)
            for name, (op, limit) in GATES.items()}


def bias_sweep(trace_data, items, sampled, trace_logits, sampled_logits, extra_bias=None):
    """Evaluate every operating point against the same held-out cohorts and zero-bias BT baseline."""
    import numpy as np
    from scipy.special import expit
    from sklearn.metrics import roc_auc_score

    state, silence, typ = (sampled[k] for k in ("policy", "silence", "type"))
    short = (sampled["at_wake"] & sampled["before_first_open"] & (silence >= RATE // 2)
             & (silence < 2 * RATE) & np.isin(state, ("R", "N")))
    r = state[short] == "R"
    rel = typ == "reply_segment"
    after = typ == "after_reply_end"
    pre = (typ == "mid_thought") & (sampled["phase"] == "pre_R")
    inside = typ == "inside_reply"
    bt = expit(sampled_logits["bt"])
    bt_after = float(bt[after].mean()) if after.any() else None
    bt_pre = float(bt[pre].mean()) if pre.any() else None
    table = []
    for row in trace_logits:
        biases = sorted(set(BIAS_GRID) | ({extra_bias[1]} if extra_bias and extra_bias[0] == row else set()))
        sampled_scores = sampled_logits[row]
        auc = float(roc_auc_score(r, sampled_scores[short])) if r.any() and not r.all() else None
        for b in biases:
            metrics = trace_metrics(trace_data, expit(trace_logits[row] + b), items)
            p = expit(sampled_scores + b)
            after_mean = float(p[after].mean()) if after.any() else None
            pre_mean = float(p[pre].mean()) if pre.any() else None
            metrics.update(auc=auc, auc_n_r=int(r.sum()), auc_n_n=int((~r).sum()), after_reply_end=after_mean,
                           after_reply_end_bt=bt_after, after_reply_end_n=int(after.sum()),
                           after_reply_end_ratio=after_mean / bt_after if bt_after else None,
                           pre_r_mid_thought=pre_mean, pre_r_mid_thought_bt=bt_pre,
                           pre_r_mid_thought_ratio=pre_mean / bt_pre if bt_pre else None,
                           inside_reply=float(p[inside].mean()) if inside.any() else None,
                           reply_segment_accuracy=float(((p[rel] >= .5) == sampled["label"][rel]).mean())
                           if rel.any() else None)
            flags = gate_flags(metrics)
            table.append(dict(row=row, bias=b, metrics=metrics, gates=flags, passed=all(flags.values())))
    return table


def best_operating_point(points, thresholds=GATES):
    """Prefer more passing gates, then smaller aggregate normalized misses, then smaller absolute bias."""
    def rank(point):
        misses = []
        for name, (op, limit) in thresholds.items():
            value = point["metrics"][name]
            if value is None:
                misses.append(math.inf)
            else:
                misses.append(max(0, (value - limit if op == "<=" else limit - value) / limit))
        return sum(point["gates"].values()), -sum(misses), -abs(point["bias"]), -point["bias"]

    return max(points, key=rank)


def sweep_summary(table):
    bt = [p for p in table if p["row"] == "bt"]
    chosen_bt = best_operating_point(bt)
    h0b = [p for p in table if p["row"] == "h0b"]
    chosen_h0b = best_operating_point(h0b) if h0b else None
    bt_passes = [p["bias"] for p in bt if p["passed"]]
    gain = None
    if not bt_passes and chosen_h0b:
        metrics = chosen_h0b["metrics"]
        control = chosen_bt["metrics"]
        gain = {name: metrics[name] - control[name] if metrics[name] is not None and control[name] is not None else None
                for name in GATES}
    return dict(bt_passing_biases=bt_passes, refit_needed=not bt_passes,
                best_bt=chosen_bt, best_h0b=chosen_h0b, h0b_minus_best_bt=gain)


def score_batches(batches, weights, keys, *, sampled=False):
    import numpy as np

    tags, logits = defaultdict(list), defaultdict(list)
    for data in batches:
        keep = data["split"] == "heldout"
        if not sampled and (not keep.all() or not (data["source"] == "rollout").all()):
            raise ValueError("Trace gates require held-out on-policy rollout features")
        hidden = data["h"][keep].astype(np.float32)
        offset = data["log_s"][keep]
        for name, w in weights.items():
            logits[name].append((hidden @ w - offset).astype(np.float64))
        for key in keys:
            tags[key].append(data[key][keep])
    return ({key: np.concatenate(v) for key, v in tags.items()},
            {name: np.concatenate(v) for name, v in logits.items()})


def trace_batches(run, base):
    import numpy as np

    root = run / "h0b/trace_feats"
    selection = h0.read_json(run / "h0b/trace_collect.json")
    job = h0.read_json(root / "complete.json")
    if (job != h0.read_json(root / "manifest.json") or job["bt_row_sha256"] != h0.array_digest(h0.bt_row(base))
            or job["manifest_sha256"] != selection["manifest_sha256"]
            or selection["h0_manifest_sha256"] != h0.read_json(run / "collect.json")["manifest_sha256"]):
        raise ValueError("Trace features do not match the held-out BT rollout manifest")
    for shard in range(job["shards"]):
        with np.load(root / f"{shard:03d}.npz", allow_pickle=False) as data:
            yield data


def write_table(path, table):
    names = {**{k: k for k in GATES}, "after_reply_end": "after_reply_end",
             "pre_r_mid_thought": "pre_R_mid_thought", "pre_r_mid_thought_ratio": "pre_R_mid_thought_ratio",
             "inside_reply": "inside_reply", "reply_segment_accuracy": "reply_segment_accuracy"}
    lines = ["| Row | Bias | " + " | ".join(names.values()) + " | Result |",
             "|---|---:|" + "---:|" * len(names) + "---|"]
    for entry in table:
        values = [entry["metrics"][name] for name in names]
        cells = ["—" if value is None else f"{value:.6g}" for value in values]
        result = "PASS" if entry["passed"] else "FAIL"
        lines.append(f"| {entry['row']} | {entry['bias']:+g} | " + " | ".join(cells) + f" | {result} |")
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    print(text, end="")


def gates2(run, base, row=None, bias=None):
    out = run / "h0b"
    selection = h0.read_json(out / "trace_collect.json")
    weights = {"bt": h0.bt_row(base)}
    w_sha = None
    w_path = out / "fit/w.npy"
    if w_path.is_file() or row != "bt":
        w, w_sha, _ = h0.evaluated_row(run, base, h0b=True)
        weights["h0b"] = h0.bf16_row(w).float().numpy()
    trace, trace_logits = score_batches(
        trace_batches(run, base), weights,
        ("item", "policy", "clock", "t_open", "r_start", "mid_sentence", "at_wake", "before_post_r_open"))
    if len(trace["item"]) != selection["counts"]["positions"]:
        raise ValueError("Trace features are incomplete")
    sampled, sampled_logits = score_batches(
        h0.feature_batches(run, base), weights,
        ("silence", "policy", "type", "at_wake", "before_first_open", "phase", "label"), sampled=True)
    if row not in weights and row is not None:
        raise ValueError(f"No fitted weights for {row}")
    table = bias_sweep(trace, selection["items"], sampled, trace_logits, sampled_logits,
                       (row, bias) if row is not None else None)
    summary = sweep_summary(table)
    report = dict(criteria={k: dict(op=op, threshold=limit) for k, (op, limit) in GATES.items()},
                  w_sha256=w_sha, bt_row_sha256=h0.array_digest(weights["bt"]),
                  trace_features=h0.read_json(out / "trace_feats/complete.json"),
                  h0_features=h0.read_json(run / "feats/complete.json"), operating_points=table, **summary)
    h0.save_json(out / "gates2.json", report)
    write_table(out / "gates2.md", table)
    if summary["bt_passing_biases"]:
        print(f"BT passes at bias {summary['bt_passing_biases']}. Refit is unnecessary.")
    elif summary["h0b_minus_best_bt"] is not None:
        print(f"H0b minus best BT + bias: {summary['h0b_minus_best_bt']}")
    return row is None or any(p["row"] == row and p["bias"] == bias and p["passed"] for p in table)


def require_write_gate(run, gate_report, bias, w_digest, bt_digest):
    if (gate_report.get("w_sha256") != w_digest or gate_report.get("bt_row_sha256") != bt_digest
            or gate_report.get("trace_features") != h0.read_json(run / "h0b/trace_feats/complete.json")
            or gate_report.get("h0_features") != h0.read_json(run / "feats/complete.json")):
        raise ValueError("gates2 provenance does not match the checkpoint row and features")
    for point in gate_report.get("operating_points", ()):
        if point["row"] == "h0b" and point["bias"] == bias and point["passed"] is True:
            flags = gate_flags(point["metrics"])
            if point["gates"] == flags and all(flags.values()):
                return
    raise ValueError(f"No matching H0b PASS in gates2 for RT_R_BIAS={bias:g}")


def write_h0b(run, base, bias):
    w, digest, anchor = h0.evaluated_row(run, base, h0b=True)
    report = h0.read_json(run / "h0b/gates2.json")
    require_write_gate(run, report, bias, digest, anchor)
    dest = run / "h0b/bt_h0b/final"
    h0.publish_checkpoint(base, dest, w, digest, metadata=dict(RT_R_BIAS=bias, variant="h0b"))
