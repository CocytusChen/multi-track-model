"""B35d CPU preparation, restricted BT refit and held-out comparisons."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from analysis.exp02 import decision_head as h0, decision_head_arrival as arrival
from analysis.exp02 import decision_head_check_r as check, decision_head_h1b as h1b
from analysis.exp02 import decision_head_joint as joint
from rtstream.decision_head_h1 import load_head
from smodel import joint_head_restricted as mix

INIT_LABEL = "Frozen BT A restricted refit"


def settings(timing):
    return SimpleNamespace(out=timing / "b35", run=timing / "b34", base=timing / "b30/sft_bt_s0/final")


def score(args, features, jobs, references, dest, *, raw_mid=False):
    start = time.monotonic()
    data, logits, paths = joint.score_logits(args, features, jobs, references=references,
                                            position_manifest=args.run / "positions.jsonl.gz")
    cohorts, items, types = check.query_cohorts(args.run, data)
    reports = check.sweep(cohorts, items, logits, paths, jobs)
    dest.mkdir(parents=True, exist_ok=True)
    result = dict(position_types=types, schedules=reports, operative_schedule="restricted",
                  manifest_sha256=features.job["manifest_sha256"], wall_seconds=time.monotonic() - start)
    h0.save_json(dest / "gates.json", result)
    experiment = "B35e" if raw_mid else "B35d"
    (dest / "gates.md").write_text(check.gates_markdown(result, title=f"{experiment} gate sweeps", raw_mid=raw_mid))
    (dest / "summary.md").write_text(check.summary_markdown(
        reports, title=f"{experiment} comparison with restricted gates operative", raw_mid=raw_mid))
    return reports


def refit(timing):
    args = settings(timing)
    features = arrival.Features(args)
    frozen = args.run / "h1b/fit_cap"
    parent = frozen / "mlp-hidden/head.pt"
    head, initial = load_head(parent)
    job = features.job
    if initial["arm"] != "hidden" or initial["features"] != job:
        raise ValueError("The frozen BT A checkpoint differs from the B34 features")
    dest = args.out / "init_A_restricted"
    metadata = dict(arm="hidden", h1b_arm="mlp-hidden", tap="last", inputs=initial["inputs"],
                    features=job, query="restricted", parent_sha256=h0.sha256(parent))
    receipt = dest / "report.json"
    if receipt.is_file() and h0.read_json(receipt)["complete"]:
        _, saved = load_head(dest / "head.pt")
        if any(saved.get(k) != v for k, v in metadata.items()):
            raise ValueError("Existing restricted refit has different metadata")
    else:
        split = h0.read_json(frozen / "episode_counts.json")
        validation = set(split["validation_items"])
        items = set()
        for shard in features.paths:
            with np.load(shard, allow_pickle=False) as data:
                items.update(np.unique(data["item"][data["split"] == "fit"]))
        side = {item: "validation" if item in validation else "fit" for item in items}
        shards = [(p, h1b.steps_for_shard(p, side, "cap", restricted=True)) for p in features.paths]
        counts = defaultdict(Counter)
        for _, groups in shards:
            for fold, episodes in groups.items():
                counts[fold].update(e.source for e in episodes)
        options = SimpleNamespace(overdue_loss="cap", episode_norm="none", epochs=8, patience=2)
        h1b.fit_head(options, head, "mlp-hidden", shards, counts, dest, metadata)
    if not (dest / "gates.json").is_file():
        score(args, features, {}, {INIT_LABEL: dest / "head.pt"}, dest)


def evaluate_gates(timing, arm="A_rq"):
    if arm not in joint.RESTRICTED_GATE_ARMS:
        raise ValueError(f"No restricted gate comparison for {arm}")
    args = settings(timing)
    features = arrival.Features(args)
    jobs = {name: joint.completed_extraction(args, features.job, name) for name in (arm, "A_cap_rb")}
    if any(job is None for job in jobs.values()):
        raise ValueError(f"Gates require completed held-out features for {arm} and A_cap_rb")
    frozen = args.run / "h1b/fit_cap"
    references = {"Frozen BT A": frozen / "mlp-hidden/head.pt", "B34d oracle": frozen / "oracle-timing/head.pt"}
    raw_mid = arm != "A_rq"
    dest = args.out / "b35e" / arm if raw_mid else args.out / "rq_eval"
    reports = score(args, features, jobs, references, dest, raw_mid=raw_mid)
    arm_root = args.out / arm
    label = f"Trained {arm}"
    h0.save_json(arm_root / "gates.json", dict(reports["restricted"][label], query="restricted",
                                              comparison=str(dest / "gates.json")))
    selected = {mode: {label: mode_reports[label]} for mode, mode_reports in reports.items()}
    experiment = "B35e" if raw_mid else "B35d"
    (arm_root / "gates.md").write_text(check.summary_markdown(
        selected, title=f"{experiment} {arm} gate comparison", raw_mid=raw_mid))


def report_mix(timing, *, fixture=False):
    root = timing / "b35"
    _, _, stats = mix.load_batches(root, fixture=fixture)
    capped = h0.read_json(root / "A_cap_rb/DONE")
    stats["baseline_capped_wall_seconds"] = capped["wall"]
    stats["projected_train_seconds"] = capped["wall"] * stats["padded_tokens"] / stats["base_padded_tokens"]
    h0.save_json(root / "rq_data" / ("mix_fixture.json" if fixture else "mix.json"), stats)
    print(stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("positions", "prepare", "refit", "gates", "mix"))
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--b31-fixture", action="store_true", help="Project a B31-only mix while the new dump runs")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    timing = Path(rtpaths.root()) / "runs/timing"
    if args.phase == "mix":
        report_mix(timing, fixture=args.b31_fixture)
    else:
        {"positions": mix.collect, "prepare": mix.prepare_base, "refit": refit, "gates": evaluate_gates}[args.phase](timing)


if __name__ == "__main__":
    main()
