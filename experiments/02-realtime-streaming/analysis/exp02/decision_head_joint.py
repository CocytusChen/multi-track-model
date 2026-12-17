"""Refit the frozen L21 head and evaluate the B35 joint decision heads."""

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_hf

import argparse
from collections import Counter, defaultdict
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

from analysis.exp02 import decision_head as h0, decision_head_arrival as arrival
from analysis.exp02 import decision_head_arrival_index as idx, decision_head_h1_fit as h1_fit
from analysis.exp02 import decision_head_h1b as h1b, decision_head_h1b_tags as tags
from analysis.exp02 import decision_head_layer_extract as lx, decision_head_trace as b33
from analysis.exp02.rl_eot_calibration import rows
from rtstream.decision_head_h1 import DecisionMLP, load_head
from smodel.joint_head_data import COHORT_SIZES
from smodel.train_joint_head import TAPS, decoder_states, run_arm, save_head

REFERENCES = ("Frozen BT A", "Frozen BT B", "B34d oracle")
SOURCES = ("rollout", "export")
METRICS = ("too_early", "mid", "post_r_wake", "auc", "reopen_pct", "too_late")
RESTRICTED_GATE_ARMS = ("A_rq", "A_mixu", "A_rqb")
DIAGNOSTIC_LABEL = "diagnostic, not a qualification"
POSITION_KEYS = ("index", "clock", "target")
EXTRACTION_KEYS = (*idx.KEYS, "target")
EXTRACTION_ATTENTION = "sdpa"


def refit(args):
    features = arrival.Features(args)
    features.require("L21", False)
    split = h0.read_json(args.run / "h1b/fit_cap/episode_counts.json")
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
        raise ValueError("L21 episode split differs from B34d")
    metadata = dict(arm="hidden", h1b_arm="mlp-hidden", tap="L21", inputs=features.width,
                    features=features.job, arrival_manifest_sha256=features.digest)

    def inputs(path, arm):
        with np.load(path, allow_pickle=False) as frozen:
            hidden, _, _ = features.activation(int(path.stem), frozen, "L21", False)
        return lambda keep: (torch.from_numpy(hidden[keep].astype(np.float32)), None)

    args.overdue_loss, args.episode_norm = "cap", "none"
    dest = args.out / "init_L21"
    report = dest / "report.json"
    if report.is_file() and h0.read_json(report)["complete"]:
        saved = torch.load(dest / "head.pt", map_location="cpu", weights_only=True)
        if any(saved.get(k) != v for k, v in metadata.items()):
            raise ValueError("Existing L21 refit has different metadata")
        return
    torch.manual_seed(0)
    h1b.fit_head(args, DecisionMLP(features.width), "mlp-hidden", shards, counts, dest, metadata,
                 read_inputs=inputs)



def heldout_identity(batch):
    columns = defaultdict(list)
    for row in batch:
        for pos in row["positions"]:
            for key in POSITION_KEYS:
                columns[key].append(pos[key])
            for key in ("source", "item", "split"):
                columns[key].append(row[key])
    return {key: np.asarray(columns[key], dtype=np.int64 if key in POSITION_KEYS else str)
            for key in EXTRACTION_KEYS}


def read_activations(path, expected, width):
    with np.load(path, allow_pickle=False) as data:
        idx.assert_join(expected, data, EXTRACTION_KEYS)
        hidden = data["h"]
    if hidden.dtype != np.float16 or hidden.shape != (len(expected["index"]), width):
        raise ValueError(f"Invalid B35 activations in {path}")
    return hidden


def read_native(path, expected):
    with np.load(path, allow_pickle=False) as data:
        idx.assert_join(expected, data, EXTRACTION_KEYS)
        z = data["z_native"]
    if z.dtype != np.float32 or z.shape != (len(expected["index"]),) or not np.isfinite(z).all():
        raise ValueError(f"Invalid native logits in {path}")
    return z


def b38_suffix(arm=None):
    checkpoint = os.getenv("B38_CKPT")
    if not checkpoint or arm == "BT":
        return ""
    if not re.fullmatch(r"step[1-9][0-9]*", checkpoint):
        raise ValueError("Expected B38_CKPT=stepN")
    return "_" + checkpoint


def job_suffix(job):
    return f"_step{job['checkpoint_step']}" if "checkpoint_step" in job else ""


def checkpoint_name(suffix):
    return "ckpt" + suffix if suffix else "final"


def native_job(args, original, arm, *, final=False):
    root = args.out / arm
    suffix = "" if final else b38_suffix(arm)
    base = args.base if arm == "BT" else root / checkpoint_name(suffix)
    if arm != "BT" and (not (root / "DONE").is_file() or (root / "STOPPED_CE.json").exists()
                        or (root / "head.pt").exists() or h0.read_json(root / "run_info.json")["native"] != arm):
        raise ValueError(f"{arm} requires complete head-free training and a clear CE guard")
    job = dict(features=original, manifest_sha256=original["manifest_sha256"], shards=original["shards"],
               tap="last", native=arm, model_sha256=h0.sha256(base / "model.safetensors"),
               checkpoint_receipt_sha256=h0.sha256(base / "DONE"))
    if suffix:
        step = int(suffix.removeprefix("_step"))
        receipt = h0.read_json(base / "DONE")
        info = h0.read_json(root / "run_info.json")
        if (step not in info["saved_steps"] or receipt["step"] != step or receipt["model_sha256"] != job["model_sha256"]
                or any(receipt[k] != info[k] for k in ("data_sha256", "positions_sha256"))):
            raise ValueError(f"{arm} checkpoint differs from its training receipts")
        job["checkpoint_step"] = step
    return job


def diagnostic_directory(args, path):
    from smodel.joint_head_native import QUERIES

    dest = path.resolve()
    if dest == args.out.resolve() or any(dest.is_relative_to((args.out / arm).resolve()) for arm in ("BT", *QUERIES)):
        raise ValueError("Diagnostic output must be separate from official B38 directories")
    return dest


def stopped_job(args, original, arm):
    root = args.out / arm
    receipt = root / "STOPPED_CE.json"
    weights = root / "final/model.safetensors"
    if (arm == "BT" or (root / "head.pt").exists() or not receipt.is_file()
            or not weights.is_file() or not (root / "train_log.jsonl").is_file()):
        raise ValueError("Diagnostic extraction requires STOPPED_CE.json, final model weights and train_log.jsonl")
    stop = h0.read_json(receipt)
    if stop.get("stopped") is False or not isinstance(stop.get("step"), int) or stop["step"] <= 0:
        raise ValueError("Invalid STOPPED_CE.json step")
    return dict(features=original, manifest_sha256=original["manifest_sha256"], shards=original["shards"],
                tap="last", native=arm, model_sha256=h0.sha256(weights), diagnostic=True, label=DIAGNOSTIC_LABEL,
                stopped_step=stop["step"], stopped_ce_sha256=h0.sha256(receipt))


def extraction_job(args, original, arm):
    root, tap = args.out / arm, TAPS[run_arm(arm)]
    if not (root / "final/DONE").is_file() or not (root / "DONE").is_file() or (root / "STOPPED_CE.json").exists():
        raise ValueError(f"B35 {arm} must finish training and clear the CE guard before extraction")
    return dict(features=original, manifest_sha256=original["manifest_sha256"], shards=original["shards"],
                tap=tap, head_sha256=h0.sha256(root / "head.pt"),
                checkpoint_receipt_sha256=h0.sha256(root / "final/DONE"))


@torch.inference_mode()
def extract(args, *, native=False, diagnostic_out=None):
    root, arm = args.out / args.arm, args.arm
    suffix = b38_suffix(arm) if native else ""
    diagnostic = diagnostic_out is not None
    if diagnostic:
        if not native:
            raise ValueError("Stopped extraction requires native mode")
        dest = diagnostic_directory(args, diagnostic_out)
        if dest.exists() and any(p.is_symlink() for p in dest.iterdir()):
            raise ValueError("Unexpected symlink in diagnostic output")
    else:
        dest = root / ("native_feats" + suffix if native else "feats")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("The extraction requires exactly one caller-assigned GPU")
    # User rule (12 Dec): start >= 30 GiB, hard floor 25. Defaults keep the B35 guard (31).
    lx.disk_guard(args.out, min_gib=int(os.environ.get("JOINT_EXTRACT_LAUNCH_GIB", 31)))
    frozen_job = h1_fit.feature_manifest(args.run, args.base)
    if diagnostic:
        job = stopped_job(args, frozen_job, arm)
    else:
        job = native_job(args, frozen_job, arm) if native else extraction_job(args, frozen_job, arm)
    summary = root / (f"native_extraction{suffix}.json" if native else "extraction.json")
    if diagnostic:
        summary = dest / "extraction.json"
    extract_shards(args, job, dest, summary, native=native)


def extraction_model(base, dtype, device):
    from transformers import AutoModelForCausalLM

    return load_hf(AutoModelForCausalLM, base, dtype=dtype, local_files_only=True,
                                               attn_implementation=EXTRACTION_ATTENTION).to(device).eval()


def extract_trace(model, row, tap, weight, *, projection=None):
    """Teacher force once, then project just the selected causal states for native extraction."""
    from smodel.joint_head_native import native_logits

    ids = torch.tensor([row["ids"]], device=model.device)
    indices = torch.tensor([p["index"] - 1 for p in row["positions"]], device=model.device)
    _, hidden = decoder_states(model, dict(input_ids=ids, attention_mask=None), tap)
    states = hidden[0].index_select(0, indices)
    if weight is None:
        return states.to(torch.float16)
    if projection is None:
        projection = native_logits
    return projection(lambda h: torch.nn.functional.linear(h, weight), states)


@torch.inference_mode()
def extract_shards(args, job, dest, summary, *, native, model=None, before_write=None, heldout=None):
    """Share the exact frozen join, decoder taps, projection and files with live training."""
    frozen_job = job["features"]
    manifest = args.run / "positions.jsonl.gz" if heldout is None else heldout
    if h0.sha256(manifest) != job["manifest_sha256"]:
        raise ValueError("Positions manifest differs from the frozen B34 extraction")
    width = h0.read_json(args.base / "config.json")["hidden_size"]
    if before_write:
        before_write()
    dest.mkdir(parents=True, exist_ok=True)
    h0.extraction_manifest(dest, job)
    weight = None
    seen, extracted = Counter(), 0
    paths = (h1_fit.feature_paths(args.run, frozen_job) if heldout is None else
             [dest / f"{i:03d}.npz" for i in range(job["shards"])])
    batches = h0.chunks((r for r in rows(manifest) if r["positions"]), frozen_job["shard_rows"])
    for frozen_path, batch in zip(paths, batches, strict=True):
        start = time.monotonic()
        selected = [r for r in batch if r["split"] == "heldout"]
        seen.update(r["source"] for r in selected)
        identity = heldout_identity(selected)
        if heldout is None:
            with np.load(frozen_path, allow_pickle=False) as frozen:
                keep = frozen["split"] == "heldout"
                idx.assert_join({k: frozen[k][keep] for k in EXTRACTION_KEYS}, identity, EXTRACTION_KEYS)
        extracted += len(identity["index"])
        path = dest / frozen_path.name
        if path.exists():
            if native:
                read_native(path, identity)
            else:
                read_activations(path, identity, width)
            continue
        if not before_write:
            available = lx.disk_guard(args.out, min_gib=int(os.environ.get("JOINT_EXTRACT_SHARD_GIB", 31)))
        if model is None:
            base = args.base if native and args.arm == "BT" else args.out / args.arm / checkpoint_name(job_suffix(job))
            model = extraction_model(base, torch.bfloat16, "cuda")
            if model.config.hidden_size != width or len(model.model.layers) != 28:
                raise ValueError("Expected the trained 28-block BT architecture")
        if native and weight is None:
            # The input embeddings are tied. Keep their BF16 decoder copy intact.
            weight = model.lm_head.weight.float()
        parts = [extract_trace(model, row, job["tap"], weight).cpu().numpy() for row in selected]
        empty = np.empty(0, dtype=np.float32) if native else np.empty((0, width), dtype=np.float16)
        values = np.concatenate(parts) if parts else empty
        tmp = path.with_suffix(".npz.tmp")
        if before_write:
            available = before_write()
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **({"z_native": values} if native else {"h": values}), **identity)
        if native:
            read_native(tmp, identity)
        tmp.replace(path)
        print(f"{path.name} traces={len(selected)} positions={len(values)} df_gib={available} "
              f"wall={time.monotonic() - start:.1f}", flush=True)
    if seen != (COHORT_SIZES if heldout is None else frozen_job["row_counts"]):
        raise ValueError(f"Wrong held-out trace counts: {dict(seen)}")
    if before_write:
        before_write()
    h0.save_json(dest / "complete.json", job)
    if before_write:
        before_write()
    h0.save_json(summary, dict(job, traces=seen, positions=extracted))


def completed_extraction(args, original, arm, *, native=False, final=False):
    suffix = b38_suffix(arm) if native and not final else ""
    root = args.out / arm / ("native_feats" + suffix if native else "feats")
    complete = root / "complete.json"
    if not complete.is_file():
        return None
    job = native_job(args, original, arm, final=final) if native else extraction_job(args, original, arm)
    if h0.read_json(complete) != job or h0.read_json(root / "manifest.json") != job:
        raise ValueError(f"The trained {arm} feature receipt differs from the checkpoint")
    return job


def score_logits(args, features, jobs, *, position_manifest=None, references=None, native=False, native_dirs=None):
    out, run = args.out, args.run
    frozen, oracle = run / "h1b/fit_cap", run / "h1b/fit_cap/oracle-timing/head.pt"
    if references is None:
        references = {"Frozen BT A": frozen / "mlp-hidden/head.pt", "Frozen BT B": out / "init_L21/head.pt",
                      "B34d oracle": oracle}
    paths = dict(references)
    if not native:
        paths.update({f"Trained {arm}": out / arm / "head.pt" for arm in jobs})
    heads = {}
    for label, path in paths.items():
        if label == "B34d oracle":
            saved = torch.load(path, map_location="cpu", weights_only=True)
            head = DecisionMLP(saved["inputs"])
            head.load_state_dict(saved["state_dict"])
        else:
            head, saved = load_head(path)
        tap = jobs[path.parent.name]["tap"] if label.startswith("Trained ") else (
            "L21" if label == "Frozen BT B" else "last")
        if saved.get("tap", "last") != tap or saved["inputs"] != features.width + 10 * (label == "B34d oracle"):
            raise ValueError(f"Unexpected tap or width at {path}")
        if label in references and (saved["features"] != features.job or saved["overdue_loss"] != "cap"
                                     or saved["episode_norm"] != "none"):
            raise ValueError(f"Incompatible frozen reference at {path}")
        heads[label] = head.eval()
    if "Frozen BT B" in references:
        features.require("L21", False)
    verified = h0.read_json(run / "h1b/tags/manifest.json")["b34"]
    if verified["features"] != features.job:
        raise ValueError("The corrected gate tags differ from B34")
    manifest_batches = [None] * len(features.paths)
    if position_manifest is not None:
        if h0.sha256(position_manifest) != features.job["manifest_sha256"]:
            raise ValueError("Positions manifest differs from the frozen B34 extraction")
        manifest_batches = h0.chunks((r for r in rows(position_manifest) if r["positions"]), features.job["shard_rows"])
    columns, logits = defaultdict(list), defaultdict(list)
    for shard, (path, batch) in enumerate(zip(features.paths, manifest_batches, strict=True)):
        with np.load(path, allow_pickle=False) as frozen:
            keep = np.flatnonzero(frozen["split"] == "heldout")
            identity = {k: frozen[k][keep] for k in EXTRACTION_KEYS}
            if batch is not None:
                heldout = [row for row in batch if row["split"] == "heldout"]
                idx.assert_join(identity, heldout_identity(heldout), EXTRACTION_KEYS)
                position_types = np.array([p["type"] for row in heldout for p in row["positions"]], dtype=str)
                if not np.array_equal(frozen["type"][keep], position_types):
                    raise ValueError(f"Position type mismatch in {path}")
                columns["type"].append(position_types)
                columns["position_type"].append(np.asarray(
                    [p["position_type"] for row in heldout for p in row["positions"]], dtype=np.int64))
            joined = tags.read_tags(run / "h1b", "b34", shard, frozen, verified["shards"][shard])
            for key in (*h1_fit.GATE_KEYS, "source"):
                columns[key].append(frozen[key][keep])
            for key, values in joined.items():
                columns[key].append(values[keep])
            if native:
                # Identity scoring on the same held-out rows and corrected tags as B35e.
                columns["index"].append(identity["index"])
                for arm in jobs:
                    directory = (native_dirs or {}).get(arm, out / arm / ("native_feats" + job_suffix(jobs[arm])))
                    z = read_native(directory / path.name, identity)
                    logits[arm].append(z.astype(np.float64))
                continue
            last = frozen["h"][keep].astype(np.float32)
            inputs = dict.fromkeys(references, last)
            if "Frozen BT B" in references:
                middle, _, _ = features.activation(shard, frozen, "L21", False)
                inputs["Frozen BT B"] = middle[keep].astype(np.float32)
            if "B34d oracle" in references:
                inputs["B34d oracle"] = np.concatenate((last, h1_fit.timing_features(frozen)[keep]), axis=1)
            for arm in jobs:
                hidden = read_activations(out / arm / "feats" / path.name, identity, features.width)
                inputs[f"Trained {arm}"] = hidden.astype(np.float32)
            for label, x in inputs.items():
                with torch.inference_mode():
                    z = torch.cat([heads[label](c) for c in torch.from_numpy(x).split(4096)])
                    logits[label].append(z.numpy().astype(np.float64))
        print(f"Scored held-out feature shard {shard + 1}/{len(features.paths)}", flush=True)
    return ({k: np.concatenate(v) for k, v in columns.items()},
            {k: np.concatenate(v) for k, v in logits.items()}, paths)


def operating_points(points):
    rollout = sorted((p for p in points if p["source"] == "rollout"), key=lambda p: p["bias"])
    chosen = next((p for p in rollout if p["passed"]), None)
    if chosen is None:
        chosen = b33.best_operating_point(rollout, arrival.GATES)
    wake_bias = next((p["bias"] for p in rollout if p["gates"]["post_r_wake"]), None)
    return chosen, wake_bias


def publish_folded(path, dest, tap, operating_point, features):
    head, _ = load_head(path)
    bias = operating_point["bias"]
    with torch.no_grad():
        head[-1].bias.add_(bias)
    save_head(dest, head, tap, bias=bias, passed=operating_point["passed"],
              features=features, head_sha256=h0.sha256(path))


def summary_text(reports, statuses, arms):
    def pair(points, bias, field):
        if bias is None:
            return "—"
        vals = {p["source"]: p["metrics"][field] for p in points if p["bias"] == bias}
        return " / ".join(h1b.cell(vals[source]) for source in SOURCES)

    lines = ["# B35 offline decision gates", "",
             "Every pair is held-out BT rollout / BT4 teacher. Biases are selected on BT rollouts.", "",
             "The first line in each metric cell uses the selected bias. The second uses the first "
             "rollout wake crossing.", "",
             "| Head | AUC | Post-R wake at b = 0 | Operating point | Bias | Too early % | Mid ×1.6 % | "
             "Post-R wake | Gate AUC | Reopen % | Too late % |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label in (*(f"Trained {arm}" for arm in arms), *REFERENCES):
        if label not in reports:
            lines.append(f"| {label} | — | — | {statuses[label]} | — | — | — | — | — | — | — |")
            continue
        report = reports[label]
        points, bias = report["operating_points"], report["selected_bias"]
        wake = report["first_post_r_bias"]
        fields = " | ".join(f"{pair(points, bias, field)}<br>{pair(points, wake, field)}" for field in METRICS)
        verdict = "Chosen (pass)" if report["passed"] else "Best (fail)"
        wake_label = f"{wake:+g}" if wake is not None else "—"
        lines.append(f"| {label} | {pair(points, 0, 'auc')} | {pair(points, 0, 'post_r_wake')} | "
                     f"{verdict}<br>First wake ≥ 0.7 | {bias:+g}<br>{wake_label} | {fields} |")
    return "\n".join(lines) + "\n"


def write_summary(out, reports, statuses, arms):
    (out / "summary.md").write_text(summary_text(reports, statuses, arms))


def summary_arms(out, selected=None):
    arms = set(TAPS)
    if selected is not None:
        run_arm(selected)
        if not (out / selected).is_dir():
            raise ValueError(f"No B35 arm directory {out / selected}")
        arms.add(selected)
    for root in out.iterdir():
        if root.is_dir() and (root / "DONE").is_file():
            try:
                run_arm(root.name)
            except ValueError:
                continue
            arms.add(root.name)
    return sorted(arms)


def gates(args):
    if args.arm in RESTRICTED_GATE_ARMS:
        from analysis.exp02.decision_head_restricted import evaluate_gates

        evaluate_gates(args.timing, args.arm)
        return
    arms = summary_arms(args.out, args.arm)
    # These arms select their operative operating points in the Check R sweep.
    arms = [arm for arm in arms if arm not in RESTRICTED_GATE_ARMS]
    features = arrival.Features(args)
    jobs = {}
    statuses = {}
    for arm in arms:
        job = completed_extraction(args, features.job, arm)
        if job is not None:
            jobs[arm] = job
        else:
            root = args.out / arm
            if (root / "STOPPED_CE.json").is_file():
                status = "CE guard stopped training"
            elif (root / "DONE_PARTIAL.json").is_file():
                status = "Partial run"
            elif (root / "DONE").is_file():
                status = "Awaiting extraction"
            else:
                status = "Awaiting GPU training and extraction"
            statuses[f"Trained {arm}"] = status
    data, logits, paths = score_logits(args, features, jobs)
    collection = h0.read_json(args.run / "collect.json")
    reports = {}
    for label, z in logits.items():
        arm = paths[label].parent.name
        tap = jobs[arm]["tap"] if arm in jobs else "L21" if label == "Frozen BT B" else "last"
        points = []
        for source in SOURCES:
            keep = data["source"] == source
            items = collection["heldout_items"][source]
            if set(data["item"][keep]) != set(items) or len(items) != COHORT_SIZES[source]:
                raise ValueError(f"Held-out score join differs for {source}")
            cohort = {k: v[keep] for k, v in data.items()}
            for bias in b33.BIAS_GRID:
                points.append(dict(row=label, arm=label, layer=tap, source=source,
                                   **arrival.score(cohort, z[keep], items, bias)))
        best, wake = operating_points(points)
        report = dict(head=str(paths[label]), head_sha256=h0.sha256(paths[label]), thresholds=arrival.GATES,
                      selected_bias=best["bias"], passed=best["passed"], first_post_r_bias=wake,
                      operating_points=points)
        reports[label] = report
        if args.arm is not None and arm != args.arm:
            continue
        if label.startswith("Trained ") or label == "Frozen BT B":
            root = paths[label].parent
            h0.save_json(root / "gates.json", report)
            status = f"{label} scored with the B34e gates. Rollout bias {best['bias']:+g}."
            rationale = "The lowest passing rollout bias wins. Without a pass, gate count and normalized miss rank the points."
            markdown = arrival.render(points, {label: best}, status).replace("# B34e gates", "# B35 gates")
            markdown = markdown.replace(
                "Best bias is selected on BT rollouts by gate count and normalized miss.", rationale)
            (root / "gates.md").write_text(markdown)
            if label.startswith("Trained "):
                publish_folded(paths[label], root / "head_folded.pt", tap, best, jobs[arm])
    write_summary(args.out, reports, statuses, arms)


def smoke(args):
    arm = args.arm or "A"
    if run_arm(arm) != "A":
        raise ValueError("The vLLM probability smoke requires an A (last-layer) run directory")
    from rtstream.vllm_decision_head_h1 import smoke as run_smoke

    root = args.out / arm
    original = h1_fit.feature_manifest(args.run, args.base)
    job = completed_extraction(args, original, arm)
    if job is None:
        raise ValueError("The trained A smoke requires completed extraction and CPU gates")
    os.environ["RT_DECISION_HEAD"] = str(root / "head_folded.pt")
    run_smoke(root, root / "final", job, positions_path=args.run / "positions.jsonl.gz")


def main():
    from smodel.joint_head_native import RERUNS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("refit", "extract", "gates", "smoke", "extract-native", "extract-heldout",
                                         "gates-native"))
    parser.add_argument("--arm-dir", type=Path, help="B38 native arm directory or the BT baseline")
    parser.add_argument("--diagnostic-stopped", action="store_true")
    parser.add_argument("--out", dest="diagnostic_out", type=Path, help="Separate stopped extraction directory")
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument("--diagnostic", type=Path, help="Score only this stopped extraction against BT")
    diagnostic.add_argument("--trajectory", choices=RERUNS, help="Score native training snapshots against BT")
    parser.add_argument("--bias-grid", type=float, nargs=3, metavar=("MIN", "MAX", "STEP"),
                        help="Native gate sweep, inclusive (default -4 7 0.25)")
    parser.add_argument("--arm", metavar="DIR", help="Arm directory, for example A, B, or A_cap")
    parser.add_argument("--run-root", type=Path, help="Override the trained run root for held-out extraction")
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    args = parser.parse_args()
    if args.bias_grid and args.phase != "gates-native":
        parser.error("--bias-grid requires gates-native")
    if args.diagnostic_stopped or args.diagnostic_out:
        if args.phase != "extract-native" or not args.diagnostic_stopped or not args.diagnostic_out:
            parser.error("Use extract-native --diagnostic-stopped and --out together")
    if args.diagnostic and args.phase != "gates-native":
        parser.error("--diagnostic requires gates-native")
    if args.trajectory and args.phase != "gates-native":
        parser.error("--trajectory requires gates-native")
    if args.phase == "extract" and args.arm is None:
        parser.error("Extraction requires an arm")
    if args.arm is not None:
        try:
            run_arm(args.arm)
        except ValueError as error:
            parser.error(str(error))
    if args.epochs < 1 or args.patience < 1:
        parser.error("Refit requires positive epochs and patience")
    args.timing = Path(rtpaths.root()) / "runs/timing"
    args.run = args.timing / "b34"
    args.base = args.timing / "b30/sft_bt_s0/final"
    if args.run_root and args.phase != "extract":
        parser.error("--run-root is for extraction only")
    args.out = args.run_root or args.timing / "b35"
    torch.set_num_threads(args.threads)
    if args.phase in ("extract-native", "extract-heldout", "gates-native"):
        from analysis.exp02 import timing_b38_gates as native

        args.out = args.timing / "b38"
        if args.phase == "gates-native":
            try:
                args.bias_grid = native.bias_grid(*args.bias_grid) if args.bias_grid else native.BIAS_GRID
            except ValueError as error:
                parser.error(str(error))
            if args.diagnostic:
                native.diagnostic_gates(args, args.diagnostic)
            elif args.trajectory:
                native.trajectory_gates(args, args.trajectory)
            else:
                native.gates(args)
        else:
            if args.arm_dir is None:
                parser.error(f"{args.phase} requires --arm-dir")
            args.arm = native.extraction_arm(args, args.arm_dir)
            if args.phase == "extract-heldout":
                from analysis.exp02.timing_b38_reopen import extract_heldout

                extract_heldout(args)
                return
            if not args.diagnostic_stopped:
                args.out.mkdir(parents=True, exist_ok=True)
            extract(args, native=True, diagnostic_out=args.diagnostic_out)
        return
    globals()[args.phase](args)


if __name__ == "__main__":
    main()
