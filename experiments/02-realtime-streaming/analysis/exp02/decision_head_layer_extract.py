"""Extract B34e Qwen3 block activations without changing the frozen B34 data."""

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_hf

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from analysis.exp02 import decision_head as h0, decision_head_arrival_index as idx
from analysis.exp02.rl_eot_calibration import rows

MIDDLE = ("L14", "L21")
DISK_MIN_GIB = 35
GIB = 1 << 30


def disk_guard(path=None, *, min_gib=DISK_MIN_GIB):
    path = path or rtpaths.root()
    output = subprocess.check_output(["df", "-BG", "--output=avail", path], text=True)
    label = output.splitlines()[-1].strip()
    if not label.endswith("G"):
        raise ValueError(f"Unrecognized df capacity: {label}")
    available = int(label[:-1])
    # df -BG rounds its display. Also check the underlying bytes at the boundary.
    if available < min_gib or shutil.disk_usage(path).free < min_gib * GIB:
        raise RuntimeError(f"Need {min_gib} GiB free before extracting a layer shard at {path}. df reports {label}.")
    return available


def layer_root(run, layer):
    return run / "h1b/layers" / ("feats_last_arrival" if layer == "last" else f"feats_{layer}")


def layer_job(arrival_job, digest, layer):
    return dict(features=arrival_job["features"], arrival_manifest_sha256=digest, layer=layer,
                hidden_state="final_norm" if layer == "last" else "decoder_block_output", dtype="float16")


def verify_layer_shard(data, frozen, index, width, *, extra_only=False):
    """Check primary order against B34 and supplement order against the arrival index."""
    extra_keys = tuple(f"extra_{k}" for k in idx.KEYS)
    idx.assert_join(index, data, extra_keys)
    extra = data["extra_h"]
    if extra.dtype != np.float16 or extra.shape != (len(index["extra_index"]), width):
        raise ValueError("Invalid supplemental layer features")
    if extra_only:
        return None, extra
    idx.assert_join(frozen, data)
    hidden = data["h"]
    if hidden.dtype != np.float16 or hidden.shape != (len(index["index"]), width):
        raise ValueError("Invalid primary layer features")
    return hidden, extra


def verify_layer_complete(run, arrival_job, digest, layer):
    path = layer_root(run, layer)
    expected = layer_job(arrival_job, digest, layer)
    if not (path / "complete.json").is_file():
        raise ValueError(f"Missing completed layer extraction at {path}")
    if h0.read_json(path / "manifest.json") != expected or h0.read_json(path / "complete.json") != expected:
        raise ValueError(f"Layer extraction metadata differs at {path}")
    return path


def extra_required(arrival_job):
    return any(s["extra_rows"] for s in arrival_job["shards"])


def extract_shard(model, batch, index, wanted, width, device):
    import torch

    primary, extra = defaultdict(list), defaultdict(list)
    collected = {}
    primary_select = extra_select = None

    def capture(layer):
        def hook(module, inputs, output):
            state = output[0] if isinstance(output, tuple) else output
            collected[layer] = (state[0].index_select(0, primary_select).to(torch.float16).cpu().numpy(),
                                state[0].index_select(0, extra_select).to(torch.float16).cpu().numpy())
        return hook

    with ExitStack() as stack, torch.inference_mode():
        for layer in wanted & set(MIDDLE):
            # Layer numbers are one-based transformer block outputs.
            handle = model.model.layers[int(layer[1:]) - 1].register_forward_hook(capture(layer))
            stack.callback(handle.remove)
        offset, extra_offset = 0, 0
        for row in batch:
            ids, positions = row["ids"], row["positions"]
            size = len(positions)
            end = offset + size
            if (not np.array_equal(index["index"][offset:end], [p["index"] for p in positions])
                    or not np.array_equal(index["clock"][offset:end], [p["clock"] for p in positions])
                    or any(not (index[k][offset:end] == row[k]).all() for k in ("source", "item", "split"))):
                raise ValueError(f"Position manifest and arrival join differ at {row['item']}")
            local = index["extra_row"][offset:end]
            extra_rows = np.unique(local[local >= 0])
            if not np.array_equal(extra_rows, np.arange(extra_offset, extra_offset + len(extra_rows))):
                raise ValueError(f"Noncontiguous extra positions for {row['item']}")
            extra_offset += len(extra_rows)
            offset = end
            if wanted == {"last"} and not len(extra_rows):
                continue
            primary_select = torch.as_tensor([p["index"] - 1 for p in positions], device=device)
            extra_select = torch.as_tensor(index["extra_index"][extra_rows] - 1, device=device)
            result = model.model(torch.tensor([ids], device=device), use_cache=False)
            for layer in wanted & set(MIDDLE):
                a, b = collected.pop(layer)
                primary[layer].append(a)
                extra[layer].append(b)
            if "last" in wanted:
                extra["last"].append(result.last_hidden_state[0].index_select(0, extra_select).to(
                    torch.float16).cpu().numpy())
        if offset != len(index["index"]) or extra_offset != len(index["extra_index"]):
            raise ValueError("Extraction did not consume every position")
    common = {f"extra_{k}": index[f"extra_{k}"] for k in idx.KEYS}
    for layer in sorted(wanted):
        data = dict(common, extra_h=np.concatenate(extra[layer]) if extra[layer] else np.empty((0, width), np.float16))
        if layer != "last":
            data.update((k, index[k]) for k in idx.KEYS)
            data["h"] = np.concatenate(primary[layer])
        yield layer, data


def extract(args):
    import torch
    from transformers import AutoModelForCausalLM

    run = args.run
    arrival = run / "h1b/arrival/index"
    metadata = arrival / "manifest.json"
    job = h0.read_json(metadata)
    digest = h0.sha256(metadata)
    frozen_job = job["features"]
    manifest = run / "positions.jsonl.gz"
    if (frozen_job != h0.read_json(run / "feats/complete.json")
            or frozen_job["manifest_sha256"] != h0.sha256(manifest)
            or frozen_job["bt_row_sha256"] != h0.array_digest(h0.bt_row(args.base))):
        raise ValueError("Feature, BT or position manifest provenance changed")
    layers = (*MIDDLE, "last") if extra_required(job) else MIDDLE
    width = h0.read_json(args.base / "config.json")["hidden_size"]
    dest = {layer: layer_root(run, layer) for layer in layers}
    for layer, path in dest.items():
        path.mkdir(parents=True, exist_ok=True)
        h0.extraction_manifest(path, layer_job(job, digest, layer))
    model = None
    written = 0
    batches = h0.chunks((r for r in rows(manifest) if r["positions"]), frozen_job["shard_rows"])
    for shard, batch in enumerate(batches):
        name = f"{shard:03d}.npz"
        paths = {layer: root / name for layer, root in dest.items()}
        wanted = {layer for layer, path in paths.items() if not path.exists()}
        if wanted and args.max_shards and written >= args.max_shards:
            return
        with np.load(run / "feats" / name, allow_pickle=False) as frozen:
            index = idx.read_index(arrival, job["shards"][shard], frozen)
            for layer in paths.keys() - wanted:
                with np.load(paths[layer], allow_pickle=False) as data:
                    verify_layer_shard(data, frozen, index, width, extra_only=layer == "last")
            if not wanted:
                continue
            start = time.monotonic()
            available = disk_guard()
            if model is None:
                if not torch.cuda.is_available():
                    raise RuntimeError("The extraction phase requires the caller's assigned GPU")
                model = load_hf(AutoModelForCausalLM,
                    args.base, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").to("cuda").eval()
                if len(model.model.layers) != 28:
                    raise ValueError("Expected the frozen 28-block BT")
            for layer, data in extract_shard(model, batch, index, wanted, width, "cuda"):
                verify_layer_shard(data, frozen, index, width, extra_only=layer == "last")
                path = paths[layer]
                tmp = path.with_suffix(".npz.tmp")
                with tmp.open("wb") as stream:
                    np.savez(stream, **data)
                tmp.replace(path)
        written += 1
        print(f"{name} rows={len(index['index'])} extra={len(index['extra_index'])} "
              f"prefix_tokens={sum(len(r['ids']) for r in batch)} available_gib={available} "
              f"wall_seconds={time.monotonic() - start:.1f}", flush=True)
    if shard + 1 != frozen_job["shards"]:
        raise ValueError("Unexpected extracted shard count")
    for layer, root in dest.items():
        h0.save_json(root / "complete.json", layer_job(job, digest, layer))
