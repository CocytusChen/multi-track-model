#!/usr/bin/env python3
"""Pair native streaming evaluations of a checkpoint and the fixed P2v2 init."""

from rtstream import paths as rtpaths

import argparse
import fcntl
import gzip
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from analysis.exp02 import p3_metrics

CELLS = {
    "gsm8k": ("rt_p3/final_tests/specs_ret_gsm8k.jsonl", None,
              "p3_metrics.answer_accuracy with or_spoken=True (GSM8K gold answer)"),
    "corr": ("rt_p3/final_tests/specs_ret_t7.jsonl", None,
             "p3_metrics.answer_accuracy with or_spoken=True (corrected T7 gold answer)"),
    "dolly": ("rt_p3/final_tests/specs_ret_ifeval.jsonl", 300, "p3_metrics.ifeval_strict (all constraints on final reply)"),
    "null": ("p3v3/ami_heldout/specs_null_ami.jsonl", 300, "p3_metrics.null_behavior (position × semantics)"),
}
ANSWER_COMPONENTS = ("acc_orig", "acc_spoken")
NATIVE_ENV = dict(
    RT_V3="1", RT_V4="1", RT_V46="1", RT_SENT="punkt", RT_CLEAN5="1", RT_RELAYOUT2="1", RT_FINALREPLY="1",
    RT_ARM="A", RT_NOW_THINK="1", RT_STEP_TOPK="20", RT_CONTENT_T=os.environ.get("RT_NATIVE_CONTENT_T", "0"),
)
NATIVE_ARGS = ("--rule", "tsample", "--taus", "1.0", "--seed", "0", "--rule_seed", "0")
DUMP_NAME = f"tsample_c{NATIVE_ENV['RT_CONTENT_T']}_r1.0_seed0.jsonl"
THINKING_METRIC = "Rollout think_tokens: model tokens classified as think by p3_metrics.derive_kinds"


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def selected_specs(root, cell):
    relative, limit, _ = CELLS[cell]
    specs = [spec for spec in read_rows(root / relative) if spec["task"] == cell]
    if len(specs) < 2 or len({spec["id"] for spec in specs}) != len(specs):
        raise ValueError(f"{relative}: expected at least two items with unique IDs")
    if limit is not None and len(specs) > limit:
        indices = sorted(random.Random(0).sample(range(len(specs)), limit))
        specs = [specs[i] for i in indices]
    return specs


def native_dump(path):
    if path.is_file():
        return path
    if (path / "dump").is_dir():
        path = path / "dump"
    for name in (DUMP_NAME + ".gz", DUMP_NAME):
        candidate = path / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No native seed-0 dump in {path}")


def score_dump(path, specs, tok):
    from smodel.rl.episodes import stream_answer

    expected = {spec["id"]: spec for spec in specs}
    scores = {}
    for d in read_rows(native_dump(path)):
        spec = d["spec"]
        item = spec["id"]
        if item in scores or expected.get(item) != spec:
            raise ValueError(f"{path}: unexpected, changed or repeated spec {item}")
        d = p3_metrics.derive_kinds(d, tok)
        segments = p3_metrics.reply_segments(d, tok)
        reply = " ".join(s[2] for s in segments)
        row = dict(thinking=d["kinds"].count("think"))
        if spec["task"] == "dolly":
            row["correct"] = p3_metrics.ifeval_strict(d, tok, reply)
        else:
            _, answer_scores = p3_metrics.answer_accuracy(reply, spec, or_spoken=True)
            if spec["task"] == "null":
                _, _, row["correct"] = p3_metrics.null_behavior(
                    d, segments, answer_scores["acc"], stream_answer, tok=tok)
            else:
                row["correct"] = answer_scores["acc"]
                row.update({field: answer_scores[field] for field in ANSWER_COMPONENTS})
        scores[item] = row
    if scores.keys() != expected.keys():
        raise ValueError(f"{path}: missing {len(expected.keys() - scores.keys())} paired items")
    return scores


def decode(model, specs, dest, cell, a):
    dest.mkdir(parents=True)
    spec_path = dest / "specs.jsonl"
    with spec_path.open("w", encoding="utf-8") as handle:
        for spec in specs:
            handle.write(json.dumps(spec) + "\n")
    with (dest / "eval.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, "-m", "rtstream.eval.threshold_eval", "--model", str(model), "--specs", str(spec_path),
             "--tasks", cell, *NATIVE_ARGS, "--gpu_mem", str(a.gpu_mem), "--out", str(dest / "summary.json"),
             "--dump", str(dest / "dump")],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu, VLLM_CACHE_ROOT=str(a.out / "vllm_cache")),
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
                                     delete=False) as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(handle.name, path)


def init_scores(cell, specs, tok, model, a):
    # Null behavior also uses gold-answer accuracy in its before-opening cases.
    score_version = 2 if cell in p3_metrics.MATH_TASKS else 1
    key = hashlib.sha256(json.dumps(
        [score_version, str(model), NATIVE_ENV, NATIVE_ARGS, specs], sort_keys=True,
    ).encode()).hexdigest()
    path = a.init_cache / f"{cell}-{key}.json"
    with path.with_suffix(".lock").open("a") as lock:
        # Arms can share a cache. Publish only complete score rows and release the lock on exit.
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        source = a.gsm8k_init_dump if cell == "gsm8k" else None
        if source is None:
            source = a.out / "init" / cell
            decode(model, specs, source, cell, a)
        scores = score_dump(source, specs, tok)
        atomic_json(path, scores)
        return scores


def compare_cell(cell, init, ckpt):
    if init.keys() != ckpt.keys() or len(init) < 2:
        raise ValueError(f"{cell}: expected at least two matched item IDs")
    think_init = statistics.median(row["thinking"] for row in init.values())
    think_ckpt = statistics.median(row["thinking"] for row in ckpt.values())
    ratio = think_ckpt / think_init if think_init else (None if think_ckpt else 1.0)
    think_diff = statistics.median(ckpt[i]["thinking"] - init[i]["thinking"] for i in init)
    diffs = [int(ckpt[i]["correct"]) - int(init[i]["correct"]) for i in init]
    d = statistics.mean(diffs)
    half_width = 1.959963984540054 * statistics.stdev(diffs) / math.sqrt(len(diffs))
    ci = [d - half_width, d + half_width]
    reasons, fail_kind = [], []
    if abs(think_ckpt - think_init) > 0.30 * think_init:
        reasons.append("thinking median drift exceeds 30%")
        fail_kind.append("thinking")
    if ci[1] < 0:
        reasons.append("paired accuracy 95% CI lies below zero")
        fail_kind.append("accuracy")
    accuracy = dict(metric=CELLS[cell][2], init=statistics.mean(r["correct"] for r in init.values()),
                    ckpt=statistics.mean(r["correct"] for r in ckpt.values()), d=d, ci95=ci)
    if cell in ("gsm8k", "corr"):
        accuracy["acc"] = dict(init=accuracy["init"], ckpt=accuracy["ckpt"])
        for field in ANSWER_COMPONENTS:
            accuracy[field] = dict(init=statistics.mean(r[field] for r in init.values()),
                                   ckpt=statistics.mean(r[field] for r in ckpt.values()))
    return {
        "n": len(init),
        "thinking": dict(metric=THINKING_METRIC, init=think_init, ckpt=think_ckpt, ratio=ratio, paired_diff=think_diff),
        "accuracy": accuracy,
        "pass": not reasons,
        "reasons": reasons,
        "fail_kind": fail_kind,
    }


def run(a, root, tok):
    verdict_path = a.out / "verdict.json"
    if os.path.lexists(verdict_path):
        raise FileExistsError(verdict_path)
    a.init_cache.mkdir(parents=True, exist_ok=True)
    # RL end-of-turn pilot (3 Dec): --init names the RL init (arm S); the default stays the P2v2 1.7B of stage 1.
    model = getattr(a, "init", None) or root / "rt_p3/sft_P2v2x4_s0/final"
    init_only = getattr(a, "init_only", False)
    cells = {}
    for cell in a.cells:
        specs = selected_specs(root, cell)
        init = init_scores(cell, specs, tok, model, a)
        if init_only:
            continue
        dest = a.out / "checkpoint" / cell
        decode(a.ckpt, specs, dest, cell, a)
        cells[cell] = compare_cell(cell, init, score_dump(dest, specs, tok))
    if init_only:
        a.out.mkdir(parents=True, exist_ok=True)
        atomic_json(a.out / "init_cache_ready.json", {"init": str(model), "cells": a.cells})
    else:
        atomic_json(verdict_path, {"pass": all(row["pass"] for row in cells.values()), "cells": cells})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("gpu", help="assigned GPU ID for CUDA_VISIBLE_DEVICES")
    parser.add_argument("out", type=Path)
    parser.add_argument("--cells", default=",".join(CELLS), help="comma-separated cell names")
    parser.add_argument("--init_cache", type=Path, required=True)
    parser.add_argument("--gsm8k_init_dump", type=Path, default=os.environ.get("P5_GSM8K_INIT_DUMP"),
                        help="existing p5_gsm8k_check.sh p2v2_init directory, dump directory or dump file")
    parser.add_argument("--gpu_mem", type=float, default=0.5, help="vLLM GPU memory utilization (default 0.5)")
    parser.add_argument("--init", type=Path, default=None,
                        help="init model the checkpoint is paired against (default: the P2v2 1.7B, stage 1)")
    parser.add_argument("--init_only", action="store_true", help="populate the init cache without decoding a checkpoint")
    a = parser.parse_args()
    if a.init is not None:
        if not a.init.is_dir():
            parser.error("--init must be a model directory")
        if a.gsm8k_init_dump is not None:
            parser.error("--gsm8k_init_dump is a P2v2-init dump; do not combine it with --init")
    a.cells = a.cells.split(",")
    if set(a.cells) - CELLS.keys() or len(a.cells) != len(set(a.cells)):
        parser.error("--cells must list distinct names from " + ",".join(CELLS))
    if not a.gpu or "," in a.gpu or any(c.isspace() for c in a.gpu):
        parser.error("supply one assigned GPU ID")
    if not a.ckpt.is_dir():
        parser.error("CKPT must be a model directory")
    if a.init_only and a.init is None:
        parser.error("--init_only requires --init")
    if not 0 < a.gpu_mem <= 1:
        parser.error("--gpu_mem must be in (0, 1]")
    a.out = a.out.resolve()
    root = Path(rtpaths.root()) / "runs"
    tokenizer_path = root / "rt_base_markers"
    from rtstream.format import extend_tokenizer_ts, has_turnstate_tokenizer

    turnstate = has_turnstate_tokenizer(a.init or a.ckpt)
    if turnstate:
        NATIVE_ENV.update(RT_TS_GREEDY="1", RT_TS_SAMPLE="0", RT_TS_INJECT="")
    os.environ.update(NATIVE_ENV, RT_MODEL=str(tokenizer_path), CUDA_VISIBLE_DEVICES=a.gpu,
                      HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
    from langdetect import DetectorFactory
    from transformers import AutoTokenizer

    DetectorFactory.seed = 0
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    run(a, root, extend_tokenizer_ts(tok) if turnstate else tok)


if __name__ == "__main__":
    main()
