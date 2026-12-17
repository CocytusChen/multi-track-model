"""Step-zero N1d160 native policy gate. See scripts/rl_n1d160.sh."""
from rtstream import paths as rtpaths

import argparse
from decimal import Decimal, ROUND_CEILING
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import time

from .rl_scorer import correct

STATEMENT = "Tolerances were calibrated on this matched run; its passing is by construction, not evidence."
FIELDS = ("mean", "p999", "max", "share_gt_005", "max_rollout_abs_sum")
TERMS = ("split", "content")
G = 8
CONFIG = dict(n=G, T_c=.3, T_r=1., seed=160, content_seed=160, reward="parity")
MODEL = "runs/timing/b38/N1d160/final"


def save(path, data):
    with path.open("x") as f:
        print(json.dumps(data, indent=2, allow_nan=False), file=f)


def distribution(values):
    import numpy as np

    a = np.abs(values)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("Empty or nonfinite policy comparison")
    return dict(n=len(a), mean=float(a.mean()), p999=float(np.quantile(a, .999)), max=float(a.max()),
                share_gt_005=float((a > .05).mean()))


def measure(deltas):
    result = {}
    for term in TERMS:
        sums = [abs(math.fsum(row[term])) for row in deltas]
        result[term] = dict(distribution([v for row in deltas for v in row[term]]),
                            rollout_abs_sum=sums, max_rollout_abs_sum=max(sums))
    return result


def tolerance(value):
    x = Decimal(str(value)) * Decimal("1.5")
    return float(x.quantize(Decimal(1).scaleb(x.adjusted() - 1), rounding=ROUND_CEILING)) if x else 0.


def violations(stats, limits):
    return [f"{term}.{key}" for term in TERMS for key in FIELDS
            if stats[term][key] > limits[term][key]]


def reserve(root, rerun):
    gate = root / "gate"
    receipt = None
    if rerun is not None:
        if not rerun or Path(rerun).name != rerun or rerun in (".", ".."):
            raise ValueError("Invalid rerun name")
        receipt = json.loads((gate / "gate_receipt.json").read_text())
        if receipt["statement"] != STATEMENT:
            raise ValueError("Invalid calibration statement")
        for term in TERMS:
            for key in FIELDS:
                value = receipt["tolerances"][term][key]
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid frozen tolerance")
        gate = root / f"gate_{rerun}"
    if gate.is_symlink() or (gate.exists() and any(gate.iterdir())):
        raise FileExistsError(f"Refusing populated gate directory {gate}")
    gate.mkdir(parents=True, exist_ok=True)
    (gate / "STARTED").touch(exist_ok=False)
    return gate, receipt


def freeze(out, matched, config, frozen):
    if frozen is None:
        limits = {t: {k: tolerance(matched[t][k]) for k in FIELDS} for t in TERMS}
        receipt = dict(statement=STATEMENT, config=config, tolerances=limits, calibration=matched)
    else:
        if config != frozen["config"]:
            raise ValueError("Frozen gate inputs changed")
        receipt = frozen
    save(out / "gate_receipt.json", receipt)
    return receipt["tolerances"]


def feasibility(groups):
    if not groups or any(len(group) != G for group in groups):
        raise ValueError("Expected complete groups of eight")
    counts = [sum(group) for group in groups]
    mixed = statistics.mean(0 < n < G for n in counts)
    return dict(groups=len(groups), G=G, correct_by_group=counts, mean_correctness=statistics.mean(counts) / G,
                mixed_share=mixed, verdict="B_FEASIBLE" if mixed >= .25 else "B_WEAK")


def pool(storage, root):
    timing = [json.loads(line) for line in (storage / "runs/timing/b22/timing_mix/pool.jsonl").read_bytes().splitlines()]
    path = root / "math_train.jsonl"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != json.loads(path.with_suffix(".json").read_text())["sha256"]:
        raise ValueError("MATH train pool differs from its render manifest")
    math_rows = list(map(json.loads, raw.splitlines()))
    if any(not x["src"].startswith("math_train/") or x["set"] != "math_train" for x in math_rows):
        raise ValueError("Non-train MATH spec")
    gsm = [s for s in timing if s["task"] == "gsm8k" and s["src"].startswith("gsm8k_train/") and s["gold"]]
    rng = random.Random("rl_n1d160/gate")
    gs, ms = rng.sample(gsm, 17), rng.sample(math_rows, 17)
    specs = [*rng.sample(timing, 2), gs[0], ms[0]]
    extra = gs[1:] + ms[1:]
    if len({s["id"] for s in specs + extra}) != 36:
        raise ValueError("Duplicate gate specs")
    return specs, extra


def load_rows(out, name):
    with gzip.open(out / f"{name}.jsonl.gz", "rt") as f:
        return list(map(json.loads, f))


def compare(row, predicted, r_id):
    """Align by model position. Null marks a term absent from that action."""
    deltas = {t: [] for t in TERMS}
    listening = set(row["split"])
    positions = [i for i, role in enumerate(row["roles"]) if role == "model"]
    for pos, sampled, actual in zip(positions, row["policy_terms"], predicted, strict=True):
        if ((sampled[0] is not None) != (pos in listening) or
                (sampled[1] is None) != (pos in listening and row["ids"][pos] == r_id)):
            raise ValueError("Policy score mask mismatch")
        for t, worker, trainer in zip(TERMS, sampled, actual, strict=True):
            if worker is not None:
                deltas[t].append(trainer - worker)
    return deltas


def recompute(rows, model, tok, device="cuda"):
    import torch
    from .drivers.common import banned_ids
    from .p4_grpo import micro_batches, pad, split_mask, tempered_logprobs

    r_id = tok.convert_tokens_to_ids("<|rt_r|>")
    ban = banned_ids(tok)
    ordered = sorted(((row, i) for i, row in enumerate(rows)), key=lambda pair: len(pair[0]["ids"]))
    deltas = [None] * len(rows)
    for mb in micro_batches(ordered, 16384):
        ids = pad([d["ids"] for d, _ in mb], tok.pad_token_id, device)
        att = pad([[1] * len(d["ids"]) for d, _ in mb], 0, device)
        gen = pad([[int(x == "model") for x in d["roles"]] for d, _ in mb], 0, device)
        sp = pad([split_mask(d) for d, _ in mb], 0, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            decision, content = tempered_logprobs(model, ids, att, gen, sp, CONFIG["T_c"], CONFIG["T_r"],
                                                 r_id, ban, with_terms=True)
        # Keep the training forward (including autograd's SDPA dispatch), then
        # release the graph without ever running backward or taking an update.
        predictions = torch.stack((decision, content), dim=1).detach().split(gen[:, 1:].sum(1).tolist())
        del decision, content
        for (row, index), terms in zip(mb, predictions, strict=True):
            deltas[index] = compare(row, terms.tolist(), r_id)
    return deltas


def trainer(storage, out, phase, device="cuda"):
    import torch
    from .p4_grpo import load_policy, load_tokenizer

    tok = load_tokenizer(storage / MODEL)
    if phase == "score":
        rows = load_rows(out, "feasibility")
        if [r["gid"] for r in rows] != [i // G for i in range(32 * G)]:
            raise ValueError("Expected 32 ordered feasibility groups")
        scores = [[correct(r, tok) for r in rows[i:i+G]] for i in range(0, len(rows), G)]
        result = feasibility(scores)
        result["specs"] = [r["spec"]["id"] for r in rows[::G]]
        save(out / "feasibility.json", result)
        return
    model = load_policy(storage / MODEL, torch.float32)
    model.to(device).train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for name in (["matched"] if phase == "matched" else ["C1", "C2", "C3"]):
        os.environ["RL_SPLIT_FROM"] = "banned" if name == "C1" else "raw"
        rows = load_rows(out, "matched" if name == "C1" else name)
        deltas = recompute(rows, model, tok, device)
        stats = measure(deltas)
        if name == "C1":
            old = load_rows(out, "matched_deltas")
            effect = [abs(a-b) for d, ref in zip(deltas, old, strict=True)
                      for a, b in zip(d["split"], ref["split"], strict=True)]
        elif name != "matched":
            effect = [x for row in rows for x in row["pure_effect"]]
            if len(effect) != stats["content" if name == "C2" else "split"]["n"]:
                raise ValueError(f"Incomplete pure effect for {name}")
        if name != "matched":
            stats["pure_effect"] = distribution(effect)
            dump(out, name + "_pure", [effect])
        save(out / f"{name}_stats.json", stats)
        dump(out, name + "_deltas", deltas)


def dump(out, name, rows):
    with gzip.open(out / f"{name}.jsonl.gz", "xt", compresslevel=2) as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)


def report(out, stats, limits, speed, result):
    lines = ["# N1d160 step-zero native policy gate", "", STATEMENT, "",
             "All deltas are trainer minus worker in natural log units. The last column gives the maximum "
             "absolute signed sum across rollouts. Each stats file contains all 32 absolute sums.", "",
             "| Run | Term | n | Mean absolute | p99.9 | Max | Share above 0.05 | Max absolute sum |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, data in [("Frozen", limits), *stats.items()]:
        for term in TERMS:
            row = data[term]
            lines.append(f"| {name} | {term} | {row.get('n', '')} | " +
                         " | ".join(f"{row[k]:.7g}" for k in FIELDS) + " |")
    lines.append("")
    failures = violations(stats["matched"], limits)
    lines.append("**Matched FAIL** " + ", ".join(failures) if failures else "**Matched PASS**")
    for name in ("C1", "C2", "C3"):
        failed = violations(stats[name], limits)
        outcome = "FAIL on " + ", ".join(failed) if failed else "**BLIND SPOT**"
        pure = stats[name]["pure_effect"]
        lines += ["", f"{name} {outcome}. Same-prefix pure absolute effect over {pure['n']} affected-term "
                  f"observations had mean {pure['mean']:.6g}, p99.9 {pure['p999']:.6g}, maximum {pure['max']:.6g} "
                  f"and fraction {pure['share_gt_005']:.6g} above 0.05. See `{name}_pure.jsonl.gz`."]
    lines += ["", "C1 uses banned split logits on the matched dump. C2 uses the top-20 redraw. "
              "C3 truncates the split lookup to the top 20. A blind spot needs review before training."]
    lines += ["", f"GPU {speed['gpu']} with gpu_mem {speed['gpu_mem']}. Job wall {speed['wall_s']:.1f} s."]
    for name in ("matched", "legacy"):
        data = speed[name]
        lines.append(f"- {name} took {data['wall_s']:.2f} s at {data['rollouts_s']:.3f} rollouts/s "
                     f"and {data['model_tokens_s']:.1f} model tokens/s.")
    lines += ["", f"**{result['verdict']}** with {result['mean_correctness']:.2%} correct across 256 replies "
              f"and {result['mixed_share']:.2%} mixed groups. No reward settings changed."]
    with (out / "gate_report.md").open("x") as f:
        print("\n".join(lines), file=f)
    return not failures


def run(storage, rerun):
    from . import p4_worker as worker
    from .rl_sampler import CONTROL_WIDTH

    start = time.monotonic()
    root = storage / "runs/timing/rl_n1d160"
    specs, extra = pool(storage, root)
    config = dict(CONFIG, model=MODEL, specs_sha256=hashlib.sha256(
        json.dumps(specs + extra, sort_keys=True).encode()).hexdigest(), ids=[s["id"] for s in specs],
                  exact_r=True, content_draw="full", split_from="raw", control_k=20)
    model = storage / MODEL
    if json.loads((model / "DONE").read_text())["step"] != 160:
        raise ValueError("Expected N1d160")
    worker.native_policy()
    out, frozen = reserve(root, rerun)
    if frozen and frozen["config"] != config:
        raise ValueError("Frozen gate inputs changed")
    save(out / "inputs.json", dict(config=config, specs=specs, feasibility=extra))
    from transformers import AutoTokenizer
    from .drivers.steprule import StepRuleDriver
    from .format import Ids
    from .stable_tok import StableTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    markers, stok = Ids.of(tok), StableTokenizer(tok)
    mem = .45
    drv = StepRuleDriver(str(model), tok, markers, gpu_mem=mem, seed=0, max_logprobs=CONTROL_WIDTH)
    worker.instrument(drv)
    speed = dict(gpu=os.environ["GPUS"], gpu_mem=mem, device=subprocess.check_output(
        ["nvidia-smi", "-i", os.environ["GPUS"], "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"],
        text=True).strip())

    def draw(name):
        exact, full = name not in ("legacy", "C3"), name not in ("legacy", "C2")
        if exact:
            os.environ["RT_EXACT_R"] = "1"
        else:
            os.environ.pop("RT_EXACT_R", None)
        os.environ["RT_CONTENT_DRAW"] = "full" if full else "topk_redraw"
        worker.native_policy(control=name in ("C2", "C3", "legacy"))
        drv.record_policy = name != "legacy"
        req = dict(CONFIG, specs=extra if name == "feasibility" else specs)
        drv.llm.reset_prefix_cache()
        before = time.time()
        rows, end = worker.rollouts(req, 0, drv, tok, markers, stok, None)
        wall = end - before
        if [row["spec"]["id"] for row in rows] != [s["id"] for s in req["specs"] for _ in range(G)]:
            raise RuntimeError("Rollout group mismatch")
        count = sum(row["roles"].count("model") for row in rows)
        speed[name] = dict(rollouts=len(rows), model_tokens=count, wall_s=wall, rollouts_s=len(rows) / wall,
                           model_tokens_s=count / wall, exact=exact, content_draw=os.environ["RT_CONTENT_DRAW"])
        print(name, speed[name], flush=True)
        dump(out, name, rows)

    def evaluate(phase):
        subprocess.run([rtpaths.train_python(), "-m", "rtstream.rl_gate",
                        "--evaluate", phase, "--dir", out], check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="" if phase == "score" else os.environ["GPUS"]))

    draw("matched")
    evaluate("matched")
    stats = dict(matched=json.loads((out / "matched_stats.json").read_text()))
    limits = freeze(out, stats["matched"], config, frozen)
    # C1 shares the matched dump. Freeze before any control, including recomputation.
    for name in ("C2", "C3", "legacy"):
        draw(name)
    evaluate("controls")
    for name in ("C1", "C2", "C3"):
        stats[name] = json.loads((out / f"{name}_stats.json").read_text())
    draw("feasibility")
    evaluate("score")
    result = json.loads((out / "feasibility.json").read_text())
    speed["wall_s"] = time.monotonic() - start
    save(out / "throughput.json", speed)
    passed = report(out, stats, limits, speed, result)
    print((out / "gate_report.md").read_text())
    if not passed:
        raise SystemExit("Matched run exceeds frozen gate tolerances")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun")
    parser.add_argument("--evaluate", choices=("matched", "controls", "score"), help=argparse.SUPPRESS)
    parser.add_argument("--dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    base = Path(rtpaths.root())
    if args.evaluate:
        trainer(base, args.dir, args.evaluate)
    else:
        run(base, args.rerun)
