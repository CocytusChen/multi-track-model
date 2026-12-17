"""Fixed two-seed N1d160 MATH500 reference and paired checkpoint read."""
from rtstream import paths as rtpaths

import argparse
import gzip
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import numpy as np

from analysis.exp02 import loopflag_replylen as length, repeated_segments as rep
from analysis.exp02 import retention_r1_horizon as hz, retention_r1_judge as judge
from analysis.exp02.p3_retention import math500_docs
from rtstream.checkpoint import load_hf
from rtstream.format import has_turnstate_tokenizer
from rtstream.retention_r1_specs import make_spec

SPEC = "specs_math500.jsonl"
SHA = "ada4f5a972b3e22ace52c2a02f1ccdf360c555844afdd7262ad53e6fc1b1235d"
CUTS = ("30", "90")
SEEDS = (0, 1)
ROOT = Path(__file__).resolve().parents[2]
CODE = ["scripts/lib.sh", "scripts/math500_ref.sh", "scripts/retention_r1_stream_env.sh"]
CODE += [f"rtstream/{name}.py" for name in """
    retention_r1_specs p2_build teacher teacher_rules feature_stats arrival sentsplit stable_tok
    format machine checkpoint rl_sampler drivers/common drivers/event drivers/steprule
    drivers/threshold eval/threshold_eval p3_final_specs
""".split()]
CODE += [f"analysis/exp02/{name}.py" for name in """
    math500_ref math500_stream loopflag_replylen repeated_segments retention_r1_structure
    retention_r1_anchoring retention_r1_horizon retention_r1_judge p3_retention p3_metrics
""".split()]


def specs():
    docs = math500_docs()
    rows = [make_spec("math500", i, doc) for i, doc in enumerate(docs)]
    raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    if len(rows) != 500 or hz.digest(raw.encode()) != SHA:
        raise ValueError("Changed MATH500 speech specs")
    return rows, raw


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_hash(path, *, weights=True):
    files = {p.name: digest(p) for p in sorted(path.iterdir()) if p.is_file()
             and (weights or p.suffix != ".safetensors")}
    if weights and not any(k.endswith(".safetensors") for k in files):
        raise ValueError(f"No weights in {path}")
    return hz.digest(json.dumps(files, sort_keys=True).encode())


def rope(path):
    from transformers import AutoConfig

    config = load_hf(AutoConfig, path, local_files_only=True)
    saved = json.loads((path / "config.json").read_text())
    params = getattr(config, "rope_parameters", None) or {}
    theta = params.get("rope_theta", getattr(config, "rope_theta", None))
    scaling = params or getattr(config, "rope_scaling", None) or {}
    for source in (saved, saved.get("rope_parameters"), saved.get("rope_scaling")):
        if source and source.get("rope_theta", theta) != theta:
            raise ValueError("Inconsistent rope_theta")
    if theta is None or config.model_type != "qwen3":
        raise ValueError("Expected Qwen3 RoPE")
    for source in (saved.get("rope_parameters"), saved.get("rope_scaling")):
        if source and any(scaling.get(k) != v for k, v in source.items() if k != "rope_theta"):
            raise ValueError("Saved and effective RoPE scaling disagree")
    return dict(theta=theta, scaling=scaling)


def check_model(base, model):
    expected = rope(base)
    if rope(model) != expected or has_turnstate_tokenizer(model) != has_turnstate_tokenizer(base):
        raise ValueError("RoPE or turn-state registration mismatch")
    return expected


def settings(storage, base, effective):
    env = {k: v for k, v in os.environ.items() if (k.startswith(("RT_", "VLLM_")) or k == "NLTK_DATA")
           and k not in ("VLLM_RPC_BASE_PATH", "VLLM_CACHE_ROOT")}
    return dict(spec_sha256=SHA, env=env, rope=effective, reference_model_sha256=model_hash(base),
                tokenizer_sha256=model_hash(storage / "runs/rt_base_markers", weights=False),
                judge_sha256=model_hash(Path(rtpaths.model_snapshot(judge.T8))), code={k: digest(ROOT / k) for k in CODE},
                versions={k: version(k) for k in ("vllm", "torch", "transformers", "numpy", "tokenizers")})


def decode(model, out, seed):
    subprocess.run([sys.executable, "-m", "analysis.exp02.math500_stream", out if seed == 0 else "-",
                    "--model", model, "--specs", out / SPEC, "--rule", "tsample",
                    "--rule_seed", str(seed), "--seed", str(seed), "--taus", "1.0", "--gpu_mem", "0.5",
                    "--out", out / f"summary_{seed}.json", "--dump", out / "dump"], check=True)
    if seed == 0 and not (out / "projection.json").is_file():
        raise ValueError("Missing seed-zero cost projection")
    summary = json.loads((out / f"summary_{seed}.json").read_text())
    run = summary["runs"][f"tsample_c0_r1.0_seed{seed}"]
    if (summary["model"] != str(model) or summary["seed"] != seed or run["gsm8k"]["n"] != 500
            or run["rule_misses"] or digest(out / SPEC) != SHA):
        raise ValueError("Invalid MATH500 stream summary or specs")


def episodes(out, ordered, seed):
    with gzip.open(out / f"dump/tsample_c0_r1.0_seed{seed}.jsonl.gz", "rt") as f:
        for sp, row in zip(ordered, map(json.loads, f), strict=True):
            log = row["rule_log"]
            main_last = max(a[0] for a in row["arrivals"] if a[1] == 0)
            clocks = row["clock_at"]
            if (row["spec"] != sp or not row["done"] or not log.get("exact_r") or log["misses"]
                    or log.get("content_draw") != "full" or main_last != row["input_end"]
                    or not 0 <= row["clock"] - main_last <= hz.limit(90)
                    or len(clocks) != len(row["ids"]) or clocks != sorted(clocks) or clocks[-1] > row["clock"]):
                raise ValueError(f"Invalid episode {seed}/{sp['id']}")
            yield dict(row, main_last=main_last)


def collect(row, seed, parser, tok, requests):
    sp = row["spec"]
    _, spans, _ = parser.split(row["ids"], row["roles"], indices=True)
    starts = [(i, max(0, row["clock_at"][span[0]] - row["main_last"]) / 50)
              for i, span in enumerate(spans) if span]
    selected = {}
    for cut in CUTS:
        pick = next(((i, t) for i, t in reversed(starts) if t <= int(cut)), None)
        if pick is None:
            selected[cut] = None
            continue
        i, t = pick
        key = f"{sp['id']}/{seed}/{i}"
        if key not in requests:
            text = rep.decode(tok, [row["ids"][j] for j in spans[i]])
            requests[key] = dict(id=key, problem=sp["text"], gold=sp["gold"], reply=text,
                                 start_s=t, no_answer=None if text else "empty_reply")
        selected[cut] = key
    counts, _ = rep.score_item(rep.turns(row, parser, tok, timing=False), tok)
    # Match RL's missing t for a final opening without any content.
    return dict(id=sp["id"], seed=seed, selected=selected, final_s=starts[-1][1] if spans and spans[-1] else None,
                heavy=counts[rep.PRIMARY] >= 3, **length.lengths(row, parser, tok))


def summarize(rows):
    times = [r["final_s"] for r in rows if r["final_s"] is not None]
    return dict(n=len(rows), accuracy_pct={c: 100 * sum(r["correct"][c] for r in rows) / len(rows) for c in CUTS},
                median_final_s=median(times) if times else None, missing_final=len(rows)-len(times),
                heavy=rep.item_rate(sum(r["heavy"] for r in rows), len(rows)),
                **{"p95_" + k: length.distribution([r["all_" + k] for r in rows])[1] for k in ("chars", "seconds")})


def score(rows, requests, out):
    scored, summary = judge.evaluate(list(requests.values()), max_model_len=24576)
    verdicts = {r["id"]: r["judge_verdict"] for r in scored}
    if verdicts.keys() != requests.keys() or len(scored) != len(requests):
        raise ValueError("Incomplete judge output")
    hz.write(out / "judged.jsonl", hz.json_lines(scored))
    for row in rows:
        row["correct"] = {c: verdicts.get(key) == "CORRECT" for c, key in row["selected"].items()}
    return dict(rows=rows, judge=summary, pooled=summarize(rows),
                by_seed={str(s): summarize([r for r in rows if r["seed"] == s]) for s in SEEDS})


def indexed(rows, ids):
    result = {(r["id"], r["seed"]): r for r in rows}
    if (len(result) != len(rows) or set(result) != {(i, s) for i in ids for s in SEEDS}
            or any(type(r["correct"][c]) is not bool for r in rows for c in CUTS)):
        raise ValueError("Expected complete paired boolean outcomes")
    return result


def margins(ref, ids):
    result = {}
    for c in CUTS:
        n = len(ids)
        p = sum(ref[i, 0]["correct"][c] != ref[i, 1]["correct"][c] for i in ids) / n
        se = 100 * math.sqrt(p / n)
        result[c] = dict(n=n, p_d=p, se_pp=se, delta_pp=2.80 * se)
    return result


def paired_time(candidate, ref):
    diffs = []
    for i, seed in sorted(ref):
        if seed != 0:
            continue
        times = [(candidate[i, s]["final_s"], ref[i, s]["final_s"]) for s in SEEDS]
        if all(a is not None and b is not None for a, b in times):
            diffs.append(sum(a - b for a, b in times) / len(times))
    if not diffs:
        return dict(complete_items=0, mean_difference_s=None, ci95_s=None)
    rng = np.random.default_rng(0)
    means = rng.choice(diffs, (rep.DRAWS, len(diffs))).mean(axis=1)
    return dict(complete_items=len(diffs), mean_difference_s=sum(diffs) / len(diffs),
                ci95_s=np.percentile(means, [2.5, 97.5]).tolist())


def compare(candidate, ref, limits):
    def flags(arm, cut):
        return {("math500", s, i): r["correct"][cut] if cut else r["heavy"] for (i, s), r in arm.items()}

    if candidate.keys() != ref.keys():
        raise ValueError("Unpaired candidate")
    results = {}
    for c in CUTS:
        pair = rep.paired(flags(candidate, c), flags(ref, c), seed="math500/rl_vs_n1d160")
        bound = limits[c]["delta_pp"]
        results[c] = dict(difference_pp=pair["difference_pp"], ci95_pp=pair["id_block_ci95_pp"],
                          delta_pp=bound, noninferior=pair["id_block_ci95_pp"][0] > -bound)
    heavy = rep.paired(flags(candidate, None), flags(ref, None), seed="repetition/rl_vs_n1d160")
    return dict(deadlines=results, noninferior=all(r["noninferior"] for r in results.values()),
                heavy=heavy, heavy_up=heavy["ci95_pp"][0] > 0, draws=rep.DRAWS,
                final_time=paired_time(candidate, ref))


def receipt(out, config):
    return dict(settings=config, files={k: digest(out / k) for k in (SPEC, "reference.json", "margins.json")})


def verify(refdir, config, ids):
    saved = json.loads((refdir / "receipt.json").read_text())
    if saved != receipt(refdir, config) or saved["files"][SPEC] != SHA:
        raise ValueError("Reference receipt mismatch")
    ref = indexed(json.loads((refdir / "reference.json").read_text())["rows"], ids)
    limits = json.loads((refdir / "margins.json").read_text())
    if limits != margins(ref, ids):
        raise ValueError("Reference margins mismatch")
    return ref, limits


def run(storage, model, refdir, out):
    from transformers import AutoTokenizer

    base = (storage / "runs/timing/b38/N1d160/final").resolve(strict=True)
    model = model.resolve(strict=True)
    if (refdir is None) != (base == model):
        raise ValueError("Reference requires N1d160 and candidate requires a distinct model")
    ordered, raw = specs()
    hz.write(out / SPEC, raw)
    ids = [sp["id"] for sp in ordered]
    config = settings(storage, base, check_model(base, model))
    if refdir is not None:
        ref, limits = verify(refdir, config, ids)
    tok = AutoTokenizer.from_pretrained(storage / "runs/rt_base_markers", local_files_only=True)
    parser = rep.Segments(tok)
    rows, requests = [], {}
    for seed in SEEDS:
        decode(model, out, seed)
        for row in episodes(out, ordered, seed):
            rows.append(collect(row, seed, parser, tok, requests))
    result = score(rows, requests, out)
    arm = indexed(rows, ids)
    if refdir is None:
        hz.write(out / "reference.json", hz.json_text(result))
        hz.write(out / "margins.json", hz.json_text(margins(arm, ids)))
        hz.write(out / "receipt.json", hz.json_text(receipt(out, config)))
    else:
        hz.write(out / "candidate.json", hz.json_text(dict(result, model=str(model), settings=config,
                                                          reference_receipt=digest(refdir / "receipt.json"))))
        hz.write(out / "comparison.json", hz.json_text(compare(arm, ref, limits)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--reference", type=Path)
    args = ap.parse_args()
    run(Path(rtpaths.root()), args.model, args.reference, args.out)
