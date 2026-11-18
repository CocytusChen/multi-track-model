"""Paired run-to-run noise from existing repeat runs of the same weights (no new runs for this).
Finds pairs of eval runs with the same model path and the same settings, and reports per pair the accuracy of each
run, the share of items that flip, and the paired SD of the difference, 100 * sd(x1 - x2) / sqrt(n) (items are
distinct prompts, so no clustering):
  ifeval     lm-eval retention runs (RUN/*/retention/ifeval_end_think/*/samples_*.jsonl): prompt-level strict;
             key = pretrained path, system instruction, generation kwargs
  math500    plain_eval records (RUN/*/math500/records.jsonl; model from math500.log): math_ok on the payload;
             key = model (records carry no sys prompt: check that both dirs ran under the same SYS)
  stream     streaming IFEval records_scored.jsonl (RUN/stream_ifeval_<sys>, RUN/*/stream_ifeval_<sys>; model from the
             .log): prompt-level strict, and empty final replies; key = model, sys from the dir name (a 20-item
             smoke run has its own name and is not paired)
Caps: the MATH500 / streaming pairs found differ in round or final cap (384 vs 1024, 2048 vs 4096), so a pair is
scored only on the items where no round was truncated or reached the smaller cap in either run: there
no cap bound, and the two runs differ by
decoding noise alone (a subset of easier items, so a mild underestimate). Scored on the items both runs share.
Usage: python -m analysis.stage_a.repeat_noise   (needs math_verify: the streaming-model venv)
"""

from __future__ import annotations

import collections
import glob
import json
import math
import os
import re
from turnstream.paths import lazy, ROOT

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
R = lazy("runs")


def _model_from_log(p):
    try:
        with open(p, errors="replace") as f:
            for line in f:
                m = re.search(r"'model': '([^']+)'", line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    return None


def _trunc(recs):
    """Items where a cap could have bound in either run of a pair: a truncated round, or a round at least as long as
    the smaller cap of the pairs found (final round 2048, other rounds 384), so the longer-cap run cannot have
    used room the shorter-cap run lacked."""
    return {r["eid"] for r in recs if any(t.get("truncated") for t in r["turns"])
            or r["turns"][-1].get("n_tok", 0) >= 2048 or any(t.get("n_tok", 0) >= 384 for t in r["turns"][:-1])}


def _keep(x, drop):
    return {k: v for k, v in x.items() if k not in drop}


def pair_stats(a: dict, b: dict) -> dict:
    ks = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in ks]
    n = len(d)
    mu = sum(d) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    return dict(n=n, acc_a=round(100 * sum(a[k] for k in ks) / n, 1), acc_b=round(100 * sum(b[k] for k in ks) / n, 1),
                flip=round(100 * sum(x != 0 for x in d) / n, 1), paired_sd=round(100 * sd / math.sqrt(n), 2))


def ifeval_runs():
    out = collections.defaultdict(list)
    for p in glob.glob(f"{R}/*/*/retention/ifeval_end_think/*/samples_ifeval_end_think_*.jsonl"):
        res = sorted(glob.glob(os.path.join(os.path.dirname(p), "results_*.json")))
        if not res:
            continue
        cfg = json.load(open(res[-1]))
        key = (cfg["config"]["model_args"].get("pretrained") if isinstance(cfg["config"]["model_args"], dict)
               else cfg["config"]["model_args"], cfg.get("system_instruction_sha"),
               json.dumps(cfg["configs"]["ifeval_end_think"].get("generation_kwargs"), sort_keys=True))
        x = {}
        for line in open(p):
            s = json.loads(line)
            x[s["doc_id"]] = float(s["prompt_level_strict_acc"])
        out[key].append((p.replace(R + "/", ""), x, set()))
    return out


def math500_runs():
    out = collections.defaultdict(list)
    for p in glob.glob(f"{R}/*/*/math500/records.jsonl"):
        d = os.path.dirname(p)
        model = _model_from_log(d + ".log")
        if model is None:
            continue
        from turnstream.eval.answers import math_ok
        recs = [json.loads(l) for l in open(p)]
        out[(model,)].append((p.replace(R + "/", ""), {r["eid"]: float(math_ok(r["payload"], r["gold"])) for r in recs},
                                   _trunc(recs)))
    return out


def stream_runs():
    out = collections.defaultdict(list)
    for p in glob.glob(f"{R}/*/stream_ifeval_*/records_scored.jsonl") + glob.glob(
            f"{R}/*/*/stream_ifeval_*/records_scored.jsonl"):
        d = os.path.dirname(p)
        model = _model_from_log(d + ".log")
        if model is None:
            continue
        recs = [json.loads(l) for l in open(p)]
        out[(model, os.path.basename(d).replace("stream_ifeval_", ""))].append(
            (p.replace(R + "/", ""), {r["eid"]: float(r["ifeval"]["strict"]) for r in recs}, _trunc(recs),
             {r["eid"]: float(not r["turns"][-1]["out"].strip()) for r in recs}))
    return out


def main():
    for name, runs in (("ifeval", ifeval_runs()), ("math500", math500_runs()), ("stream", stream_runs())):
        print(f"== {name}")
        for key, v in sorted(runs.items(), key=lambda kv: str(kv[0])):
            if len(v) < 2:
                continue
            for i in range(len(v)):
                for j in range(i + 1, len(v)):
                    drop = v[i][2] | v[j][2]
                    row = dict(key=[str(k) for k in key], a=v[i][0], b=v[j][0], n_trunc_dropped=len(drop),
                               **pair_stats(_keep(v[i][1], drop), _keep(v[j][1], drop)))
                    if name == "stream":
                        row["empty"] = pair_stats(_keep(v[i][3], drop), _keep(v[j][3], drop))
                    print(json.dumps(row))


if __name__ == "__main__":
    main()
