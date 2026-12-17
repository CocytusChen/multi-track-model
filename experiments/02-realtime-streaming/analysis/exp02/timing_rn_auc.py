"""Discrimination or threshold? P([r]) at decision positions, R vs N (read-only).

Teacher-forced scoring of a checkpoint over full-read dump traces. Decision positions: every model action token (`[r]`,
a sleep, or thinking start) that directly follows a wake / now control or a thinking token, up to and including the
first `[r]`. P([r]) is the untempered softmax probability of `[r]` at that position.
Classes (unambiguous only; intermediate request boundaries, which the policy may treat as R, are left out):
  R  the main input is complete (clock >= last main arrival) and >= 0.5 s (25 steps) of silence has passed
  N  the main input is still arriving and the last delivered main unit is not sentence-final (mid-sentence pause)
Output: per-position rows (suite, id, class, P) as JSONL, plus a summary with the AUC (bootstrap 95% CI), overall and per
family, and P quantiles per class.
Usage: PYTHONPATH=. python -m analysis.exp02.timing_rn_auc --model CKPT --eval-root READ/eval --out OUT.json
       [--suites content,v2,null_heldout,wait_a] [--seed 0] [--limit N] [--device cuda]
"""

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_hf
import argparse
import collections
import gzip
import json
import os
import random
from pathlib import Path

SILENCE = 25


def auc(pos, neg):
    if not pos or not neg:
        return None
    ranked = sorted([(p, 1) for p in pos] + [(p, 0) for p in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank_sum += avg * sum(1 for k in range(i, j) if ranked[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def boot(rows, n=500, seed=0):
    by_item = collections.defaultdict(list)
    for r in rows:
        by_item[r["item"]].append(r)
    items = list(by_item)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        sample = [r for it in (rng.choice(items) for _ in items) for r in by_item[it]]
        a = auc([r["p"] for r in sample if r["cls"] == "R"], [r["p"] for r in sample if r["cls"] == "N"])
        if a is not None:
            vals.append(a)
    vals.sort()
    return (round(vals[int(.025 * len(vals))], 4), round(vals[int(.975 * len(vals)) - 1], 4)) if vals else None


def quantiles(xs):
    xs = sorted(xs)
    q = lambda f: round(xs[min(len(xs) - 1, int(f * len(xs)))], 4)
    return dict(n=len(xs), p10=q(.1), p50=q(.5), p90=q(.9), mean=round(sum(xs) / len(xs), 4)) if xs else None


def family(spec, suite):
    if suite in ("wait_a", "wait_b"):
        return "wait"
    if spec["task"] == "dolly":
        return "dolly_k1plus" if spec.get("constraints") else "dolly_k0"
    return spec["task"]


def unit_texts(trace, M, tok):
    """Text of each delivered main unit, decoded from the trace's non-control env tokens at its arrival clock."""
    control = {*M["wake"], *M["now"], *M["arrive"], *M["sleep"], M["r"], M["t"]}
    by_clock = collections.defaultdict(list)
    for t, role, c in zip(trace["ids"], trace["roles"], trace["clock_at"]):
        if role != "model" and t not in control:
            by_clock[c].append(t)
    out = {}
    for step, utt, unit, ntok, *_ in trace["arrivals"]:
        if utt == 0:
            out[unit] = tok.decode(by_clock.get(step, [])[-ntok:]) if ntok else ""
    return out


def positions(trace, M, sentence_final, texts=None):
    """(index, class) for decision positions with an unambiguous R / N label."""
    ids, roles, clocks = trace["ids"], trace["roles"], trace["clock_at"]
    controls = {*M["wake"], *M["now"]}
    actions = {M["r"], M["t"], *M["sleep"]}
    main = sorted((a[0], a[2]) for a in trace["arrivals"] if a[1] == 0)
    if not main:
        return []
    last_main = main[-1][0]
    texts = texts or {}
    out = []
    for i in range(trace["prompt_len"] + 1, len(ids)):
        if roles[i] != "model" or ids[i] not in actions:
            continue
        prev, prev_role = ids[i - 1], roles[i - 1]
        after_wake = prev in controls
        after_think = prev_role == "model" and prev not in actions and prev not in controls
        if not (after_wake or after_think):
            continue
        clock = clocks[i]
        delivered = [u for step, u in main if step <= clock]
        if delivered:
            last_step = max(step for step, _ in main if step <= clock)
            if clock >= last_main and clock - last_step >= SILENCE:
                out.append((i, "R", "wake" if after_wake else "think"))
            elif clock < last_main:
                u = delivered[-1]
                text = texts.get(u, "").strip()
                if text and not sentence_final(text):
                    out.append((i, "N", "wake" if after_wake else "think"))
        if ids[i] == M["r"]:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suites", default="content,v2,null_heldout,wait_a")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM
    from analysis.exp02 import p3v3_mix_export as v3, timing_diag as td
    from rtstream.arrival import sentence_final

    S = Path(rtpaths.root())
    tok = v3.load_tokenizer(S)
    M = td.markers(tok)
    dtype = torch.bfloat16 if a.device.startswith("cuda") else torch.float32
    model = load_hf(AutoModelForCausalLM, a.model, dtype=dtype).to(a.device).eval()
    rows = []
    for suite in a.suites.split(","):
        for path in sorted(a.eval_root.glob(f"{suite}/*/dump/*seed{a.seed}.jsonl.gz")):
            for n, line in enumerate(gzip.open(path, "rt")):
                if a.limit and n >= a.limit:
                    break
                trace = json.loads(line)
                pos = positions(trace, M, sentence_final, unit_texts(trace, M, tok))
                if not pos:
                    continue
                stop = max(i for i, _, _ in pos)
                with torch.no_grad():
                    ids = torch.tensor([trace["ids"][:stop]], device=a.device)
                    logits = model(ids).logits[0].float()
                for i, cls, kind in pos:
                    p = torch.softmax(logits[i - 1], -1)[M["r"]].item()
                    rows.append(dict(suite=suite, item=f"{suite}/{trace['spec']['id']}",
                                     family=family(trace["spec"], suite), cls=cls, kind=kind, p=p))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out.with_suffix(".rows.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = dict(model=a.model, n_rows=len(rows))
    # wake and thought-end positions separately, since the error positions moved between them.
    groups = {"overall": rows, **{f"position/{k}": [r for r in rows if r["kind"] == k] for k in ("wake", "think")},
              **{f"family/{k}": [r for r in rows if r["family"] == k] for k in sorted({r["family"] for r in rows})},
              **{f"family/{k}/{q}": [r for r in rows if r["family"] == k and r["kind"] == q]
                 for k in sorted({r["family"] for r in rows}) for q in ("wake", "think")}}
    for name, rs in groups.items():
        pos_, neg = [r["p"] for r in rs if r["cls"] == "R"], [r["p"] for r in rs if r["cls"] == "N"]
        a_ = auc(pos_, neg)
        summary[name] = dict(auc=None if a_ is None else round(a_, 4), ci95=boot(rs) if a_ is not None else None,
                             R=quantiles(pos_), N=quantiles(neg))
    a.out.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
