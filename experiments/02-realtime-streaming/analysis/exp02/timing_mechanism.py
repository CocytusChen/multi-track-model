"""Boundary-teacher mechanism check (pre-registered in timing_ledger.md).

score (GPU): teacher-force a checkpoint over its own full-read traces (seed 0; content, v2, null_heldout, wait_a) and
  record P([r]) (untempered softmax) at every model step outside a reply over the whole trace. Every such step is a
  tsample split. Only thinking positions are kept: the previous token is the model's own thinking text. Per position:
  phase pre_R / post_R (final R start from the policy states), segment "first" (before the first `[r]` at or after the
  final R start) or "later" (after it), and whether the previous thinking token ends a sentence.
analyse (CPU): mean P([r]) after a sentence boundary vs mid-sentence, by phase x segment, with the pre-registered checks:
  post-R boundary >= 3x mid-sentence (first and later separately), and pre-R mid-sentence < 0.00059 (W2).
Usage: PYTHONPATH=. python -m analysis.exp02.timing_mechanism score --model CKPT --eval-root READ/eval --out F.jsonl
       PYTHONPATH=. python -m analysis.exp02.timing_mechanism analyse --rows ARM=F.jsonl [...] --out DIR
"""

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_hf
import argparse
import gzip
import json
import os
from pathlib import Path

from analysis.exp02.timing_rn_audit import SUITES

BOUND = (".", "?", "!", "。", "？", "！")
W2_PRE_R_MID = 0.00059


def score(a, S):
    import torch
    from transformers import AutoModelForCausalLM
    from rtstream.decision_head_h1 import attach_score_head, score_logits
    from analysis.exp02 import p3v3_mix_export as v3, timing_diag as td, timing_policy as policy
    from analysis.exp02.timing_prepare import label_cache

    tok = v3.load_tokenizer(S)
    M = td.markers(tok)
    special = set(tok.get_added_vocab().values())
    ends_reply = {M["t"], *M["sleep"], *([M["end"]] if M["end"] else [])}
    labels, _ = label_cache(S, [S / "runs/timing/b18/strict.json"], threshold=.5)
    ctx = {}
    for line in open(S / "runs/timing/b18/replanned/eval_context.jsonl"):
        r = json.loads(line)
        ctx[r["dataset"], r["spec"]["id"]] = r
    dec = {}

    def is_bound(t):
        if t not in dec:
            dec[t] = tok.decode([t])
        return dec[t].rstrip(" ").endswith(BOUND) or "\n" in dec[t]

    dtype = torch.bfloat16 if a.device.startswith("cuda") else torch.float32
    model = attach_score_head(load_hf(AutoModelForCausalLM, a.model, dtype=dtype).to(a.device).eval())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w") as out:
        for suite in SUITES:
            for path in sorted(a.eval_root.glob(f"{suite}/*/dump/*seed0.jsonl.gz")):
                for line in gzip.open(path, "rt"):
                    t = json.loads(line)
                    ids, roles, clocks = t["ids"], t["roles"], t["clock_at"]
                    c = ctx.get((suite, t["spec"]["id"]))
                    if c is None:
                        continue
                    rs = [s for s in policy.states(c["spec"], c["arrivals"], labels, end=c["clock"], threshold=.5)
                          if s.kind == "R"]
                    r0 = rs[-1].start if rs else None
                    state, in_reply, first_post_r = None, False, None
                    pos = []
                    for i in range(t["prompt_len"], len(ids)):
                        x, role = ids[i], roles[i]
                        if role == "model":
                            if not in_reply and state == "think" and ids[i - 1] not in special \
                                    and roles[i - 1] == "model":
                                pos.append(i)
                            if x == M["r"]:
                                in_reply, state = True, "reply"
                                if first_post_r is None and r0 is not None and clocks[i] >= r0:
                                    first_post_r = clocks[i]
                            elif x in ends_reply:
                                in_reply = False
                                state = "think" if x == M["t"] else None
                        elif x in M["arrive"]:
                            state = None if not in_reply else state
                    if not pos:
                        continue
                    with torch.no_grad():
                        logits = score_logits(model, torch.tensor([ids[:max(pos) + 1]], device=a.device), trace=t)
                    probs = torch.softmax(logits, -1)[:, M["r"]]
                    rows = []
                    for i in pos:
                        ck = clocks[i]
                        phase = "post_R" if r0 is not None and ck >= r0 else "pre_R"
                        seg = "later" if first_post_r is not None and ck > first_post_r else "first"
                        rows.append([round(probs[i - 1].item(), 7), phase, seg, int(is_bound(ids[i - 1])),
                                     int(ids[i] == M["r"])])
                    out.write(json.dumps(dict(suite=suite, id=t["spec"]["id"], steps=rows)) + "\n")
                    n += 1
                    if a.limit and n >= a.limit:
                        return


def analyse(a):
    report = {}
    for spec in a.rows:
        arm, path = spec.split("=", 1)
        acc = {}
        for line in open(path):
            for p, phase, seg, b, is_r in json.loads(line)["steps"]:
                k = (phase, seg, "boundary" if b else "mid")
                s = acc.setdefault(k, [0.0, 0, 0])
                s[0] += p
                s[1] += 1
                s[2] += is_r
        mean = {f"{ph}/{sg}/{bd}": dict(mean_p=round(v[0] / v[1], 6) if v[1] else None, n=v[1], openings=v[2])
                for (ph, sg, bd), v in sorted(acc.items())}
        checks = {}
        for sg in ("first", "later"):
            b, m = mean.get(f"post_R/{sg}/boundary", {}).get("mean_p"), mean.get(f"post_R/{sg}/mid", {}).get("mean_p")
            checks[f"post_R_{sg}_boundary_over_mid"] = None if not b or not m else round(b / m, 2)
            checks[f"post_R_{sg}_pass(>=3x)"] = None if not b or not m else b >= 3 * m
        pm = mean.get("pre_R/first/mid", {}).get("mean_p")
        checks["pre_R_mid_mean_p"] = pm
        checks["pre_R_mid_pass(<0.00059)"] = None if pm is None else pm < W2_PRE_R_MID
        report[arm] = dict(mean=mean, checks=checks)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "mechanism_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("score", "analyse"))
    ap.add_argument("--model")
    ap.add_argument("--eval-root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    score(a, Path(rtpaths.root())) if a.phase == "score" else analyse(a)


if __name__ == "__main__":
    main()
