"""Per-step opening hazard of a checkpoint (wake-decision line, step 0).

score (GPU): teacher-force the model over the common W2 read traces (seed 0; content, v2, null_heldout, wait_a) and
  record P([r]) (untempered softmax, the tsample split probability) at every model step up to and including the first
  `[r]`, i.e. every position where the decode rule split `[r]` vs other. Per position: clock, P, the policy state kind
  (R / N / explicit; structural labels), whether the input is mid-sentence (last delivered unit not sentence-final while
  input continues), and the seeded policy opening step of the final R state. One JSONL row per trace.
analyse (CPU): per model, the predicted probability of an early opening before the final R window,
  1 - prod(1 - p_i) over pre-window steps (all, and N / mid-sentence only), vs the observed too-early / mid rates of the
  model's own read on the same items; then a sweep of an `[r]` logit bias b, p' = p e^b / (1 - p + p e^b): predicted
  early-open vs the probability of opening inside the policy window [open, open + 0.4 s] at the final R.
Usage: PYTHONPATH=. python -m analysis.exp02.timing_hazard score --model CKPT --out FILE.jsonl [--limit N] [--device cuda]
       PYTHONPATH=. python -m analysis.exp02.timing_hazard analyse --rows W2=F1 D1=F2 FIX=F3 --out DIR
"""

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_hf
import argparse
import gzip
import json
import math
import os
from pathlib import Path

from analysis.exp02 import timing_rn_auc as ra
from analysis.exp02.timing_rn_audit import SUITES, policy_kind

GRACE = 20  # 0.4 s at 50 steps/s


def score(a, S):
    if a.out.exists() or a.out.is_symlink():
        raise FileExistsError(f"Refusing to overwrite hazard rows at {a.out}")
    import torch
    from transformers import AutoModelForCausalLM
    from rtstream.decision_head_h1 import attach_score_head, score_logits
    from analysis.exp02 import p3v3_mix_export as v3, timing_diag as td, timing_policy as policy
    from analysis.exp02.timing_prepare import label_cache
    from rtstream.arrival import sentence_final

    tok = v3.load_tokenizer(S)
    M = td.markers(tok)
    labels, _ = label_cache(S, [S / "runs/timing/b18/strict.json"], threshold=.5)
    ctx = {}
    for line in open(S / "runs/timing/b18/replanned/eval_context.jsonl"):
        r = json.loads(line)
        ctx[r["dataset"], r["spec"]["id"]] = r
    dtype = torch.bfloat16 if a.device.startswith("cuda") else torch.float32
    model = attach_score_head(load_hf(AutoModelForCausalLM, a.model, dtype=dtype).to(a.device).eval())
    root = a.eval_root or S / "runs/timing/b21/eval/timing_w2"
    env_ctrl = {*M["wake"], *M["now"]}
    special = set(tok.get_added_vocab().values())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "x") as out:
        for suite in SUITES:
            for path in sorted(root.glob(f"{suite}/*/dump/*seed0.jsonl.gz")):
                for line in gzip.open(path, "rt"):
                    t = json.loads(line)
                    ids, roles, clocks = t["ids"], t["roles"], t["clock_at"]
                    first_r = next((i for i, (x, r) in enumerate(zip(ids, roles)) if x == M["r"] and r == "model"), None)
                    stop = (first_r + 1) if first_r is not None else len(ids)
                    steps = [i for i in range(t["prompt_len"], stop) if roles[i] == "model"]
                    if not steps:
                        continue
                    c = ctx[suite, t["spec"]["id"]]
                    states = list(policy.states(c["spec"], c["arrivals"], labels, end=c["clock"], threshold=.5))
                    actions = list(policy.timeline(c["spec"], c["arrivals"], labels, end=c["clock"], threshold=.5))
                    opens = [x.step for x in actions if x.kind == "open"]
                    texts = ra.unit_texts(t, M, tok)
                    main = sorted((x[0], x[2]) for x in t["arrivals"] if x[1] == 0)
                    last_main = main[-1][0] if main else None
                    with torch.no_grad():
                        logits = score_logits(model, torch.tensor([ids[:stop]], device=a.device), trace=t)
                    probs = torch.softmax(logits, -1)[:, M["r"]]
                    # Preserve top-20 membership for diagnostics, even for exact reads.
                    in_top = (logits >= logits.topk(20, dim=-1).values[:, -1:]).gather(1, torch.full(
                        (logits.shape[0], 1), M["r"], device=logits.device))[:, 0]
                    rows = []
                    for i in steps:
                        ck = clocks[i]
                        delivered = [u for s, u in main if s <= ck]
                        mid = bool(delivered) and last_main is not None and ck < last_main and \
                            not sentence_final(texts.get(delivered[-1], "").strip() or ".")
                        prev, prole = ids[i - 1], roles[i - 1]
                        if prev in env_ctrl:
                            pos = "wake"
                        elif prole == "model" and prev not in special:
                            pos = "mid_thought" if ids[i] not in special else "thought_end"
                        elif prole != "model":
                            pos = "after_input"
                        else:
                            pos = "other"
                        rows.append([ck, round(probs[i - 1].item(), 7), policy_kind(states, ck), int(mid), pos,
                                     int(ids[i] == M["r"]), int(in_top[i - 1].item())])
                    row = dict(suite=suite, id=t["spec"]["id"], final_open=opens[-1] if opens else None,
                               last_main=last_main, steps=rows)
                    if getattr(model, "_rt_h1_head", None) is not None or (t.get("rule_log") or {}).get("exact_r"):
                        row["exact_reply_scores"] = True
                    out.write(json.dumps(row) + "\n")
                    n += 1
                    if a.limit and n >= a.limit:
                        return


def analyse(a, S):
    """--rows ARM=FILE for own-trace validation (prefix own_) and the common-trace sweep (prefix common_)."""
    import numpy as np

    def bias(p, eb):
        return p * eb / (1 - p + p * eb)

    report = {}
    for spec in a.rows:
        arm, path = spec.split("=", 1)
        traces = [json.loads(line) for line in open(path) if json.loads(line)["final_open"] is not None]
        out = dict(n_traces=len(traces))
        # on-policy check: expected early first openings (compensator) vs observed, steps before the policy opening
        comp, obs, mass = 0.0, 0, {}
        for t in traces:
            fo = t["final_open"]
            for ck, p, kind, mid, pos, is_r, top in t["steps"]:
                p = p * (top or t.get("exact_reply_scores", False))
                if ck < fo:
                    comp += p
                    mass[pos] = mass.get(pos, 0) + p
                    obs += is_r
        tot = sum(mass.values()) or 1
        out["early_first_open"] = dict(expected=round(comp, 1), observed=obs, n=len(traces))
        out["hazard_mass_share_by_position"] = {k: round(v / tot, 3) for k, v in sorted(mass.items(), key=lambda x: -x[1])}
        sweep = {}
        for rule in ("all_positions", "decision_points_only"):
            for b in [-3, -2, -1.5, -1, -0.5, 0, 0.5, 1]:
                eb = math.exp(b)
                early, early_mid, win_open = [], [], []
                for t in traces:
                    fo = t["final_open"]
                    keep = lambda pos: rule == "all_positions" or pos not in ("mid_thought", "thought_end")
                    exact = t.get("exact_reply_scores", False)
                    pre = [bias(p, eb) for ck, p, kind, mid, pos, _, top in t["steps"]
                           if ck < fo and keep(pos) and (top or exact)]
                    mids = [bias(p, eb) for ck, p, kind, mid, pos, _, top in t["steps"]
                            if ck < fo and mid and keep(pos) and (top or exact)]
                    win = [bias(p, eb) for ck, p, kind, mid, pos, _, top in t["steps"]
                           if fo <= ck <= fo + GRACE and keep(pos) and (top or exact)]
                    survive = math.prod(1 - q for q in pre)
                    early.append(1 - survive)
                    early_mid.append(1 - math.prod(1 - q for q in mids))
                    win_open.append(survive * (1 - math.prod(1 - q for q in win)) if win else 0.0)
                sweep[f"{rule}/b={b}"] = dict(pred_early=round(float(np.mean(early)), 4),
                                               pred_early_mid=round(float(np.mean(early_mid)), 4),
                                               pred_open_in_window=round(float(np.mean(win_open)), 4))
        out["sweep"] = sweep
        report[arm] = out
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "hazard_report.json").open("x") as output:
        output.write(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("score", "analyse"))
    ap.add_argument("--model")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval-root", type=Path, help="read eval dir (default: the common W2 traces)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    S = Path(rtpaths.root())
    score(a, S) if a.phase == "score" else analyse(a, S)


if __name__ == "__main__":
    main()
