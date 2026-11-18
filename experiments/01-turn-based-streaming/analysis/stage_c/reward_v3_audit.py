"""Audit of reward v3, final spec (docs/method.md), on dumped step-0 rollouts (no generation).

(a) v2 and v3 rewards by kind; min over correct (acc 1) vs max over wrong (acc 0, a graded reply in time); general
    partial credit shown separately.
(b) the silence t (ticks, single-stream clock at kappa tokens per tick) and t / (t + t0), by kind.
(c) zero-variance groups (the G rollouts of a spec), v3 vs v2.
(d) qfirst: reward(answer at tick 16) - reward(answer at tick 20) at fixed acc: empty thinks (the closed form), and per
    in-time episode with its own thinks at their tick indices.
Also the filler check: math / events / qfirst episodes whose first reply has no final answer and a later one has.
(e) the unit tests are tests/test_reward_v3.py.
n_think of dumped turns (no token ids stored): len(encode("<think>\\n" + think + "\\n</think>")) for a turn with a
think (the live counter's definition up to tokenizer merges); v2 recomputed against the dumped reward guards the rest.
Usage: $VLLM_PYTHON -m analysis.stage_c.reward_v3_audit RUN [RUN ...]   (RUN with OUT/rollouts_0.jsonl)
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics


def qs(v, fmt="+.3f"):
    v = sorted(v)
    q = lambda f: v[min(len(v) - 1, int(f * len(v)))]  # noqa: E731
    return (f"mean {statistics.mean(v):{fmt}}  q10 {q(.1):{fmt}}  q25 {q(.25):{fmt}}  med {q(.5):{fmt}}  q75 {q(.75):{fmt}}"
            f"  q90 {q(.9):{fmt}}  (n {len(v)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--lam", type=float, default=0.1, help="v2's lam")
    ap.add_argument("--kappa", type=float, default=10.0)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    from turnstream.train import pause_env as b3
    from turnstream.episodes import stream_answer
    from turnstream.prompts import BASE
    from turnstream.paths import hf_kw, runs
    tk = AutoTokenizer.from_pretrained(BASE, **hf_kw(BASE))
    rows, dev = [], []
    for run in a.runs:
        for l in open(runs(run, "rollouts_0.jsonl")):
            x = json.loads(l)
            for t in x["turns"]:
                t["n_think"] = len(tk.encode("<think>\n" + t["think"] + "\n</think>", add_special_tokens=False)) \
                    if t["think"].strip() else 0
            s2, s3 = b3.score(x, a.lam, a.kappa, "v2"), b3.score(x, a.lam, a.kappa, "v3")
            dev.append(abs(s2["r"] - float(x["r"])))
            m = x["meta"]
            e = m["last_input"]
            filler = None
            if m["kind"] != "general" and not s3["no_reply"] and not s3["pre_c"]:
                outs = [b3.reply_text(t) for t in x["turns"]]
                post = [i for i in range(e, len(outs)) if outs[i]]
                task = x.get("task", "gsm8k")
                filler = stream_answer([outs[post[0]]], task) is None and \
                    any(stream_answer([outs[i]], task) is not None for i in post[1:])
            thinks = [t["n_think"] for t in x["turns"][e:]]
            rows.append(dict(kind=m["kind"], spec=(run, x["eid"]), v2=s2, v3=s3, filler=filler, thinks=thinks))
    print(f"v2 recomputed vs dumped reward: max |diff| {max(dev):.2e} over {len(dev)} rollouts")
    ok_t = lambda r: not r["v3"]["pre_c"] and not r["v3"]["no_reply"]  # noqa: E731

    print("\n(a) rewards by kind; min correct (acc 1) vs max wrong (acc 0), in-time graded replies")
    for kind in ("math", "events", "general", "qfirst"):
        R = [r for r in rows if r["kind"] == kind]
        print(f"== {kind}  (preC or no reply, r = -0.3 in both: {100 * sum(not ok_t(r) for r in R) / len(R):.1f}%)")
        for v in ("v2", "v3"):
            ok = [r[v]["r"] for r in R if ok_t(r) and r[v]["acc"] == 1]
            bad = [r[v]["r"] for r in R if ok_t(r) and r[v]["acc"] == 0 and not r[v].get("no_graded")]
            part = [r[v]["r"] for r in R if ok_t(r) and 0 < r[v]["acc"] < 1]
            print(f"  {v}: {qs([r[v]['r'] for r in R])}")
            print(f"      correct n {len(ok)} min {min(ok):+.3f} | wrong n {len(bad)} max {max(bad):+.3f} | "
                  f"min correct > max wrong: {min(ok) > max(bad)}"
                  + (f" | partial n {len(part)} range {min(part):+.3f} .. {max(part):+.3f}" if part else ""))
        nofinal = sum(ok_t(r) and r["v3"]["graded"] is None for r in R)
        print(f"  v3 choice (i), a reply but no final answer anywhere (r = -0.3): {nofinal}")

    print("\n(b) silence t (ticks) and t / (t + t0), in-time graded replies")
    for kind in ("math", "events", "general", "qfirst"):
        R = [r["v3"] for r in rows if r["kind"] == kind and ok_t(r) and r["v3"]["t_silence"] is not None]
        print(f"  {kind:8s} t: {qs([x['t_silence'] for x in R], '.1f')}")
        print(f"  {'':8s} t/(t+t0): {qs([x['lat_frac'] for x in R], '.3f')}")

    print("\n(c) zero-variance groups (G rollouts of one spec)")
    for kind in ("math", "events", "general", "qfirst", "all"):
        G = collections.defaultdict(list)
        for r in rows:
            if kind in ("all", r["kind"]):
                G[r["spec"]].append(r)
        out = []
        for v in ("v2", "v3"):
            var = [statistics.pvariance([x[v]["r"] for x in g]) for g in G.values() if len(g) > 1]
            out.append(f"{v} zero-variance {100 * sum(s < 1e-12 for s in var) / len(var):.0f}% (mean var "
                       f"{statistics.mean(var):.4f})")
        print(f"  {kind:8s} groups {len(G)}: " + " | ".join(out))

    print("\n(d) qfirst: reward(tick 16) - reward(tick 20) at fixed acc")
    lam, t0 = b3.LAM_V3, b3.T0_V3
    f = lambda t: lam * t / (t + t0)  # noqa: E731
    print(f"  empty thinks (closed form): {f(20) - f(16):+.4f}  (t 16 -> 20)")
    Q = [r for r in rows if r["kind"] == "qfirst" and ok_t(r)]
    d = []
    for r in Q:
        th = r["thinks"]
        pad = lambda k: (th + [0] * (k + 1))[: k + 1]  # noqa: E731  thinks at their tick indices, reply round at k
        d.append(f(b3.silence_ticks(pad(20), a.kappa)) - f(b3.silence_ticks(pad(16), a.kappa)))
    if d:
        print(f"  per in-time episode with its own thinks: {qs(d, '+.4f')}; zero in {100 * sum(x < 1e-12 for x in d) / len(d):.0f}%")
    print("  (first v3 draft: zero in 83% of these; v2: about +0.0156)")

    print("\nfiller check (in-time replies): first reply without a final answer, a later one with")
    for kind in ("math", "events", "qfirst"):
        F = [r["filler"] for r in rows if r["kind"] == kind and r["filler"] is not None]
        print(f"  {kind:8s} {100 * sum(F) / len(F):.1f}% of {len(F)}")


if __name__ == "__main__":
    main()
