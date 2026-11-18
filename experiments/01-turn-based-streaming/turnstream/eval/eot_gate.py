"""Stage C4 product-style baseline (docs/method.md): a text end-of-turn model plus a silence timer gates a
turn-based model on our pause streams. It is compared with B3b at matched latency.

OPTIONAL: requires downloading TEN_Turn_Detection (Apache-2.0; TEN-framework/TEN_Turn_Detection on the Hugging Face
hub, revision TEN_REV below, about 16 GB). It is not needed for the main line.

- **End-of-turn model:** TEN_Turn_Detection (Apache-2.0; docs/data.md).
  - P(finished) is read from its first-token distribution over finished / wait / unfinished, normalised over the
    three labels.
  - It scores the user text so far at each text round. The text does not change during pause ticks, so P is per
    text prefix.
- **Gated model:** tx4wx GRPO (the Stage A final) with the end mark removed.
  - Each firing sends the user text since the previous firing as one user turn (plain default prompt, thinking on).
  - Earlier answers stay in the history, so a false cut-off is followed by another turn when more text arrives.
- **Streams:** exactly the pause_probe streams (seed 0, AMI pauses): the same input timing as the B3b eval.
- **Policy** (eot-bench knobs, in 200 ms ticks; s = ticks of silence since the last text round, 0 = the text round
  itself). The gate fires at round t when s >= action_delay and (P >= threshold or s >= timeout), at most once per
  text prefix.
  - The silence-timer-only baseline is threshold = inf: fire after `timeout` ticks.
- **Metrics:**
  - false cut-off: a firing before the question-completing round (our preC);
  - no reply: no firing within K_max = 25 ticks after the true end;
  - latency: ticks from the true end to the first firing at or after it;
  - per eot-bench: false-cut-off rate at mean-latency budgets of 1.5 and 3 ticks (300 / 600 ms), mean latency at
    5% and 10% false cut-offs, and the Pareto frontier;
  - answers: acc_struct (the final answer after the true end is correct and there was no false cut-off).
Usage: <vllm venv> -m turnstream.eval.eot_gate prefixes --out DIR      (GPU: TEN scores)
       python -m turnstream.eval.eot_gate sweep --out DIR                 (CPU: policy grid)
       <vllm venv> -m turnstream.eval.eot_gate answer --out DIR --configs THR:DELAY:TIMEOUT ...   (GPU: gated answers)
       <venv> -m turnstream.eval.eot_gate score --out DIR                 (accuracy; math in streaming-model, ifeval in vllm)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os

from turnstream.paths import ROOT, hf_kw, runs, vllm_kw

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
TEN = "TEN-framework/TEN_Turn_Detection"
TEN_REV = "41845390a898882c883330455ed1df57635fd33f"
SETS = ("gsm8k", "t7", "squad", "ifeval", "qfirst", "general")
K_MAX = 25
THRS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, float("inf"))
DELAYS = (0, 1, 2, 3, 5)
TIMEOUTS = (5, 10, 15, 25)


def h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def episodes():
    """The pause_probe streams for every set (seed 0, AMI pauses), with the text prefix at each text round."""
    from turnstream.eval import pause_probe as pp
    out = []
    for st in SETS:
        specs = pp.build_specs(argparse.Namespace(set=st, sys="default", pauses="ami", seed=0, limit=0))
        for s in specs:
            rounds = s["rounds"]
            text_idx = [i for i, r in enumerate(rounds) if r != pp.PAUSE]
            prefixes, cur = {}, []
            for i in text_idx:
                cur.append(rounds[i])
                prefixes[i] = " ".join(cur)
            out.append(dict(set=st, eid=s["eid"], task=s.get("task", "gsm8k"), a_tgt=s.get("a_tgt"), n=len(rounds),
                            complete=s.get("complete", s["true_end"]), true_end=s["true_end"], text_idx=text_idx,
                            prefix={str(i): p for i, p in prefixes.items()}, rounds=rounds))
    return out


def cmd_prefixes(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    os.makedirs(a.out, exist_ok=True)
    eps = episodes()
    with open(os.path.join(a.out, "episodes.jsonl"), "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    uniq = sorted({p for e in eps for p in e["prefix"].values()})
    tk = AutoTokenizer.from_pretrained(TEN, revision=TEN_REV)
    labels = {k: tk.encode(k, add_special_tokens=False)[0] for k in ("finished", "wait", "unfinished")}
    llm = LLM(TEN, revision=TEN_REV, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, max_model_len=4096,
              enable_prefix_caching=True)
    prompts = [tk.apply_chat_template([{"role": "system", "content": ""}, {"role": "user", "content": p}],
                                      tokenize=False, add_generation_prompt=True) for p in uniq]
    res = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20))
    pmap = {}
    for p, r in zip(uniq, res):
        lp = r.outputs[0].logprobs[0]
        v = {k: math.exp(lp[t].logprob) if t in lp else 0.0 for k, t in labels.items()}
        z = sum(v.values())
        pmap[h(p)] = v["finished"] / z if z > 0 else 0.0
    json.dump(dict(labels=labels, n_prefixes=len(uniq), p=pmap), open(os.path.join(a.out, "prefix_p.json"), "w"))
    print("prefixes", len(uniq), flush=True)


def simulate(e, P, thr, delay, timeout):
    """Firing round indices for one episode under one policy."""
    fires, last_text, fired_for = [], None, None
    tset = set(e["text_idx"])
    for t in range(e["n"]):
        if t in tset:
            last_text = t
        if last_text is None or fired_for == last_text:
            continue
        s = t - last_text
        p = P[h(e["prefix"][str(last_text)])]
        if s >= delay and (p >= thr or s >= timeout):
            fires.append(t)
            fired_for = last_text
    return fires


def outcome(e, fires):
    pre = any(f < e["complete"] for f in fires)
    post = [f for f in fires if e["true_end"] <= f <= e["true_end"] + K_MAX]
    return dict(preC=pre, no_reply=not post, latency=(post[0] - e["true_end"]) if post else None)


def cmd_sweep(a):
    eps = [json.loads(l) for l in open(os.path.join(a.out, "episodes.jsonl"))]
    P = json.load(open(os.path.join(a.out, "prefix_p.json")))["p"]
    rows = []
    for thr in THRS:
        for d in DELAYS:
            for to in TIMEOUTS:
                if thr == float("inf") and d != 0:
                    continue  # timer only: the delay knob is the timeout
                oc = [outcome(e, simulate(e, P, thr, d, to)) for e in eps]
                row = dict(thr=thr if thr != float("inf") else "timer", delay=d, timeout=to)
                for st in SETS + ("all",):
                    o = [x for x, e in zip(oc, eps) if st == "all" or e["set"] == st]
                    lat = [x["latency"] for x in o if x["latency"] is not None]
                    row[st] = dict(false_cutoff=round(100 * sum(x["preC"] for x in o) / len(o), 2),
                                   no_reply=round(100 * sum(x["no_reply"] for x in o) / len(o), 2),
                                   latency_mean=round(sum(lat) / len(lat), 3) if lat else None)
                rows.append(row)
    # eot-bench style summaries on the pooled set (and per set)
    summ = {}
    for st in SETS + ("all",):
        pts = [(r[st]["latency_mean"], r[st]["false_cutoff"], r) for r in rows if r[st]["latency_mean"] is not None]
        s = {}
        for b in (1.5, 3.0):
            ok = [p for p in pts if p[0] <= b]
            best = min(ok, key=lambda p: p[1]) if ok else None
            s[f"false_cutoff_at_latency_{b}"] = (best[1], cfg(best[2])) if best else None
        for b in (5.0, 10.0):
            ok = [p for p in pts if p[1] <= b]
            best = min(ok, key=lambda p: p[0]) if ok else None
            s[f"latency_at_false_cutoff_{b}"] = (best[0], cfg(best[2])) if best else None
        front = sorted(pts, key=lambda p: (p[0], p[1]))
        pareto, best_fc = [], 1e9
        for lat, fc, r in front:
            if fc < best_fc:
                pareto.append((lat, fc, cfg(r)))
                best_fc = fc
        s["pareto"] = pareto
        summ[st] = s
    json.dump(dict(rows=rows, summary=summ), open(os.path.join(a.out, "sweep.json"), "w"), indent=1)
    print(json.dumps(summ["all"], indent=1))


def cfg(r):
    return f"{r['thr']}:{r['delay']}:{r['timeout']}"


def parse_cfg(c):
    t, d, o = c.split(":")
    return (float("inf") if t == "timer" else float(t)), int(d), int(o)


def cmd_answer(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from turnstream.prompts import SYSTEM_PROMPT
    eps = [json.loads(l) for l in open(os.path.join(a.out, "episodes.jsonl"))]
    P = json.load(open(os.path.join(a.out, "prefix_p.json")))["p"]
    from turnstream.render.event import END_MARK
    from turnstream.prompts import BASE
    model = BASE if a.variant == "base" else (a.gated_model or runs("sa_g_l2stx4wx_cf", "final"))
    tk = AutoTokenizer.from_pretrained(model, **hf_kw(model))
    MAXLEN = 32768
    llm = LLM(model, **vllm_kw(model), dtype="bfloat16", seed=0, gpu_memory_utilization=a.gpu_mem,
              max_model_len=MAXLEN, enable_prefix_caching=True)
    sp = SamplingParams(temperature=0.0, max_tokens=4096)
    for c in a.configs:
        thr, d, to = parse_cfg(c)
        convs = []
        for e in eps:
            fires = simulate(e, P, thr, d, to)
            fires = [f for f in fires if f <= e["true_end"] + K_MAX]
            chunks, prev = [], -1
            for f in fires:
                txt = " ".join(r for i, r in enumerate(e["rounds"][: f + 1]) if i > prev and i in set(e["text_idx"]))
                chunks.append(dict(fire=f, text=txt))
                prev = f
            convs.append(dict(e=e, chunks=chunks, msgs=[{"role": "system", "content": SYSTEM_PROMPT}], replies=[]))
        turn = 0
        while True:
            act = [cv for cv in convs if turn < len(cv["chunks"])]
            if not act:
                break
            prompts = []
            for cv in act:
                txt = cv["chunks"][turn]["text"]
                if a.variant == "endmark":  # the gate declares the turn over: the Stage A end mark closes each turn
                    txt = (txt + END_MARK).strip()
                cv["msgs"].append({"role": "user", "content": txt})
                prompts.append(tk.apply_chat_template(cv["msgs"], tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=True))
            fits = [len(tk.encode(p, add_special_tokens=False)) <= MAXLEN - 4096 for p in prompts]
            res_ok = iter(llm.generate([p for p, ok in zip(prompts, fits) if ok], sp))
            res = [next(res_ok) if ok else None for ok in fits]
            for cv, r in zip(act, res):
                if r is None:  # the conversation no longer fits: an overflow, scored as no reply
                    cv["msgs"].append({"role": "assistant", "content": ""})
                    cv["replies"].append(dict(fire=cv["chunks"][turn]["fire"], reply="", truncated=True, overflow=True))
                    continue
                text = r.outputs[0].text
                reply = text.split("</think>")[-1].strip()
                cv["msgs"].append({"role": "assistant", "content": reply})
                cv["replies"].append(dict(fire=cv["chunks"][turn]["fire"], reply=reply,
                                          truncated=r.outputs[0].finish_reason != "stop"))
            turn += 1
        tag = "" if a.variant == "spec" else f"{a.variant}__"
        with open(os.path.join(a.out, f"answers_{tag}{c.replace(':', '_')}.jsonl"), "w") as f:
            for cv in convs:
                e = cv["e"]
                f.write(json.dumps(dict(set=e["set"], eid=e["eid"], task=e["task"], a_tgt=e["a_tgt"],
                                        complete=e["complete"], true_end=e["true_end"], replies=cv["replies"])) + "\n")
        print("answered", c, flush=True)


def cmd_score(a):
    import glob
    have_math = have_if = True
    try:
        from turnstream.episodes import same_answer, stream_answer
    except ImportError:
        have_math = False
    try:
        from langdetect import DetectorFactory
        DetectorFactory.seed = 0
        from lm_eval.tasks.ifeval.utils import process_results

        from turnstream.eval.stream_ifeval import load_docs
        from turnstream.data.stage_b.general_items import check
        docs = load_docs()
        gen_items = {json.loads(l)["id"]: json.loads(l) for l in open(f"{S}/data/stage_b/general_eval.jsonl")}
    except ImportError:
        have_if = False
    res = {}
    for f in sorted(glob.glob(os.path.join(a.out, "answers_*.jsonl"))):
        c = os.path.basename(f)[8:-6]
        by = collections.defaultdict(list)
        for l in open(f):
            r = json.loads(l)
            post = [x for x in r["replies"] if x["fire"] >= r["true_end"]]
            pre = any(x["fire"] < r["complete"] for x in r["replies"])
            final = post[-1]["reply"] if post else ""
            st = r["set"]
            if st in ("ifeval", "general"):
                if not have_if:
                    continue
                ok = bool(final) and (bool(process_results(docs[int(r["eid"])], [final])["prompt_level_strict_acc"])
                                      if st == "ifeval" else check(gen_items[r["eid"]], final)["all"])
            else:
                if not have_math:
                    continue
                task = "squad" if st in ("squad", "qfirst") else "gsm8k"
                ok = bool(final) and same_answer(stream_answer([final], task), r["a_tgt"], task)
            by[st].append(dict(acc=ok, acc_struct=ok and not pre, preC=pre, no_reply=not post))
        res[c] = {st: {k: round(100 * sum(x[k] for x in v) / len(v), 1) for k in ("acc", "acc_struct", "preC", "no_reply")}
                  | {"n": len(v)} for st, v in by.items()}
    name = "score.json" if have_if and have_math else "score_ifeval.json" if have_if else "score_math.json"
    json.dump(res, open(os.path.join(a.out, name), "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prefixes", "sweep", "answer", "score"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--gpu_mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    ap.add_argument("--variant", default="spec", choices=["spec", "endmark", "base"],
                    help="answer: spec = tx4wx GRPO, end mark removed (the design spec); endmark = the same model with "
                         "the end mark closing each gated turn; base = base Qwen3-1.7B as a plain turn-based model")
    ap.add_argument("--gated_model", default=None,
                    help="answer: the gated model (default: $TURNSTREAM_ROOT/runs/sa_g_l2stx4wx_cf/final)")
    a = ap.parse_args()
    {"prefixes": cmd_prefixes, "sweep": cmd_sweep, "answer": cmd_answer, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
