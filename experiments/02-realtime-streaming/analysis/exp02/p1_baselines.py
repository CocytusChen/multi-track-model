"""Exp 02 P1 item 1: the plan 5 read-then-answer baselines, converted to time at r tokens/s (rtstream/eval/baselines.py).

Items: Exp 01's held-out eval items (pause_probe.build_specs: GSM8K 400 groups, T7 300, general 300 verifiable
Dolly items), the whole input as one user message (for T7 the stream including the correction; gold = the corrected
answer). Base Qwen3-1.7B, chat template.
  phase 1  thinking, sampled (T 0.6, top-p 0.95, top-k 20; Qwen3's thinking defaults), up to THINK_MAX tokens, stop at
           </think>. A budget-N thought is the first N tokens of this thought: the first N tokens of an unbounded
           sample are distributed as a budget-N thinker's.
  phase 2  for each budget N in BUDGETS (0 = no thinking: the template's empty think block; None = unlimited): the
           thought cut at N, then "</think>\n\n", then a greedy answer (max 1024 tokens).
t_ans (plan 4.2, from the end of the input): (thinking tokens + reply tokens up to the token that completes the
answer statement) / r; general items stop at the start of the reply. Graded against the gold answer (plan 4.1);
Exp 01's eval metric acc_tgt (agreement with the frozen base model's non-thinking answer a_tgt, which differs from gold
on 95 / 400 GSM8K and 68 / 300 T7 items) is reported next to it. GSM8K / T7 extraction and equality:
smodel.rl.episodes.stream_answer / same_answer (Exp 01's scorer). General: sb_general.check (all constraints) and the
plan 4.1 discretised score (1 / 0.5 / 0 by the satisfied fraction).
Usage (vLLM venv, one GPU): PYTHONPATH=. python analysis/exp02/p1_baselines.py run --seed 0 --out DIR
                            PYTHONPATH=. python analysis/exp02/p1_baselines.py table DIR [DIR ...]
"""

from __future__ import annotations

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_vllm

import argparse
import json
import math
import os
import statistics

S = rtpaths.root()
BASE = os.environ.get("RT_BASE") or rtpaths.base_model()
BUDGETS = (0, 64, 128, 256, 512, 1024, None)
THINK_MAX = 6144
R = 50.0
END_THINK = 151668


def items():
    from smodel.eval import pause_probe as pp
    out = []
    for st in ("gsm8k", "t7"):
        for s in pp.build_specs(argparse.Namespace(set=st, sys="livemind_tp", pauses="ami", seed=0, limit=0, within="ami")):
            text = " ".join(r.strip() for r in s["rounds"] if not pp_is_pause(r))
            out.append(dict(set=st, id=s["eid"], text=text, gold=s["gold"], tgt=s["a_tgt"], task=s.get("task", "gsm8k")))
    for l in open(os.path.join(S, "data", "stage_b", "general_eval.jsonl")):
        it = json.loads(l)
        out.append(dict(set="general", id=it["id"], text=it["prompt"], gold=None, task="general"))
    return out


def pp_is_pause(r: str) -> bool:
    import re
    return bool(re.match(r"^\[pause( \d+)?\]$", r.strip()))


def cmd_run(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    tok = AutoTokenizer.from_pretrained(BASE, **rtpaths.hf_kwargs(BASE))
    its = items()
    if a.limit:
        its = [x for k, x in enumerate(its) if k % max(1, len(its) // a.limit) == 0][:a.limit]
    llm = load_vllm(LLM, BASE, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, max_model_len=THINK_MAX + 2048, seed=a.seed,
              enable_prefix_caching=True)
    msgs = lambda x: [{"role": "user", "content": x["text"]}]  # noqa: E731
    enc = lambda x, th: tok.encode(tok.apply_chat_template(msgs(x), add_generation_prompt=True, enable_thinking=th,  # noqa: E731
                                                           tokenize=False), add_special_tokens=False)
    p_think = [enc(x, True) for x in its]
    p_none = [enc(x, False) for x in its]
    sp1 = [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=THINK_MAX, stop_token_ids=[END_THINK],
                          seed=a.seed * 1_000_003 + k, detokenize=False) for k in range(len(its))]
    o1 = llm.generate([TokensPrompt(prompt_token_ids=p) for p in p_think], sp1)
    thoughts = []
    for o in o1:
        ids = list(o.outputs[0].token_ids)
        closed = bool(ids) and ids[-1] == END_THINK
        thoughts.append((ids[:-1] if closed else ids, closed))
    close = tok.encode("\n</think>\n\n", add_special_tokens=False)
    sp2 = SamplingParams(temperature=0.0, max_tokens=1024, detokenize=False)
    recs = []
    for N in BUDGETS:
        prompts = []
        for k, x in enumerate(its):
            if N == 0:
                prompts.append(p_none[k])
                continue
            th, _ = thoughts[k]
            cut = th if N is None else th[:N]
            prompts.append(p_think[k] + cut + close)
        o2 = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp2)
        for k, (x, o) in enumerate(zip(its, o2)):
            th, closed = thoughts[k]
            n_th = 0 if N == 0 else (len(th) if N is None else min(N, len(th)))
            rec = dict(set=x["set"], id=x["id"], budget=N, think_tokens=n_th, think_closed=closed,
                       think_full=len(th), reply_ids=list(o.outputs[0].token_ids))
            if N is None:
                rec["think_ids"] = list(th)      # the full thought (P1 item 3 reuses it)
            recs.append(rec)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(seed=a.seed, base=BASE, think_max=THINK_MAX, records=recs), open(os.path.join(a.out, "baselines.json"), "w"))
    print("wrote", len(recs), "records")


def score(recs, tok):
    from smodel.rl.episodes import same_answer, stream_answer
    from smodel.sb_general import check as gen_check
    try:
        from langdetect import DetectorFactory
        DetectorFactory.seed = 0
    except ImportError:
        pass
    its = {(x["set"], x["id"]): x for x in items()}
    gen = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(S, "data", "stage_b", "general_eval.jsonl"))}
    for r in recs:
        x = its[(r["set"], r["id"])]
        reply = tok.decode(r["reply_ids"], skip_special_tokens=True)
        if r["set"] == "general":
            c = gen_check(gen[r["id"]], reply)
            frac = sum(c["each"]) / max(1, len(c["each"]))
            r["correct"] = c["all"]
            r["score"] = 1.0 if frac == 1 else (0.5 if frac >= 0.5 else 0.0)
            r["answer_tokens"] = 0
            continue
        ans = stream_answer([reply], x["task"])
        r["correct"] = bool(same_answer(ans, x["gold"], x["task"]))            # plan 4.1: the gold answer
        r["correct_tgt"] = bool(same_answer(ans, x["tgt"], x["task"]))         # Exp 01's acc_tgt (base-model target)
        r["score"] = 1.0 if r["correct"] else 0.0
        r["answered"] = ans is not None
        # the token that completes the answer statement: the shortest reply prefix whose extraction equals ans
        n = len(r["reply_ids"])
        pos = n
        if ans is not None:
            step = 8
            j = step
            while j < n + step:
                pre = tok.decode(r["reply_ids"][:min(j, n)], skip_special_tokens=True)
                if stream_answer([pre], x["task"]) == ans:
                    lo = max(0, j - step)
                    for jj in range(lo + 1, min(j, n) + 1):
                        if stream_answer([tok.decode(r["reply_ids"][:jj], skip_special_tokens=True)], x["task"]) == ans:
                            pos = jj
                            break
                    break
                j += step
        r["answer_tokens"] = pos
    return recs


def cmd_table(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, **rtpaths.hf_kwargs(BASE))
    rows = {}
    for d in a.dirs:
        D = json.load(open(os.path.join(d, "baselines.json")))
        cache = os.path.join(d, "scored.json")
        if os.path.exists(cache):
            recs = json.load(open(cache))
        else:
            recs = score(D["records"], tok)
            json.dump(recs, open(cache, "w"))
        for r in recs:
            rows.setdefault((r["set"], r["budget"]), []).append((D["seed"], r))
    q = lambda v, f: sorted(v)[min(len(v) - 1, int(f * (len(v) - 1)))] if v else float("nan")  # noqa: E731
    out = []
    for st in ("gsm8k", "t7", "general"):
        unl = [r for _, r in rows.get((st, None), [])]
        t_unl = [(r["think_tokens"] + r["answer_tokens"]) / R for r in unl]
        t_max = 2 * q(t_unl, 0.9)
        for N in BUDGETS:
            R_ = rows.get((st, N), [])
            if not R_:
                continue
            by_seed = {}
            for sd, r in R_:
                by_seed.setdefault(sd, []).append(r)
            accs = [100 * statistics.mean(r["score"] for r in v) for v in by_seed.values()]
            t = [(r["think_tokens"] + r["answer_tokens"]) / R for _, r in R_]
            name = {0: "answer now", None: "think unlimited (untimed ceiling)"}.get(N, f"think budget {N}")
            out.append(dict(set=st, baseline=name, budget=N, n=len(R_) // len(by_seed), seeds=len(by_seed),
                            acc=[round(x, 1) for x in accs], t_med=round(statistics.median(t), 2), t_p90=round(q(t, .9), 2),
                            acc_tgt=[round(100 * statistics.mean(r.get("correct_tgt", r["correct"]) for r in v), 1)
                                     for v in by_seed.values()],
                            think_cut=None if N in (0, None) else
                            round(100 * statistics.mean(r["think_full"] > N for _, r in R_), 1)))
        if unl:   # listen first, then think, with the turn limit T_max = 2 x p90 of the unlimited time (plan 4.1)
            by_seed = {}
            for sd, r in rows[(st, None)]:
                by_seed.setdefault(sd, []).append(r)
            accs = [100 * statistics.mean(r["score"] if (r["think_tokens"] + r["answer_tokens"]) / R <= t_max else -0.0
                                          for r in v) for v in by_seed.values()]
            noans = [100 * statistics.mean((r["think_tokens"] + r["answer_tokens"]) / R > t_max for r in v)
                     for v in by_seed.values()]
            out.append(dict(set=st, baseline=f"listen first, then think (T_max {t_max:.1f} s)", budget="T_max",
                            n=len(unl) // len(by_seed), seeds=len(by_seed), acc=[round(x, 1) for x in accs],
                            t_med=round(statistics.median(t_unl), 2), t_p90=round(q(t_unl, .9), 2),
                            no_answer=[round(x, 1) for x in noans]))
    json.dump(out, open(os.path.join(a.dirs[0], "frontier.json"), "w"), indent=1)
    print("| set | baseline | n x seeds | acc % vs gold (per seed) | acc_tgt % | t_ans median / p90 s | thought cut % |")
    print("|---|---|---|---|---|---|---|")
    for r in out:
        extra = f" (no answer {r['no_answer']})" if "no_answer" in r else ""
        tg = " ; ".join(map(str, r["acc_tgt"])) if r.get("acc_tgt") and r["set"] != "general" else "–"
        cut = "–" if r.get("think_cut") is None else r["think_cut"]
        print(f"| {r['set']} | {r['baseline']} | {r['n']} x {r['seeds']} | {' ; '.join(map(str, r['acc']))}{extra} | {tg} | "
              f"{r['t_med']} / {r['t_p90']} | {cut} |")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--gpu_mem", type=float, default=0.6)
    r.add_argument("--out", required=True)
    t = sp.add_parser("table")
    t.add_argument("dirs", nargs="+")
    a = ap.parse_args()
    {"run": cmd_run, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
