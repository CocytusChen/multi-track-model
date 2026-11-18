"""Stage C2 SFT traces: multi-round general items whose first sentence looks complete, followed by more input
(docs/method.md). For the SFT cell sa_e_c12 only; sa_e_c1 does not contain them.

Sources:
- (a) B3 general train items (`data/stage_b/general_train.jsonl`): the Dolly task first, then the paraphrased
  constraint sentences. Not the 300 used by the sa_e_b4t2 SFT (manifest data/dolly/manifests/general_excl_b4t2.json).
  The reply is kept only if lm-eval's checker passes every constraint.
- (b) Dolly prompts of the context categories (closed_qa, information_extraction, summarization) whose instruction is
  one sentence, followed by 2-12 context sentences. Not used by any earlier trace set (tx2 / tx3, general, and the
  Dolly keys of the B4 timing and b4t3 format items: manifests data/dolly/manifests/dolly_used_{timing,b4t3}.json).
  The reply is kept if it is non-empty and not truncated.
Generation is the L2s-t path, as C1 (turnstream.data.stage_c.qfirst): base Qwen3-1.7B under LIVEMIND_SYS_T; think only until the
last round, which carries the end mark and answers; two samples.
Rendering is as b2p (turnstream.data.stage_c.qfirst.to_trace).
The keys used here are written to `data/stage_c/c2_keys.json`, and the RL pool leaves them out.
Usage: <vllm venv> -m turnstream.data.stage_c.c2 gen     writes data/stage_c/c2_gen.jsonl
       python -m turnstream.data.stage_c.c2 build        writes data/sa/c2_traces.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random

from turnstream.paths import ROOT, hf_kw, lazy, manifest, raw, vllm_kw

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
OUT = lazy("data", "stage_c")
D_SA = lazy("data", "sa")
N_A, N_B, K = 450, 400, 2
CTX_CATS = ("closed_qa", "information_extraction", "summarization")


def items():
    from turnstream.data.stage_c.qfirst import sentences
    rng = random.Random(2)
    b4t2_used = set(json.load(open(manifest("dolly", "general_excl_b4t2.json")))["general_keys_used"])
    gen = [json.loads(l) for l in open(f"{S}/data/stage_b/general_train.jsonl")]
    gen = [it for it in gen if it["id"] not in b4t2_used]
    rng.shuffle(gen)
    a = [dict(kind="general_item", key=it["id"], rounds=[r for r in it["rounds"] if r.strip()], item=it)
         for it in gen[:N_A]]
    used = set()
    for p in (f"{D_SA}/tx2_gen.jsonl", f"{D_SA}/tx3_genm.jsonl"):
        if os.path.exists(p):
            used |= {json.loads(l)["key"] for l in open(p)}
    used |= set(json.load(open(manifest("dolly", "dolly_used_timing.json")))["keys"])
    used |= {it["key"] for it in gen} | {json.loads(l)["key"] for l in open(f"{S}/data/stage_b/general_eval.jsonl")}
    used |= set(json.load(open(manifest("dolly", "dolly_used_b4t3.json")))["keys"])
    b = []
    rows = list(enumerate(open(raw("dolly", "databricks-dolly-15k.jsonl"))))
    rng.shuffle(rows)
    for i, l in rows:
        if len(b) >= N_B:
            break
        d, key = json.loads(l), f"dolly/{i}"
        if d["category"] not in CTX_CATS or key in used or not d["context"].strip():
            continue
        ins = sentences(d["instruction"])
        ctx = sentences(d["context"])
        if len(ins) != 1 or not 2 <= len(ctx) <= 12 or len(d["context"]) > 2000:
            continue
        b.append(dict(kind="dolly_ctx", key=key, rounds=ins + ctx, category=d["category"]))
    return a + b


def cmd_gen(a):
    from transformers import AutoTokenizer
    from vllm import LLM

    from turnstream.prompts import LIVEMIND_SYS_T
    from turnstream.render.event import END_MARK
    from turnstream.episodes import run_episodes
    from turnstream.data.stage_b.general_items import check
    from turnstream.prompts import BASE
    os.makedirs(OUT, exist_ok=True)
    its = items()
    tk = AutoTokenizer.from_pretrained(BASE, **hf_kw(BASE))
    llm = LLM(BASE, **vllm_kw(BASE), dtype="bfloat16", seed=0, gpu_memory_utilization=a.gpu_mem, max_model_len=16384,
              enable_prefix_caching=True)
    specs = []
    for i, it in enumerate(its):
        rounds = list(it["rounds"])
        rounds[-1] = (rounds[-1] + END_MARK).strip()
        specs.append(dict(eid=str(i), group=it["key"], branch="real", bidx=0, sys=LIVEMIND_SYS_T, rounds=rounds,
                          split=len(rounds), a_tgt=None, gold=None, L_ref=256, task="general",
                          think_only_until=len(rounds) - 1))
    res = run_episodes(llm, tk, specs, n=K, temperature=0.6, top_p=0.95, top_k=20, max_round=1024, max_final=2048)
    by = collections.defaultdict(list)
    for r in res:
        by[int(r["eid"])].append(r)
    st = collections.Counter()
    with open(f"{OUT}/c2_gen.jsonl", "w") as f:
        for i, it in enumerate(its):
            st[f"{it['kind']}_candidates"] += 1
            kept = None
            for r in by[i]:
                reply = r["turns"][-1]["out"].strip()
                pre = any(t["out"].strip() for t in r["turns"][:-1])
                ok = r["truncated"] == 0 and bool(reply) and not pre
                if ok and it["kind"] == "general_item":
                    ok = check(it["item"], reply)["all"]
                    st["general_item_samples_checker_fail"] += not ok
                if ok and kept is None:
                    kept = r
            if kept is None:
                continue
            st[f"{it['kind']}_kept"] += 1
            src = "general" if it["kind"] == "general_item" else "dolly"
            f.write(json.dumps(dict(src=src, key=it["key"], rounds=it["rounds"], fmt="", lead="", gold=None,
                                    turns=[dict(think=t["think"], out=t["out"], n_tok=t["n_tok"]) for t in kept["turns"]]))
                    + "\n")
    json.dump(dict(sorted(st.items())), open(f"{OUT}/c2_gen.stats.json", "w"), indent=1)
    print(json.dumps(dict(sorted(st.items()))), flush=True)


def cmd_build(a):
    from turnstream.data.stage_c.qfirst import to_trace
    from turnstream.trace import Trace
    gen = [json.loads(l) for l in open(f"{OUT}/c2_gen.jsonl")][: a.n]
    st = collections.Counter()
    with open(f"{D_SA}/c2_traces.jsonl", "w") as f:
        for g in gen:
            d = to_trace(g, form="multi_round_general")
            Trace.from_dict(d).validate()
            f.write(json.dumps(d) + "\n")
            st[g["src"]] += 1
            st[f"mix_{d['source']['mix']}"] += 1
            st["rounds"] += len(g["rounds"])
    keys = [g["key"] for g in gen if g["src"] == "general"]
    json.dump(dict(general_keys_used=keys), open(f"{OUT}/c2_keys.json", "w"), indent=1)
    out = dict(sorted(st.items()), n=len(gen), mean_rounds=round(st["rounds"] / max(1, len(gen)), 1))
    json.dump(out, open(f"{OUT}/c2_traces.stats.json", "w"), indent=1)
    print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "build"])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--gpu_mem", type=float, default=0.8)
    a = ap.parse_args()
    {"gen": cmd_gen, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
