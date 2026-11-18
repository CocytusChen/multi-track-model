"""Stage C1 question-first traces (docs/method.md).

Definition: when the question comes first, the question-completing segment is the end of the
material. The model waits until the input is complete; answering as soon as the evidence arrives is not the default.

Items:
- Round 0: the question and a hand-paraphrased answer-format sentence (QA_FMT), in either order, plus an optional
  lead-in (LEAD). Then the material, one sentence per round.
- Sources:
  - SQuAD v1.1 train (rajpurkar/squad; held-out articles for the eval split);
  - HotpotQA distractor (the two gold paragraphs plus one distractor; train / validation);
  - MuSiQue (answerable; the supporting paragraphs plus one other; train / validation).
- Material is 3-18 sentences. The full item text shares no word 8-gram with the SQuAD eval prompts (data/cf/squad,
  data/eval/squad_items) or the 541 IFEval prompts.
Generation (the L2s-t path, as the tx traces): base Qwen3-1.7B under LIVEMIND_SYS_T.
- Every round before the last only thinks (think_only_until); the last round carries the end mark and answers.
- T 0.6 / top-p 0.95 / top-k 20; two samples per item.
- A sample is kept when it is not truncated and its answer matches the gold (lenient QA: containment or token
  F1 >= 0.5 after SQuAD normalisation, aliases allowed).
Rendering (as b2p):
- source.wait_text "[wait]" and source.pause_render {kstar 1, jitter 1, false_end 0}: AMI within-turn pauses, the
  answer at k* = 1 +- 1 tick after the end of the material, done ticks.
- The B2 prompt split per id: half livemind_tp, a quarter default_p, a quarter plain default.
Usage: <vllm venv> -m turnstream.data.stage_c.qfirst gen [--limit N]   writes data/stage_c/qfirst_gen.jsonl and qfirst_eval.jsonl
       python -m turnstream.data.stage_c.qfirst build                  writes data/sa/qfirst_traces.jsonl and data/stage_c stats
       python -m turnstream.data.stage_c.qfirst samples                two rendered samples
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
from turnstream.paths import ROOT, hf_kw, lazy, vllm_kw

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
OUT = lazy("data", "stage_c")
D_SA = lazy("data", "sa")
N_TRAIN = dict(squad=1000, hotpot=1000, musique=1000)  # candidates per source (v2: v1 had 650, yield 28%)
N_EVAL = 100  # per source
K = 2
MIN_SENT, MAX_SENT = 3, 18

# hand-paraphrased; not the SQuAD eval wording ("Answer with the shortest span from the context ...") nor lm-eval's
QA_FMT = [
    "Keep the answer short: a name, a number or a brief phrase.",
    "A few words are enough for the answer.",
    "Give just the answer, without an explanation.",
    "Reply with the key phrase only.",
    "Answer in one short sentence.",
    "Name the answer briefly and stop there.",
    "I only need the answer itself, kept brief.",
    "Please be brief: the answer alone will do.",
]
LEAD = ["", "", "The text follows.", "Here is the passage it refers to.", "Use the text below.",
        "Read the following first.", "The material comes next."]


def sentences(text):
    from turnstream.episodes import sentences as split
    return [s.strip() for s in (split(text) or [text]) if s.strip()]


def first_round(q, rng):
    f = rng.choice(QA_FMT)
    parts = [q.strip(), f] if rng.random() < 0.7 else [f, q.strip()]
    lead = rng.choice(LEAD)
    if lead:
        parts.append(lead)
    return " ".join(parts), f, lead


def load_sources():
    from datasets import load_dataset
    out = collections.defaultdict(list)
    sq = load_dataset("rajpurkar/squad")["train"]
    titles = sorted({e["title"] for e in sq})
    hold = set(random.Random(7).sample(titles, 40))  # held-out articles: the SQuAD eval split comes from these
    for e in sq:
        out["squad_eval" if e["title"] in hold else "squad_train"].append(
            dict(src="squad", key=f"squad/{e['id']}", q=e["question"], gold=sorted(set(e["answers"]["text"])),
                 material=sentences(e["context"])))
    hp = load_dataset("hotpotqa/hotpot_qa", "distractor")
    for split, name in (("train", "hotpot_train"), ("validation", "hotpot_eval")):
        for e in hp[split]:
            sup = {t for t, _ in zip(e["supporting_facts"]["title"], e["supporting_facts"]["sent_id"])}
            paras = list(zip(e["context"]["title"], e["context"]["sentences"]))
            gold_p = [p for p in paras if p[0] in sup]
            other = [p for p in paras if p[0] not in sup]
            r = random.Random(e["id"])
            pick = gold_p + ([r.choice(other)] if other else [])
            r.shuffle(pick)
            mat = [s.strip() for _, ss in pick for s in ss if s.strip()]
            out[name].append(dict(src="hotpot", key=f"hotpot/{e['id']}", q=e["question"], gold=[e["answer"]], material=mat))
    mu = load_dataset("dgslibisey/MuSiQue")
    for split, name in (("train", "musique_train"), ("validation", "musique_eval")):
        for e in mu[split]:
            if not e["answerable"]:
                continue
            sup = [p for p in e["paragraphs"] if p["is_supporting"]]
            other = [p for p in e["paragraphs"] if not p["is_supporting"]]
            r = random.Random(e["id"])
            pick = sup + ([r.choice(other)] if other else [])
            r.shuffle(pick)
            mat = [s for p in pick for s in sentences(p["paragraph_text"])]
            out[name].append(dict(src="musique", key=f"musique/{e['id']}", q=e["question"],
                                  gold=sorted({e["answer"], *e["answer_aliases"]}), material=mat))
    return out


def build_items(limit=0):
    from turnstream.data.decontam import grams as _grams, test_grams
    src = load_sources()
    test = test_grams()
    rng = random.Random(0)
    st = collections.Counter()
    sel = {}
    for name, pool in src.items():
        rng.shuffle(pool)
        kind = name.split("_")[0]
        n = N_EVAL if name.endswith("_eval") else N_TRAIN[kind]
        if limit:
            n = min(n, limit)
        got = []
        for it in pool:
            if len(got) >= n:
                break
            if not MIN_SENT <= len(it["material"]) <= MAX_SENT:
                st[f"{name}_skip_length"] += 1
                continue
            r0, fmt, lead = first_round(it["q"], rng)
            rounds = [r0] + it["material"]
            if _grams(" ".join(rounds)) & test:
                st[f"{name}_skip_8gram"] += 1
                continue
            got.append(dict(it, rounds=rounds, fmt=fmt, lead=lead, split="eval" if name.endswith("_eval") else "train",
                            id=f"qfirst/{name}/{len(got)}"))
        sel[name] = got
        st[f"{name}_items"] = len(got)
    return sel, st


def lenient_ok(reply: str, answer, gold) -> bool:
    """Generation filter (not the eval scorer): the extracted answer matches (containment or token F1 >= 0.5), or the
    normalised gold occurs in a short final reply (<= 40 words). The SQuAD extractor takes the first bold span, so
    "**Answer:** X" yields the label "Answer:"; the eval keeps that scorer for comparability with Stages A / B."""
    from turnstream.episodes import norm_qa, same_answer
    if same_answer(answer, gold, "squad"):
        return True
    r = norm_qa(reply or "")
    return bool(r) and len(r.split()) <= 40 and any(norm_qa(g) and f" {norm_qa(g)} " in f" {r} " for g in gold)


def cmd_gen(a):
    from transformers import AutoTokenizer
    from vllm import LLM

    from turnstream.prompts import LIVEMIND_SYS_T
    from turnstream.render.event import END_MARK
    from turnstream.episodes import run_episodes, same_answer
    from turnstream.prompts import BASE
    os.makedirs(OUT, exist_ok=True)
    sel, st = build_items(a.limit)
    si, sn = map(int, a.shard.split("/"))
    with open(f"{OUT}/qfirst_eval.jsonl" if si == 0 else os.devnull, "w") as f:
        for name in sorted(sel):
            if name.endswith("_eval"):
                for it in sel[name]:
                    f.write(json.dumps(it) + "\n")
    train = [it for name in sorted(sel) if name.endswith("_train") for it in sel[name]]
    train = train[si::sn]
    tk = AutoTokenizer.from_pretrained(BASE, **hf_kw(BASE))
    llm = LLM(BASE, **vllm_kw(BASE), dtype="bfloat16", seed=0, gpu_memory_utilization=a.gpu_mem, max_model_len=16384,
              enable_prefix_caching=True)
    specs = []
    for i, it in enumerate(train):
        rounds = list(it["rounds"])
        rounds[-1] = (rounds[-1] + END_MARK).strip()
        specs.append(dict(eid=str(i), group=it["key"], branch="real", bidx=0, sys=LIVEMIND_SYS_T, rounds=rounds,
                          split=len(rounds), a_tgt=it["gold"], gold=it["gold"], L_ref=256, task="squad",
                          think_only_until=len(rounds) - 1))
    res = run_episodes(llm, tk, specs, n=K, temperature=0.6, top_p=0.95, top_k=20, max_round=1024, max_final=2048)
    by = collections.defaultdict(list)
    for r in res:
        by[int(r["eid"])].append(r)
    tag = f".{si}of{sn}" if sn > 1 else ""
    allf = open(f"{OUT}/qfirst_samples{tag}.jsonl", "w")  # every sample, for re-filtering without regeneration
    with open(f"{OUT}/qfirst_gen{tag}.jsonl", "w") as f:
        for i, it in enumerate(train):
            st[f"{it['src']}_train_candidates"] += 1
            kept = None
            for r in by[i]:
                reply = r["turns"][-1]["out"]
                ok = r["truncated"] == 0 and lenient_ok(reply, r["answer"], it["gold"])
                allf.write(json.dumps(dict(key=it["key"], src=it["src"], gold=it["gold"], answer=r["answer"], reply=reply,
                                           truncated=r["truncated"], ok=ok)) + "\n")
                st[f"{it['src']}_samples"] += 1
                st[f"{it['src']}_samples_match"] += ok
                pre = any(t["out"].strip() for t in r["turns"][:-1])
                st[f"{it['src']}_samples_output_before_end"] += pre
                if ok and not pre and kept is None:
                    kept = r
            if kept is None:
                continue
            st[f"{it['src']}_kept"] += 1
            f.write(json.dumps(dict(it, turns=[dict(think=t["think"], out=t["out"], n_tok=t["n_tok"]) for t in kept["turns"]],
                                    answer=kept["answer"])) + "\n")
    allf.close()
    json.dump(dict(sorted(st.items())), open(f"{OUT}/qfirst_gen{tag}.stats.json", "w"), indent=1)
    print(json.dumps(dict(sorted(st.items()))), flush=True)


def to_trace(g: dict, form: str = "question_first") -> dict:
    """A kept generation as a trace: one user segment per round; per round its think (dep = that round); the reply in
    the last round. Rendered with pauses like b2p."""
    from turnstream.prompts import DEFAULT_SYS_P, LIVEMIND_SYS_TP
    from turnstream.prompts import SYSTEM_PROMPT
    tid = f"{'qf' if form == 'question_first' else 'c2'}/{g['key']}"
    u = random.Random(f"0/{tid}").random()
    mix, sp = ("livemind_tp", LIVEMIND_SYS_TP) if u < 0.5 else ("default_p", DEFAULT_SYS_P) if u < 0.75 else ("default", SYSTEM_PROMPT)
    n = len(g["rounds"])
    user = [dict(id=f"u{k}", text=s + (" " if k < n - 1 else ""), dep={}) for k, s in enumerate(g["rounds"])]
    out = []
    for r, t in enumerate(g["turns"]):
        if t["think"]:
            out.append(dict(id=f"t{r}", text=t["think"] + "\n", dep={"user": r + 1}, kind="think"))
        if t["out"] and r == n - 1:
            out.append(dict(id=f"o{r}", text=t["out"] + "\n", dep={"user": n}, kind="final"))
    return dict(id=tid, task="general",
                streams=[dict(name="system", role="static", text=sp), dict(name="user", role="input", segments=user),
                         dict(name="answer", role="output", segments=out)],
                source=dict(dataset={"squad": "rajpurkar/squad", "hotpot": "hotpotqa/hotpot_qa",
                                     "musique": "dgslibisey/MuSiQue", "general": "stage_b_general",
                                     "dolly": "databricks/databricks-dolly-15k"}[g["src"]], key=g["key"], form=form,
                            fmt=g["fmt"], lead=g["lead"], op="plain", mix=mix, wait_text="[wait]",
                            pause_render=dict(kstar=1, jitter=1, false_end=0.0),
                            generator=dict(level="l2s_t", model="base", thinking=True, instruction="LIVEMIND_SYS_T",
                                           sampling=dict(temperature=0.6, top_p=0.95, top_k=20, max_round=1024,
                                                         max_final=2048))),
                dep_meta=dict(method="causal_by_construction"), answer=dict(gold=g["gold"]) if g.get("gold") else {},
                arrival=None)


def cmd_build(a):
    from turnstream.trace import Trace
    import glob
    files = sorted(glob.glob(f"{OUT}/qfirst_gen.*of*.jsonl")) or [f"{OUT}/qfirst_gen.jsonl"]
    gen = [json.loads(l) for p in files for l in open(p)]
    st = collections.Counter()
    with open(f"{D_SA}/qfirst_traces.jsonl", "w") as f:
        for g in gen:
            d = to_trace(g)
            Trace.from_dict(d).validate()
            f.write(json.dumps(d) + "\n")
            st[g["src"]] += 1
            st[f"mix_{d['source']['mix']}"] += 1
            st["rounds"] += len(g["rounds"])
            st["think_tok"] += sum(t["n_tok"] for t in g["turns"][:-1])
            st["final_tok"] += g["turns"][-1]["n_tok"]
    n = len(gen)
    out = dict(sorted(st.items()), n=n, mean_rounds=round(st["rounds"] / max(1, n), 1),
               mean_think_tokens_before_end=round(st["think_tok"] / max(1, n)),
               mean_final_round_tokens=round(st["final_tok"] / max(1, n)))
    json.dump(out, open(f"{OUT}/qfirst_traces.stats.json", "w"), indent=1)
    print(json.dumps(out))


def cmd_samples(a):
    from transformers import AutoTokenizer

    from turnstream.arrival import Arrival
    from turnstream.render.core import Tok
    from turnstream.render.event import render_event
    from turnstream.prompts import BASE
    from turnstream.trace import Trace
    tk = AutoTokenizer.from_pretrained(BASE, **hf_kw(BASE))
    tok = Tok(tk, add_wait=False)
    rows = [json.loads(l) for l in open(f"{D_SA}/qfirst_traces.jsonl")]
    seen = set()
    for d in rows:
        s = d["source"]["dataset"]
        if s in seen or len(seen) >= a.n:
            continue
        seen.add(s)
        r = render_event(Trace.from_dict(d), tok, arrival=Arrival(seed=0))
        print(f"### {d['id']} ({s}; prompt {d['source']['mix']}; gold {d['answer']['gold']}) tokens {r.meta['n_tokens']}")
        for i, x in enumerate(r.meta["rounds"]):
            print(f"  {i:2d} U: {x['user'][:90]!r}\n     T: {x['think'][:90]!r}\n     O: {x['out'][:120]!r}")


def cmd_rl_pool(a):
    """Question-first RL items (Stage C RL): from the train splits, none of the SFT generation candidates and none of
    the eval items; same filters; no generation (the reward is the gold match)."""
    from turnstream.data.decontam import grams as _grams, test_grams
    sel, _ = build_items()
    used = {it["key"] for v in sel.values() for it in v}
    src = load_sources()
    test = test_grams()
    rng = random.Random(1)
    st = collections.Counter()
    with open(f"{OUT}/qfirst_rl.jsonl", "w") as f:
        for name in ("squad_train", "hotpot_train", "musique_train"):
            pool = [it for it in src[name] if it["key"] not in used]
            rng.shuffle(pool)
            n = 0
            for it in pool:
                if n >= a.n_rl:
                    break
                if not MIN_SENT <= len(it["material"]) <= MAX_SENT:
                    continue
                r0, fmt, lead = first_round(it["q"], rng)
                rounds = [r0] + it["material"]
                if _grams(" ".join(rounds)) & test:
                    st[f"{name}_skip_8gram"] += 1
                    continue
                f.write(json.dumps(dict(it, rounds=rounds, fmt=fmt, lead=lead, split="rl", id=f"qfirst_rl/{name}/{n}")) + "\n")
                n += 1
            st[f"{name}_rl"] = n
    print(json.dumps(dict(st)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "build", "samples", "rl_pool"])
    ap.add_argument("--n_rl", type=int, default=500)
    ap.add_argument("--gpu_mem", type=float, default=0.85, help="gen: vLLM gpu_memory_utilization")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=2)
    a = ap.parse_args()
    {"gen": cmd_gen, "build": cmd_build, "samples": cmd_samples, "rl_pool": cmd_rl_pool}[a.cmd](a)


if __name__ == "__main__":
    main()
