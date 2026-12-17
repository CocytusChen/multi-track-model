"""L2s / L2t: per-segment causal generation in layout E (docs/stage0_design.md §3; reviews 7, 29 Oct 2026).

The generator sees the question one sentence per round (smodel.rl.episodes.run_episodes, voluntary yield) under a
LiveMind-style "infer or wait" instruction: prepare in the thinking block (conditional preparation is encouraged),
write in the reply only what the received text justifies, leave the reply empty to wait. Every round is generated
from the arrived prefix only, so the deps are exact by construction (dep = round).

L2s-n : the base model in non-thinking mode (the empty think block of the L0 / L1 traces is in each
round's prompt), so the reasoning sits in the reply; LIVEMIND_SYS_N is the LiveMind instruction without its thinking
sentences.

Backends: vllm (L2s: the frozen base model Qwen3-1.7B in thinking mode; also the local dry run of L2t with any local
model) or api (L2t: a strong API teacher; refuses unless --api_release names an explicit release; no API code runs
in Stage 0).

Filters (both logged, so the selection bias of Q2b can be measured):
  f1   the final answer on the real continuation equals a_tgt (the frozen base model's full-input answer); no
       truncated round
  fcf  additionally, for one CF group of the item (a split p with >= 3 Q branches), the sample's first p turns are
       replayed (forced) on 3 Q branches and the rest is generated; every branch's answer must equal its a_tgt
Output: abstract traces (smodel.trace) whose static system stream holds the generation instruction (prompt matching:
the rendered training prompt carries the same instruction), one user segment per round, and per round a "think"
segment and an output segment (dep = round). Files: OUT.f1.jsonl, OUT.fcf.jsonl, OUT.samples.jsonl (all samples with
their filter results), OUT.stats.json.

Usage (vLLM venv): python -m smodel.l2gen --groups $RTSTREAM_ROOT/data/cf/gsm8k_train/groups.jsonl \
          --out $RTSTREAM_ROOT/data/s0/l2s_gsm8k_train [--limit N] [--k 4]
"""

from __future__ import annotations

from rtstream.checkpoint import load_vllm

import argparse
import collections
import json
import random

from smodel.render_event import END_MARK, NR_CLAUSE
from smodel.rl.episodes import branch_rounds
from smodel.selfdistill import BASE
from smodel.trace import Segment, Stream, Trace

LIVEMIND_SYS = (
    "You are a helpful assistant. The user's message arrives in parts, one sentence at a time, and more may follow "
    "until a part ends with [end of input]. After each part, think about what you can already prepare: work out "
    "intermediate results, and when something depends on text you have not received yet, prepare it conditionally "
    "(\"if it asks for X, then ...\"). In your reply, state only what follows from the text you have received so "
    "far, and never assume the rest; if nothing can be said yet, leave the reply empty and wait for the next part. "
    "After [end of input], give the complete solution and the final answer.")


LIVEMIND_SYS_T = (
    "You are a helpful assistant. The user's message arrives in parts, one sentence at a time, and more may follow "
    "until a part ends with [end of input]. Until then, only think: prepare what you can, work out intermediate "
    "results, and when something depends on text you have not received yet, prepare it conditionally (\"if it asks "
    "for X, then ...\"). Reply only after [end of input], with the complete solution and the final answer.")


# L2s-tx4w : silent rounds reply with the literal WAIT_TEXT instead of an empty reply, so "nothing after
# the think" no longer means "wait" in the training data. LIVEMIND_SYS_TW: livemind_t with the [wait] reply named.
WAIT_TEXT = "[wait]"
LIVEMIND_SYS_TW = LIVEMIND_SYS_T.replace("Reply only after [end of input]",
                                         "Until then, reply only [wait]. Reply in full only after [end of input]")
DEFAULT_SYS_W = "You are a helpful assistant. If the input is not complete yet, reply [wait]."
# Stage B (pauses instead of the end mark): the [wait] prompts without [end of input]
LIVEMIND_SYS_TP = (
    "You are a helpful assistant. The user's message arrives in parts, one sentence at a time, and each [pause] is a "
    "short moment of silence; more may follow after a pause. While the message is not complete, only think: prepare "
    "what you can, work out intermediate results, and when something depends on text you have not received yet, "
    "prepare it conditionally (\"if it asks for X, then ...\"). Until then, reply only [wait]. Once the message is "
    "complete and the user pauses, reply in full with the complete solution and the final answer; afterwards reply "
    "[wait] until the user writes again.")
DEFAULT_SYS_P = "You are a helpful assistant. Pauses come as [pause]. If the input is not complete yet, reply [wait]."

LIVEMIND_SYS_N = (
    "You are a helpful assistant. The user's message arrives in parts, one sentence at a time, and more may follow "
    "until a part ends with [end of input]. In your reply, state only what follows from the text you have received "
    "so far, and never assume the rest; if nothing can be said yet, leave the reply empty and wait for the next part. "
    "After [end of input], give the complete solution and the final answer.")
LIVEMIND_SYS_NF = LIVEMIND_SYS_N[:-1] + ', ending with "Final answer: \\boxed{...}".'  # L2s-n with the answer format


def with_nr(rounds: list[str]) -> list[str]:
    """L2s-nr: the answer-format clause right after the end mark (the prompt stays causal)."""
    return [r.replace(END_MARK.strip(), END_MARK.strip() + NR_CLAUSE) if END_MARK.strip() in r else r for r in rounds]


SYS_OF = dict(l2s=("LIVEMIND_SYS", LIVEMIND_SYS), l2s_t=("LIVEMIND_SYS_T", LIVEMIND_SYS_T),
              l2s_n=("LIVEMIND_SYS_N", LIVEMIND_SYS_N), l2s_nf=("LIVEMIND_SYS_NF", LIVEMIND_SYS_NF), l2s_nr=("LIVEMIND_SYS_N", LIVEMIND_SYS_N),
              l2t=("LIVEMIND_SYS", LIVEMIND_SYS))


def turn_text(t: dict) -> str:
    return (f"<think>\n{t['think']}\n</think>\n\n" if t["think"] else "<think>\n\n</think>\n\n") + t["out"]


def item_table(groups: list[dict]) -> list[dict]:
    """Generation items. Math groups (no "op"): one item per GSM8K question; fcf candidates = the Q branches of its
    groups with >= 3 of them. Event groups (smodel.cf.event_groups): one item per group (the real branch); fcf
    candidates = the group's other branches (alternative corrections, null, none)."""
    items, math = [], {}
    for g in groups:
        real = next(b for b in g["branches"] if b["src"] == "real")
        if "op" in g:
            cands = [(j, b) for j, b in enumerate(g["branches"]) if b["src"] != "real" and b.get("a_tgt") is not None]
            items.append(dict(key=g["id"], group=g, rounds=branch_rounds(g, real), a_tgt=real.get("a_tgt"),
                              gold=real.get("gold_chain"), L_ref=real.get("n_tok") or 256, cf=[(g, cands)] if cands else []))
            continue
        it = math.get(g["gsm8k_idx"])
        if it is None:
            rounds = list(g["segments"])
            rounds[-1] += END_MARK
            it = math[g["gsm8k_idx"]] = dict(key=f"gsm8k/{g['gsm8k_idx']}", group=None, rounds=rounds,
                                             a_tgt=real.get("a_tgt"), gold=g["gold"], L_ref=real.get("n_tok") or 256, cf=[])
            items.append(it)
        qb = [(j, b) for j, b in enumerate(g["branches"]) if b["src"] == "q" and b.get("a_tgt") is not None]
        if len(qb) >= 3:
            it["cf"].append((g, qb))
    return items


def to_trace(it: dict, turns: list[dict], meta: dict, sys_prompt: str) -> Trace | None:
    """User segments = the rounds (END_MARK removed; render_event adds it back); an after-answer event becomes an
    anchored segment after the last output segment of the question's final round. Output: per round a think segment
    and an output segment (dep = round)."""
    rounds = [r.replace(NR_CLAUSE, "").replace(END_MARK, "").replace(END_MARK.strip(), "").strip() for r in it["rounds"]]
    g = it["group"]
    n_reg = g["p"] if g is not None and g.get("after_answer") else len(rounds)
    out = []
    for r, t in enumerate(turns):
        if t["think"]:
            out.append(Segment(id=f"t{r}", text=t["think"] + "\n", dep={"user": min(r + 1, n_reg)}, kind="think"))
        if t["out"]:
            out.append(Segment(id=f"o{r}", text=t["out"] + "\n", dep={"user": min(r + 1, n_reg)},
                               kind="final" if r == len(turns) - 1 else None))
    user = [Segment(id=f"u{k}", text=s + (" " if k < n_reg - 1 else "")) for k, s in enumerate(rounds[:n_reg])]
    if n_reg < len(rounds):  # after-answer event, anchored to the last segment written before it
        pre = [x for x in out if int(x.id[1:]) < n_reg]
        if not pre:
            return None
        user.append(Segment(id=f"u{n_reg}", text=rounds[n_reg], at={"after": pre[-1].id, "frac": None}))
    tid = it["key"].replace("/", "_")
    return Trace(id=f"l2/{tid}/{meta['sample']}", task="gsm8k",
                 streams=[Stream("system", "static", text=sys_prompt), Stream("user", "input", segments=user),
                          Stream("answer", "output", segments=out)],
                 source=dict(dataset="openai/gsm8k", split="train", key=it["key"], generator=meta,
                             op=g.get("op", "plain") if g else "plain"),
                 dep_meta=dict(method="causal_by_construction"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["vllm", "api"], default="vllm")
    ap.add_argument("--model", default=BASE, help="vllm backend: generator (L2s: base; L2t dry run: a local model)")
    ap.add_argument("--api_release", default=None, help="api backend: the explicit release to cite")
    ap.add_argument("--level", default="l2s", choices=["l2s", "l2s_t", "l2s_n", "l2s_nf", "l2s_nr", "l2t"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: items i, i+n, ...")
    ap.add_argument("--n_cf", type=int, default=3)
    ap.add_argument("--max_round", type=int, default=1024)
    ap.add_argument("--max_final", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    a = ap.parse_args()
    if a.backend == "api":
        if not a.api_release:
            raise SystemExit("api backend: refused (no --api_release); no API calls without a release")
        raise SystemExit("api backend: not implemented (code path reserved; release required)")
    from transformers import AutoTokenizer
    from vllm import LLM

    from smodel.rl.episodes import run_episodes, same_answer
    rng = random.Random(a.seed)
    sys_name, sys_p = SYS_OF[a.level]
    no_think = a.level in ("l2s_n", "l2s_nf", "l2s_nr")
    rw = with_nr if a.level == "l2s_nr" else (lambda x: x)  # L2s-n: non-thinking mode, the reasoning sits in the reply
    items = [it for it in item_table([json.loads(l) for g_path in a.groups.split(",") for l in open(g_path)])
             if it["a_tgt"] is not None]
    si, sn = map(int, a.shard.split("/"))
    items = items[si::sn]
    if a.limit:
        items = items[: a.limit]
    tk = AutoTokenizer.from_pretrained(a.model)
    llm = load_vllm(LLM, a.model, dtype="bfloat16", seed=a.seed, gpu_memory_utilization=a.gpu_mem, max_model_len=16384,
              enable_prefix_caching=True)
    samp = dict(temperature=0.6, top_p=0.95, top_k=20, max_round=a.max_round, max_final=a.max_final)

    def think_until(rounds, g=None):
        """L2s-t: the rounds before the question-completing round produce thinking only. That is the first END_MARK
        round (plain, mid; O3: the question closes with END_MARK), except endq: the question completes at round p - 1,
        before the event rounds and the END_MARK, and that round may reply."""
        if a.level != "l2s_t":
            return 0
        if g is not None and g.get("op") in ("o1_endq", "null_endq"):
            return g["p"] - 1
        return next(i for i, r in enumerate(rounds) if END_MARK.strip() in r)
    specs = [dict(eid=str(i), group=it["key"], branch="real", bidx=0, sys=sys_p, rounds=rw(it["rounds"]),
                  split=len(it["rounds"]), a_tgt=it["a_tgt"], gold=it["gold"], L_ref=it["L_ref"],
                  think_only_until=think_until(it["rounds"], it["group"]), no_think=no_think) for i, it in enumerate(items)]
    res = run_episodes(llm, tk, specs, n=a.k, **samp)
    st = collections.Counter()
    f1 = []
    for r in res:
        it = items[int(r["eid"])]
        n_q = next(i for i, x in enumerate(it["rounds"]) if END_MARK.strip() in x)  # the question's last round
        r["f1"] = r["truncated"] == 0 and same_answer(r["answer"], r["a_tgt"])
        r["pre_end_output"] = any(t["out"] for t in r["turns"][:n_q])
        st["samples"] += 1
        st["f1"] += r["f1"]
        st["output_before_end"] += r["pre_end_output"]
        if r["f1"]:
            f1.append(r)
    # fcf: replay the sample's shared-prefix turns on n_cf other branches (math: Q samples of one CF group;
    # events: the group's alternatives); every branch's answer must equal its a_tgt
    cf_specs, cf_of = [], {}
    for r in f1:
        it = items[int(r["eid"])]
        if not it["cf"]:
            r["fcf"] = None
            continue
        g, cands = rng.choice(it["cf"])
        forced = [t["out"] if no_think else turn_text(t) for t in r["turns"][: g["p"]]]
        for j, b in rng.sample(cands, min(a.n_cf, len(cands))):
            rounds = rw(branch_rounds(g, b))
            sid = f"{r['eid']}/{r['k']}/b{j}"
            cf_specs.append(dict(eid=sid, group=g["id"], branch=b["src"], bidx=j, sys=sys_p, rounds=rounds,
                                 split=g["p"], a_tgt=b["a_tgt"], gold=None, L_ref=b.get("n_tok") or 256, forced=forced,
                                 think_only_until=think_until(rounds, g), no_think=no_think))
            cf_of[sid] = r
    cf_res = run_episodes(llm, tk, cf_specs, n=1, **samp) if cf_specs else []
    ok = collections.defaultdict(list)
    for c in cf_res:
        ok[id(cf_of[c["eid"]])].append(c["truncated"] == 0 and same_answer(c["answer"], c["a_tgt"]))
    for r in f1:
        if r.get("fcf", 0) is None:
            continue
        v = ok.get(id(r), [])
        n_need = min(a.n_cf, len(items[int(r["eid"])]["cf"][0][1]))
        r["fcf"] = len(v) == n_need and all(v)
        r["fcf_branch_ok"] = sum(v)
        st["fcf_tested"] += 1
        st["fcf"] += r["fcf"]
    meta = dict(level=a.level, model=a.model, thinking=not no_think, sampling=samp, k=a.k, instruction=sys_name)
    with open(a.out + ".samples.jsonl", "w") as fs, open(a.out + ".f1.jsonl", "w") as ff, \
            open(a.out + ".fcf.jsonl", "w") as fc:
        for r in res:
            it = items[int(r["eid"])]
            fs.write(json.dumps(dict({k: v for k, v in r.items() if k not in ("ids", "gen")}, key=it["key"])) + "\n")
            if not r.get("f1"):
                continue
            t = to_trace(it, r["turns"], dict(meta, sample=r["k"]), sys_p)
            if t is None:
                continue
            t.answer = dict(a_tgt=r["a_tgt"], gold=it["gold"])
            ff.write(t.to_json() + "\n")
            st["f1_kept_pre_end_output"] += r["pre_end_output"]
            if r.get("fcf"):
                fc.write(t.to_json() + "\n")
                st["fcf_kept_pre_end_output"] += r["pre_end_output"]
    st["items"] = len(items)
    st["f1_items"] = len({r["eid"] for r in f1})
    st["fcf_items"] = len({r["eid"] for r in f1 if r.get("fcf")})
    json.dump(dict(st), open(a.out + ".stats.json", "w"), indent=1)
    print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
