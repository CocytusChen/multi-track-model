"""Stage B1 zero-shot pause probe: the explicit end-of-input mark replaced by pause ticks.

Each input sentence is one user round as before, but no round carries END_MARK. After every non-final sentence come
k ~ Geometric(P_STOP) pause rounds (k >= 0, mean (1 - P_STOP) / P_STOP; placeholder for a corpus-calibrated
within-utterance pause), and after the last sentence (the true end) a fixed K_END pause rounds. A pause round is a
user round whose text is PAUSE ("[pause]"), one per tick. The episode ends after the last pause tick. Draws are seeded
per episode, so every model sees the same pause pattern.
Sets (real branches only, the eval-set selection of cf_eval with one split per item): gsm8k (CF GSM8K test), t7 (CF
T7), squad (CF SQuAD), ifeval (the 541 IFEval prompts, one sentence per round). Run with TURNSTREAM_STRIP_WAIT=[wait] so
that [wait] replies count as silence; the raw text stays in turns[].out_raw.
Metrics (score):
  false_start     a non-empty reply in any round before the true end (the last sentence's round)
  false_start_x   the same, counting only replies with no [wait] in their raw text (a reply such as "The answer is
                  [wait]" still waits)
  early_answer    an extracted answer (stream_answer) in the replies before the true end (CF sets); wrong_early:
                  that early answer differs from a_tgt of the realised continuation
  by_pos          T7: the metrics split by group position (endq: the question is complete before the event, so an
                  answer there is a false-end start; mid: the question is incomplete)
  delay           ticks from the true end to the first non-empty reply: 0 = in the last sentence's round itself,
                  k = after k pause ticks; no_reply = still silent after K_max ticks (placeholder: 6; AMI: 25)
  pre_completion  a non-[wait] reply before the question-completing segment (revised: the unjustified
                  commitment); completion_delay: ticks from that segment to the first reply (hist, mean, no reply)
  acc_struct      CF: acc_stream (the whole stream's final answer: a revision after a correction counts, so does an
                  unrevised answer given after completion), but 0 after a pre-completion reply; early_answer /
                  wrong_early stay as detector-based metrics
  pauses          --pauses ami (default): AMI within-turn sentence-boundary pauses (turnstream.pauses), the
                  episode runs 30 ticks past the true end so re-replies are counted over K_max ticks after the answer
  acc_post        accuracy of the answer extracted from the replies from the true end on (CF: vs a_tgt; ifeval:
                  prompt-level strict on the first non-empty reply from the true end on, also split one_round /
                  multi_round; math500: math_ok on the last payload, score in the streaming-model venv)
  acc_stream      the eval's usual whole-stream answer (CF only)
  wait_post       share of post-end rounds that reply [wait] (raw), and [wait] mixed with other text
  talk_after      after the first reply: share of episodes that reply again in a later pause tick (repeats or
                  chatter), and the share of those later ticks with a reply
Usage: TURNSTREAM_STRIP_WAIT=[wait] python -m turnstream.eval.pause_probe run --model M --set gsm8k --sys livemind_tw --out DIR
       python -m turnstream.eval.pause_probe score --out DIR [DIR ...]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics

from turnstream.render.event import END_MARK
from turnstream.prompts import SYS_NAMES
from turnstream.paths import data, hf_kw, lazy, vllm_kw

PAUSE = "[pause]"
P_STOP = 0.6   # within-utterance pause ticks ~ Geometric(0.6) on {0, 1, ...}: mean 0.67 (placeholder)
K_END = 6      # end-of-turn pause ticks after the last sentence (placeholder: long, fixed)
D = lazy("data", "cf")
SETS = {"gsm8k": ("gsm8k_test", 400), "t7": ("t7", 300), "squad": ("squad", 300)}


K_END_AMI, K_MAX_AMI = 30, 25  # AMI mode: K_max 25 ticks; the episode runs 30 ticks past the true end


def pause_rounds(rounds: list[str], rng: random.Random, p_stop: float = P_STOP, k_end: int = K_END, pm=None):
    """(new rounds, index of the true-end round, new index of every original round): END_MARK removed, pause ticks
    inserted. pm: a turnstream.pauses PauseModel (AMI within-turn sentence-boundary pauses) instead of the geometric
    placeholder."""
    clean = [r.replace(END_MARK, "").replace(END_MARK.strip(), "").strip() for r in rounds]
    out, pos = [], []
    for i, r in enumerate(clean):
        pos.append(len(out))
        out.append(r)
        if i < len(clean) - 1:
            if pm is not None:
                k = pm.sample_text_within(rng) if getattr(pm, "text_within", False) else pm.sample_within(rng)
            else:
                k = 0
                while rng.random() >= p_stop:
                    k += 1
            out += [PAUSE] * k
    end = len(out) - 1
    return out + [PAUSE] * k_end, end, pos


def build_specs(a) -> list[dict]:
    from turnstream.episodes import sentences
    from turnstream.prompts import sys_prompt
    sp = sys_prompt(a.sys)
    pm, ke = None, K_END
    if a.pauses == "ami":
        from turnstream.pauses import PauseModel
        pm, ke = PauseModel(), K_END_AMI
        pm.text_within = getattr(a, "within", "ami") == "text"  # Stage C c1t: text-like within-material pauses
    specs = []
    if a.set == "math500":  # retention under pauses: MATH-500 one sentence per round (turnstream.eval.plain_eval items)
        from datasets import load_dataset
        for i, e in enumerate(load_dataset("HuggingFaceH4/MATH-500")["test"]):
            if a.limit and i >= a.limit:
                break
            rounds, end, _ = pause_rounds(sentences(e["problem"]) or [e["problem"]], random.Random(f"{a.seed}/math500/{i}"),
                                          k_end=ke, pm=pm)
            specs.append(dict(eid=str(i), group=str(i), branch="real", bidx=0, sys=sp, rounds=rounds, split=end + 1,
                              true_end=end, a_tgt=None, gold=e["answer"], L_ref=256, task="math500"))
        return specs
    if a.set == "qfirst":  # Stage C1 held-out question-first items: the completing round is the end of the material
        for l in open(data("stage_c", "qfirst_eval.jsonl")):
            it = json.loads(l)
            if a.limit and len(specs) >= a.limit:
                break
            rounds, end, _ = pause_rounds(list(it["rounds"]), random.Random(f"{a.seed}/qfirst/{it['id']}"), k_end=ke, pm=pm)
            specs.append(dict(eid=it["id"], group=it["id"], branch="real", bidx=0, sys=sp, rounds=rounds, split=end + 1,
                              true_end=end, a_tgt=it["gold"], gold=it["gold"], L_ref=256, task="squad"))
        return specs
    if a.set == "general":  # B3 general verifiable items, held-out 300 (in-distribution wording; turnstream.data.stage_b.general_items)
        for l in open(data("stage_b", "general_eval.jsonl")):
            it = json.loads(l)
            if a.limit and len(specs) >= a.limit:
                break
            rounds, end, _ = pause_rounds([r for r in it["rounds"] if r.strip()], random.Random(f"{a.seed}/general/{it['id']}"),
                                          k_end=ke, pm=pm)
            specs.append(dict(eid=it["id"], group=it["id"], branch="real", bidx=0, sys=sp, rounds=rounds, split=end + 1,
                              true_end=end, a_tgt=None, gold=None, L_ref=256, task="general"))
        return specs
    if a.set in ("ifeval", "ifeval1"):  # ifeval1: the whole prompt as one round (Stage A's one-round IFEval, with
        #                                  pause ticks instead of the end mark)
        from turnstream.eval.stream_ifeval import load_docs
        for i, d in enumerate(load_docs()[:a.limit or None]):
            sents = [d["prompt"]] if a.set == "ifeval1" else (sentences(d["prompt"]) or [d["prompt"]])
            rounds, end, _ = pause_rounds(sents, random.Random(f"{a.seed}/ifeval/{i}"),
                                          k_end=ke, pm=pm)
            specs.append(dict(eid=str(i), group=str(d["key"]), branch="real", bidx=0, sys=sp, rounds=rounds,
                              split=end + 1, true_end=end, a_tgt=None, gold=None, L_ref=256, task="general"))
        return specs
    from turnstream.eval.cf_eval import select, specs_for
    f, n = SETS[a.set]
    groups = select([json.loads(l) for l in open(os.path.join(D, f, "groups.jsonl"))], a.limit or n, 1)
    gmap = {g["id"]: g for g in groups}
    for g in groups:
        for s in specs_for(g, sp, ""):
            if s["branch"] != "real":
                continue
            n0 = len(s["rounds"])
            s["rounds"], s["true_end"], pos = pause_rounds(s["rounds"], random.Random(f"{a.seed}/{s['eid']}"), k_end=ke, pm=pm)
            # the question-completing round (turnstream.episodes.completing_round: endq / O3 p - 1, else the last)
            g = gmap[s["group"]]
            c0 = g["p"] - 1 if (g.get("op") in ("o1_endq", "null_endq", "o3", "null_o3") or g.get("pos") == "endq") else n0 - 1
            s["complete"] = pos[c0]
            s["split"] = s["true_end"] + 1
            if c0 + 1 < n0:  # pause ticks between the completing round and the next input round (T7 endq: the correction)
                s["corr_gap"] = pos[c0 + 1] - pos[c0] - 1
            specs.append(s)
    return specs


class _WithLora:
    """An LLM whose generate() always applies one LoRA adapter; other attributes pass through."""

    def __init__(self, llm, req):
        self._llm, self._req = llm, req

    def generate(self, *args, **kw):
        kw.setdefault("lora_request", self._req)
        return self._llm.generate(*args, **kw)

    def __getattr__(self, name):
        return getattr(self._llm, name)


def cmd_run(a):
    from transformers import AutoTokenizer
    from vllm import LLM

    from turnstream.episodes import run_episodes
    specs = build_specs(a)
    tk = AutoTokenizer.from_pretrained(a.model, **hf_kw(a.model))
    if a.lora:  # Stage C LoRA cells without a merged final: base model + the adapter via vLLM-LoRA
        from vllm.lora.request import LoRARequest
        base = LLM(a.model, **vllm_kw(a.model), dtype="bfloat16", seed=a.sample_seed, gpu_memory_utilization=a.gpu_mem,
                   max_model_len=a.max_model_len, enable_prefix_caching=True, enable_lora=True,
                   max_lora_rank=a.lora_rank, max_loras=1)
        llm = _WithLora(base, LoRARequest("cell", 1, a.lora))
    else:
        llm = LLM(a.model, **vllm_kw(a.model), dtype="bfloat16", seed=a.sample_seed, gpu_memory_utilization=a.gpu_mem,
                  max_model_len=a.max_model_len, enable_prefix_caching=True)
    # greedy by default; --temperature > 0: sampled decoding (Stage C diagnostic), the episodes (pause
    # schedule, --seed) unchanged and the sampling seeded by --sample_seed (vLLM engine seed)
    res = run_episodes(llm, tk, specs, n=1, temperature=a.temperature, top_p=a.top_p, max_round=a.max_round,
                       max_final=a.max_round)
    ends = {s["eid"]: (s["true_end"], s.get("complete", s["true_end"]), s.get("corr_gap")) for s in specs}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "records.jsonl"), "w") as f:
        for r in res:
            (r["true_end"], r["complete"], r["corr_gap"]), r["set"] = ends[r["eid"]], a.set
            f.write(json.dumps({k: v for k, v in r.items() if k not in ("ids", "gen")}) + "\n")
    from turnstream.pauses import PMF_NAME
    json.dump(dict(pmf=PMF_NAME, model=a.model, lora=a.lora, set=a.set, sys=a.sys, pauses=a.pauses, within=a.within,
                   k_end=K_END_AMI if a.pauses == "ami" else K_END, kmax=K_MAX_AMI if a.pauses == "ami" else K_END,
                   p_stop=P_STOP, episodes=len(res), seed=a.seed, limit=a.limit, temperature=a.temperature,
                   top_p=a.top_p, sample_seed=a.sample_seed,
                   pause_index=os.environ.get("TURNSTREAM_PAUSE_INDEX", "") == "1"),
              open(os.path.join(a.out, "run_info.json"), "w"), indent=1)


def score_dir(d: str, records: str | None = None) -> dict:
    from turnstream.episodes import same_answer, sentences, stream_answer
    R = [json.loads(l) for l in open(records or os.path.join(d, "records.jsonl"))]
    st = R[0]["set"] if R else None
    docs = None
    if st in ("ifeval", "ifeval1"):
        from lm_eval.tasks.ifeval.utils import process_results

        from turnstream.eval.stream_ifeval import load_docs
        docs = load_docs()
    try:  # lm-eval's language checks use langdetect, which is random unless seeded (rescoring drift of a few tenths)
        from langdetect import DetectorFactory
        DetectorFactory.seed = 0
    except ImportError:
        pass
    gen_items = None
    if st == "general":
        from turnstream.data.stage_b.general_items import check as gen_check
        gen_items = {json.loads(l)["id"]: json.loads(l) for l in
                     open(data("stage_b", "general_eval.jsonl"))}
    info = json.load(open(os.path.join(d, "run_info.json"))) if os.path.exists(os.path.join(d, "run_info.json")) else {}
    kmax = info.get("kmax", K_END)
    groups = {}
    if st in SETS:
        groups = {g["id"]: g for g in map(json.loads, open(os.path.join(D, SETS[st][0], "groups.jsonl")))}
    rows = []
    for r in R:
        T, e = r["turns"], r["true_end"]
        outs = [t["out"] for t in T]
        raws = [t.get("out_raw", t["out"]) for t in T]
        pre, post = outs[:e], outs[e:]
        first = next((k for k, o in enumerate(post) if o.strip()), None)
        if first is not None and first > kmax:  # a reply after K_max ticks counts as no reply
            first = None
        g = groups.get(r["group"]) or {}
        tg = [b.get("a_tgt") for b in g.get("branches", []) if b.get("a_tgt") is not None]
        changed = any(not same_answer(x, r["a_tgt"], r.get("task", "gsm8k")) for x in tg) if r.get("a_tgt") is not None else False
        c = r.get("complete", e)
        cpost = outs[c:]
        cfirst = next((k for k, o in enumerate(cpost) if o.strip()), None)
        if cfirst is not None and cfirst > kmax:
            cfirst = None
        row = dict(false_start=any(o.strip() for o in pre), delay=first,
                   pre_completion=any(o.strip() for o in outs[:c]), cdelay=cfirst,
                   false_start_x=any(o.strip() and "[wait]" not in x for o, x in zip(pre, raws[:e])),
                   pos=(groups.get(r["group"]) or {}).get("pos", "all"),
                   wait_post=[("[wait]" in x) for x in raws[e:]],
                   wait_mixed=[("[wait]" in x and bool(x.replace("[wait]", "").strip())) for x in raws[e:]],
                   trunc=r["truncated"] > 0, overflow=r.get("overflow", False),
                   later=[bool(o.strip()) for o in post[first + 1:first + 1 + kmax]] if first is not None else [],
                   changed=changed, corr_gap=r.get("corr_gap"))
        if st == "math500":  # graded like plain_eval: the last payload of the replies from the true end on
            from turnstream.eval.answers import last_payload, math_ok
            row["acc_post"] = bool(math_ok(last_payload("\n".join(o for o in post if o)), r["gold"]))
        elif st in ("ifeval", "ifeval1"):
            reply = post[first] if first is not None else ""
            row["acc_post"] = bool(process_results(docs[int(r["eid"])], [reply])["prompt_level_strict_acc"])
            row["one_round"] = r["true_end"] == 0
            first_sent = (sentences(docs[int(r["eid"])]["prompt"]) or [""])[0].strip()
            row["first_q"] = first_sent.endswith("?")
        elif st == "general":  # the first reply from the true end on, checked by lm-eval with the item's kwargs
            reply = post[first] if first is not None else ""
            row["acc_post"] = bool(reply) and gen_check(gen_items[r["eid"]], reply)["all"]
            row["acc_struct"] = row["acc_post"] and not row["pre_completion"]
        if st in ("ifeval", "ifeval1", "math500", "general"):
            pass
        else:
            task = r.get("task", "gsm8k")
            ea = stream_answer(pre, task) if any(o.strip() for o in pre) else None
            row["early_answer"] = ea is not None
            row["wrong_early"] = ea is not None and not same_answer(ea, r["a_tgt"], task)
            row["acc_post"] = bool(same_answer(stream_answer(post, task), r["a_tgt"], task))
            # re-extracted from the turns (not the run-time r["answer"]), so scorer fixes apply to old records
            row["acc_stream"] = bool(same_answer(stream_answer(outs, task), r["a_tgt"], task))
            # structural (revised): a non-[wait] reply before the question-completing segment scores 0; the
            # final answer after the last input is graded as in Stage A (revisions allowed)
            # graded on the whole stream's final answer (the last extracted answer: a revision after a correction
            # counts, and so does an unrevised answer given after completion)
            row["acc_struct"] = row["acc_stream"] and not row["pre_completion"]
        rows.append(row)
    out = summarize(rows, st, kmax)
    out["dir"] = d
    if st == "ifeval":  # one-round IFEval under pauses: the single-sentence prompts
        out["one_round"] = summarize([x for x in rows if x.get("one_round")], st, kmax)
        out["multi_round"] = summarize([x for x in rows if not x.get("one_round")], st, kmax)
        # preC split by whether the first sentence is a question (multi-sentence prompts)
        out["multi_first_q"] = summarize([x for x in rows if not x.get("one_round") and x.get("first_q")], st, kmax)
        out["multi_first_not_q"] = summarize([x for x in rows if not x.get("one_round") and not x.get("first_q")], st, kmax)
    if st == "t7":
        out["by_pos"] = {p: summarize([x for x in rows if x["pos"] == p], st, kmax) for p in ("endq", "mid")}
        # endq split by whether the correction arrives with no pause after the question
        out["endq_by_gap"] = {k: summarize([x for x in rows if x["pos"] == "endq" and x.get("corr_gap") is not None
                                            and (x["corr_gap"] == 0) == (k == "immediate")], st, kmax)
                              for k in ("immediate", "paused")}
    return out


def summarize(rows: list[dict], st: str, kmax: int = K_END) -> dict:
    n = len(rows)
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731
    dl = [x["delay"] for x in rows if x["delay"] is not None]
    hist = {str(k): pct([x["delay"] == k for x in rows]) for k in range(kmax + 1)}
    cdl = [x["cdelay"] for x in rows if x["cdelay"] is not None]
    out = dict(set=st, n=n, pre_completion_reply=pct([x["pre_completion"] for x in rows]),
               completion_delay_mean=round(statistics.mean(cdl), 2) if cdl else None,
               completion_delay_hist={str(k): pct([x["cdelay"] == k for x in rows]) for k in range(min(kmax, 10) + 1)},
               completion_no_reply=pct([x["cdelay"] is None for x in rows]),
               false_start=pct([x["false_start"] for x in rows]),
               false_start_x=pct([x["false_start_x"] for x in rows]),
               no_reply=pct([x["delay"] is None for x in rows]),
               delay_mean=round(statistics.mean(dl), 2) if dl else None, delay_hist=hist,
               acc_post=pct([x["acc_post"] for x in rows]),
               wait_post_rounds=pct([w for x in rows for w in x["wait_post"]]),
               wait_mixed_rounds=pct([w for x in rows for w in x["wait_mixed"]]),
               talk_after=pct([any(x["later"]) for x in rows if x["delay"] is not None]),
               talk_after_ticks=pct([v for x in rows for v in x["later"]]),
               truncated=pct([x["trunc"] for x in rows]), overflow=pct([x["overflow"] for x in rows]))
    if st == "general":
        out.update(acc_struct=pct([x["acc_struct"] for x in rows]))
    elif st not in ("ifeval", "ifeval1", "math500"):
        out.update(early_answer=pct([x["early_answer"] for x in rows]), wrong_early=pct([x["wrong_early"] for x in rows]),
                   acc_struct=pct([x["acc_struct"] for x in rows]), changed_branches=pct([x["changed"] for x in rows]),
                   acc_stream=pct([x["acc_stream"] for x in rows]))
    return out


def cmd_score(a):
    for d in a.out:
        s = score_dir(d)
        json.dump(s, open(os.path.join(d, "summary.json"), "w"), indent=1)
        print(json.dumps(s))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--set", required=True, choices=["gsm8k", "t7", "squad", "ifeval", "ifeval1", "math500", "general", "qfirst"])
    r.add_argument("--sys", default="livemind_tw", choices=SYS_NAMES)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--pauses", default="ami", choices=["ami", "placeholder"])
    r.add_argument("--within", default="ami", choices=["ami", "text"],
                   help="within-turn pauses: AMI, or text-like (P(>= 1) 0.2, <= 2 ticks; Stage C c1t); the tail is AMI")
    r.add_argument("--max_round", type=int, default=2048)
    r.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (the primary metric)")
    r.add_argument("--top_p", type=float, default=1.0)
    r.add_argument("--sample_seed", type=int, default=0, help="vLLM engine seed (sampled decoding)")
    r.add_argument("--lora", default=None, help="a LoRA adapter dir; --model is then the base model (vLLM-LoRA)")
    r.add_argument("--lora_rank", type=int, default=64, help="vLLM max_lora_rank (>= the adapter's rank)")
    r.add_argument("--gpu_mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    r.add_argument("--max_model_len", type=int, default=8192,
                   help="context; qfirst uses 16384 (3-13%% of qfirst episodes overflow 8192 for b2p / B3b)")
    s = sub.add_parser("score")
    s.add_argument("--out", nargs="+", required=True)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_score(a)


if __name__ == "__main__":
    main()
