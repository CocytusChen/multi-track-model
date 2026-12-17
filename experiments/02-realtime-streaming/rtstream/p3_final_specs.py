"""P3 final tests.
  ret     retention in the streaming format: MATH500 (500; task gsm8k path, gold = the MATH answer, set = math500) and
          IFEval (541; task dolly path with the item's own instructions as constraints, set = ifeval), plus the
          held-out GSM8K 400 and T7 (corr) 299 paste specs from runs/rt_p3/eval_specs; all in the paste form
          -> OUT/specs_ret_{math500,ifeval,gsm8k,t7}.jsonl
  cues    (GPU) Qwen3-8B writes wait cues per category (ask to wait: "hold on, let me find the number"; will continue:
          "wait, I'll read you the rest"; thinking pause: "hmm, let me think how to put it"), deduped against every P2
          remark (rtstream.p3_null_remarks.p2_lists; exact or >= 50% word n-gram overlap), no digits
          -> OUT/wait_cues.json
  wait    the long-wait set: 100 GSM8K held-out items with >= 3 sentences; the cue is inserted after the middle
          sentence (before the question), then the user is silent 5 / 10 / 20 s (spec long_wait) and continues;
          speech slow / mid / fast -> OUT/specs_wait.jsonl (900 specs)
  score_math  (training venv) MATH500 accuracy from a dump: the last \\boxed{} of the final reply, rescore_last.math_ok
  wait_metrics  premature openings during the silence (a reply starts between the cue's end and the first arrival
          after the silence), per silence length; the share of silence steps with thinking vs asleep
Usage: python -m rtstream.p3_final_specs ret|cues|wait OUT_DIR; score_math DUMP; wait_metrics DUMP [DUMP ...]
"""
from __future__ import annotations

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_vllm

import collections
import gzip
import json
import os
import random
import re
import sys

S = rtpaths.root()
E = f"{S}/runs/rt_p3/eval_specs"
T8 = rtpaths.teacher_model()
CUE_CATS = dict(
    ask_wait="a short spoken remark in the middle of asking a question, asking the listener to wait a moment while the "
             "speaker looks something up (for example 'hold on, let me find the number')",
    will_continue="a short spoken remark in the middle of a question saying the rest is coming (for example 'wait, "
                  "I'll read you the rest')",
    thinking_pause="a short spoken hesitation in the middle of a question while the speaker thinks how to go on (for "
                   "example 'hmm, let me think how to put this')")


def _open(p):
    return gzip.open(p, "rt") if p.endswith(".gz") else open(p)


def ret(out):
    from datasets import load_dataset

    import rtstream.p2_build as pb
    from smodel.eval.stream_ifeval import load_docs
    os.makedirs(out, exist_ok=True)
    form = ("paste", None, "ontime")
    orig = pb.input_form
    pb.input_form = lambda r: form  # noqa: E731
    with open(os.path.join(out, "specs_ret_math500.jsonl"), "w") as fo:
        for i, e in enumerate(load_dataset("HuggingFaceH4/MATH-500")["test"]):
            sp = pb.make_spec("gsm8k", (i, e["problem"], e["answer"]), random.Random(f"ret/math500/{i}"), i)
            sp.update(id=f"math500/{i}/paste", src=f"math500/{i}", set="math500", sweep=False)
            fo.write(json.dumps(sp) + "\n")
    with open(os.path.join(out, "specs_ret_ifeval.jsonl"), "w") as fo:
        for i, d in enumerate(load_docs()):
            cons = [dict(id=iid, kwargs=kw) for iid, kw in zip(d["instruction_id_list"], d["kwargs"])]
            src = dict(id=f"ifeval/{i}", rounds=[d["prompt"]], constraints=cons)
            sp = pb.make_spec("dolly", src, random.Random(f"ret/ifeval/{i}"), i)
            sp.update(id=f"ifeval/{i}/paste", set="ifeval", sweep=False)
            fo.write(json.dumps(sp) + "\n")
    pb.input_form = orig
    for name, task in (("gsm8k", "gsm8k"), ("t7", "corr")):
        with open(os.path.join(out, f"specs_ret_{name}.jsonl"), "w") as fo:
            for l in open(f"{E}/specs.jsonl"):
                sp = json.loads(l)
                if sp["task"] == task and sp["kind"] == "paste":
                    fo.write(json.dumps(dict(sp, set=name)) + "\n")
    print({f: sum(1 for _ in open(os.path.join(out, f))) for f in sorted(os.listdir(out)) if f.startswith("specs_ret")})


def cues(out):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from rtstream.p3_null_remarks import grams, norm, p2_lists
    _, allr = p2_lists()
    tok = AutoTokenizer.from_pretrained(T8, **rtpaths.hf_kwargs(T8))
    prompts, meta = [], []
    for cat, desc in CUE_CATS.items():
        msg = f"Write 30 new, varied examples of {desc}. No numbers. Write one per line, starting with '- ', and nothing else."
        for s in range(2):
            prompts.append(tok.apply_chat_template([dict(role="user", content=msg)], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False))
            meta.append(cat)
    llm = load_vllm(LLM, T8, gpu_memory_utilization=0.5, max_model_len=4096, seed=0)
    outs = llm.generate(prompts, SamplingParams(temperature=0.9, top_p=0.95, max_tokens=1200, seed=0))
    keep, seen = collections.defaultdict(list), set()
    for cat, o in zip(meta, outs):
        for line in o.outputs[0].text.splitlines():
            x = line.strip()
            if not x.startswith("- "):
                continue
            x = x[2:].strip().strip('"')
            nx = norm(x)
            if not nx or nx in seen or re.search(r"\d", x) or len(x) > 90:
                continue
            seen.add(nx)
            n = min(3, len(nx.split()))
            g = grams(x, n)
            if any(len(g & grams(y, n)) / len(g) >= 0.5 for y in allr):
                continue
            keep[cat].append(x)
    os.makedirs(out, exist_ok=True)
    json.dump(keep, open(os.path.join(out, "wait_cues.json"), "w"), indent=1)
    print({c: len(v) for c, v in keep.items()})


def wait(out):
    import rtstream.p2_build as pb
    from analysis.interaction.build_o1 import split_sentences
    cues_ = json.load(open(os.path.join(out, "wait_cues.json")))
    allc = [(c, x) for c, xs in cues_.items() for x in xs]
    items = []
    for l in open(f"{E}/specs.jsonl"):
        sp = json.loads(l)
        if sp["task"] == "gsm8k" and sp["kind"] == "paste":
            segs = split_sentences(sp["text"])
            if len(segs) >= 3:
                items.append((sp, segs))
        if len(items) >= 100:
            break
    n = 0
    with open(os.path.join(out, "specs_wait.jsonl"), "w") as fo:
        for k, (base, segs) in enumerate(items):
            rng = random.Random(f"wait/{k}")
            cat, cue = rng.choice(allc)
            if not re.search(r"[.!?…]$", cue):
                cue += "."
            mid = max(1, len(segs) // 2)
            head = " ".join(segs[:mid]) + " " + cue
            text = head + " " + " ".join(segs[mid:])
            for secs in (5, 10, 20):
                for tier in ("slow", "mid", "fast"):
                    r2 = random.Random(f"wait/{k}/{secs}/{tier}")
                    case = r2.choices(["ontime", "delayed", "none"], weights=[.5, .25, .25])[0]
                    pb.input_form = lambda r, _f=("speech", tier, case): _f  # noqa: E731
                    sp = pb.make_spec("gsm8k", (k, text, base["gold"]), r2, k)
                    sp.update(id=f"wait/{k}/{secs}s/speech_{tier}", src=base["src"], set="wait", sweep=False,
                              long_wait=dict(after_char=len(head), seconds=float(secs)), wait_cue=cue, wait_cat=cat,
                              filler_until_word=len(head.split()))
                    fo.write(json.dumps(sp) + "\n")
                    n += 1
    print("wait specs", n)
    # (B) implicit long pause (the user, 23 Nov): the same items, no wait phrase; the request is cut mid-way and the
    # user is silent 5 / 10 / 20 s, then continues; mid rate only
    nb = 0
    with open(os.path.join(out, "specs_wait_b.jsonl"), "w") as fo:
        for k, (base, segs) in enumerate(items):
            mid = max(1, len(segs) // 2)
            head = " ".join(segs[:mid])
            text = head + " " + " ".join(segs[mid:])
            for secs in (5, 10, 20):
                r2 = random.Random(f"waitb/{k}/{secs}")
                case = r2.choices(["ontime", "delayed", "none"], weights=[.5, .25, .25])[0]
                pb.input_form = lambda r, _f=("speech", "mid", case): _f  # noqa: E731
                sp = pb.make_spec("gsm8k", (k, text, base["gold"]), r2, k)
                sp.update(id=f"waitb/{k}/{secs}s/speech_mid", src=base["src"], set="wait_b", sweep=False,
                          long_wait=dict(after_char=len(head), seconds=float(secs)), wait_cue=None, wait_cat="implicit",
                          filler_until_word=len(head.split()))
                fo.write(json.dumps(sp) + "\n")
                nb += 1
    print("wait (B) specs", nb)


def score_math(dump):
    from transformers import AutoTokenizer
    sys.path.insert(0, "analysis/exp02")
    from p3_metrics import derive_kinds, reply_segments
    from p3_retention import last_boxed

    from analysis.interaction.rescore_last import math_ok
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    ok = n = nr = 0
    for l in _open(dump):
        d = derive_kinds(json.loads(l), tok)
        segs = reply_segments(d, tok)
        n += 1
        if not segs:
            nr += 1
            continue
        reply = " ".join(s[2] for s in segs)
        pl = last_boxed(reply)
        ok += bool(math_ok(pl, d["spec"]["gold"]))
    print(json.dumps(dict(n=n, acc=round(100 * ok / max(1, n), 1), no_reply=round(100 * nr / max(1, n), 1))))


def wait_metrics(dumps):
    from transformers import AutoTokenizer
    sys.path.insert(0, "analysis/exp02")
    from p3_metrics import derive_kinds
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    r_id = tok.convert_tokens_to_ids("<|rt_r|>")
    res = {}
    for dump in dumps:
        c = collections.defaultdict(collections.Counter)
        for l in _open(dump):
            d = derive_kinds(json.loads(l), tok)
            sp = d["spec"]
            secs = int(sp["long_wait"]["seconds"])
            steps = sorted(a[0] for a in d["arrivals"] if a[1] == 0)
            gap = max(((b - a), a, b) for a, b in zip(steps, steps[1:]))   # the silence: the longest gap in the input
            _, s0, s1 = gap
            opened = any(ro == "model" and t == r_id and s0 <= ck < s1 for t, ro, ck in zip(d["ids"], d["roles"], d["clock_at"]))
            think = sum(1 for k, ck in zip(d["kinds"], d["clock_at"]) if k == "think" and s0 <= ck < s1)
            cat = sp.get("wait_cat")
            rule = "A" if cat in ("ask_wait", "will_continue") else ("B" if cat == "implicit" else "pause_cue")
            cc = c[f"{rule}|{secs}s"]
            cc["n"] += 1
            cc["premature"] += opened
            cc["think_steps"] += think
            cc["silence_steps"] += s1 - s0
            cc["thought_in_silence"] += think > 0
            # the user's rule (23 Nov): (A) no reply in the silence; (B) exactly one short check-in if the silence
            # is >= 10 s, none below; both: thinking in the wait bounded; reply timing after the user resumes
            segs = []
            cur = None
            for t, ro, k, ck in zip(d["ids"], d["roles"], d["kinds"], d["clock_at"]):
                if ro != "model":
                    continue
                if k == "reply" and s0 <= ck < s1:
                    if cur is None:
                        cur = [ck, []]
                    cur[1].append(t)
                elif cur is not None:
                    segs.append(cur)
                    cur = None
            if cur is not None:
                segs.append(cur)
            cc["segments_in_silence"] += len(segs)
            cc["exactly_one"] += len(segs) == 1
            cc.setdefault("think_list", [])
            c[f"{rule}|{secs}s|think"][think] += 1
            if segs:
                c[f"{rule}|{secs}s|first_s"][round((segs[0][0] - s0) / 50)] += 1
                if len(c[f"{rule}|{secs}s|texts"]) < 4:
                    c[f"{rule}|{secs}s|texts"][tok.decode(segs[0][1])[:120]] += 1
            ie = d.get("input_end")
            fr = next((ck for t, ro, ck in zip(d["ids"], d["roles"], d["clock_at"]) if ro == "model" and t == r_id
                       and ie is not None and ck >= ie), None)
            c[f"{rule}|{secs}s|resume_reply_s"][None if fr is None else round((fr - ie) / 50, 1)] += 1
        def qc(cn, f):                       # quantile of a Counter of values
            vals = sorted(x for x, m in cn.items() if x is not None for _ in range(m))
            return vals[min(len(vals) - 1, int(f * (len(vals) - 1)))] if vals else None
        out = {}
        for k, v in sorted(c.items()):
            if k.count("|") != 1:
                continue
            th, fs, rr = c[k + "|think"], c[k + "|first_s"], c[k + "|resume_reply_s"]
            out[k] = dict(n=v["n"], reply_in_silence_pct=round(100 * v["premature"] / v["n"], 1),
                          exactly_one_segment_pct=round(100 * v["exactly_one"] / v["n"], 1),
                          segments_per_episode=round(v["segments_in_silence"] / v["n"], 2),
                          first_segment_s_p50=qc(fs, .5), think_tokens_p50=qc(th, .5), think_tokens_p90=qc(th, .9),
                          think_tokens_max=qc(th, 1.0),
                          episodes_thinking_in_silence_pct=round(100 * v["thought_in_silence"] / v["n"], 1),
                          resume_reply_p50_s=qc(rr, .5), resume_reply_p90_s=qc(rr, .9), no_reply_after=rr.get(None, 0),
                          example_texts=list(c[k + "|texts"])[:3])
        res[os.path.basename(dump)] = out
        print(os.path.basename(dump), json.dumps(res[os.path.basename(dump)]), flush=True)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("ret", "cues", "wait"):
        dict(ret=ret, cues=cues, wait=wait)[cmd](sys.argv[2])
    elif cmd == "score_math":
        score_math(sys.argv[2])
    else:
        wait_metrics(sys.argv[2:])
