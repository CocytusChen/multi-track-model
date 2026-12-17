"""Self-distilled openmath content (ablation 5a).

gen    The base model (Qwen3-1.7B, no thinking) answers every openmath question k times. The prompt is the released
       MATH500 eval prompt: the setting in which the base model scores 70.6. Sampling
       uses Qwen3's non-thinking defaults (T 0.7, top-p 0.8, top-k 20). Output: one jsonl row per question with all
       k samples; resumable (rows already in --out are skipped).
       Engines: hf (transformers generate, bf16) or vllm (separate venv). --greedy --limit N for the parity check.
build  Pick one sample per question and write traces. A sample is usable if it is not truncated and states a final
       answer (rescore_last.last_payload). Selection:
         1. the first usable sample whose answer equals the released openmath answer (math_ok);
         2. else the answer held by at least --min_votes usable samples (default 3 of 4, a strict majority);
         3. else the question is dropped.
       The user stream is the openmath question as before (split at newlines); the output stream is the sample's
       lines with lexical-v0 dependencies (import_ms_sec5.row_to_trace), unchanged otherwise.

--src t8plain (T8 restyle): the 2,661 plain T8 GSM8K traces (op "plain" in ms_sec5_r4b2mix.jsonl; solutions by
       Haiku). Question = the trace's user segments joined; prompt = the released GSM8K eval prompt. Selection needs
       agreement with the GSM8K gold answer (no majority fallback). The trace keeps its user segments, gold and
       source; only the answer stream is replaced (sample lines, lexical-v0 dependencies on the user segments).

--src t8inline: the null_mid / null_endq operator traces (a non-correcting remark inside the question). Question =
       all user segments including the remark; otherwise as t8plain.
--src t8o1: the o1_mid / o1_endq traces (a correction inside the question, e.g. "Please change 70 to 140."); as
       t8inline, selection by the corrected gold answer. Lines get lexical-v0 dependencies, so a line using the
       corrected value is placed after the correction segment.
--src t8o3 (vLLM only): the o3 / null_o3 traces (remark or correction as a second user message after the answer).
       Two stages: (1) k samples for the original question (user segments without the anchored event); the first
       usable one agreeing with gold_orig is the pre-event answer; (2) k samples for the chat [question, that answer,
       event message]. build keeps the first usable stage-2 sample agreeing with gold; the output stream is the
       pre-event lines (lexical-v0 on the question segments) then the stage-2 lines (dep = all user segments), and the
       event is anchored after the last pre-event line. Both parts are the base model's own text.
--cut (vLLM; t8inline, t8o1, t8o3; R6c): the event arrives while the answer is being written. (1) k samples for the
       question without the event segment; the first usable one agreeing with gold_orig (eq(last_answer)) is the
       pre-event answer. (2) It is cut after m lines: m uniform over the leading lines that need only input before the
       event (lexical-v0) and precede the first final-answer line, never inside a $$ block; for t8o3 the whole answer
       with probability --full_frac (the R6b form). (3) k samples for the chat [question without the event, the cut
       answer, event message]. build: output = the m pre-event lines (lexical-v0) then the first stage-2 sample agreeing
       with gold (dep = all user segments); an inline event stays in place, an anchored one follows line m. Without it,
       every self-distilled operator answer was written after the event (R6b: 110 of 1,332 inline traces had a line
       before the correction, 0 of 3,598 O3 traces an event before the final answer; Haiku T8: 1,984 of 2,041 and
       3,642 of 4,897), and R6b ignored corrections mid-answer (O3 stale 56%, O1-endq 18%).
--prompt: wrapped (default; released eval prompt: MATH500 for openmath, GSM8K for T8) or bare (the question alone, as
       in unwrapped MS renderings). Samples are on-policy for the prompt they were generated under; R6b pairs bare
       renderings with bare samples and wrapped renderings with wrapped samples (train --wrap_traces).

Usage:
  python -m smodel.selfdistill gen --engine hf --k 4 --out $RTSTREAM_ROOT/data/selfdistill/openmath_k4.jsonl
  python -m smodel.selfdistill build --samples $RTSTREAM_ROOT/data/selfdistill/openmath_k4.jsonl \
      --out $RTSTREAM_ROOT/data/traces/ms_sec5_sdopenmath.jsonl
"""

from __future__ import annotations

from rtstream import paths as rtpaths

from .eval.math_answers import math_prompt

from rtstream.checkpoint import load_hf, load_vllm

import argparse
import json
import os
import re
import time

S = rtpaths.root()
RAW = f"{S}/data/ms_sec5/stream-2-openmath/data.jsonl"
T8_SRC = f"{S}/data/traces/ms_sec5_r4b2mix.jsonl"
BASE = rtpaths.base_model()
SYSTEM_PROMPT = "You are a helpful assistant."
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20)


def load_src(a) -> list[dict]:
    """Questions to self-distill: question, gold (bool), and the source row (openmath input/output, or the T8 trace
    with its gold answer as ref). The released openmath answer is parsed in build only (the vLLM venv lacks
    math_verify)."""
    if a.src == "openmath":
        return [dict(question=r["input"].strip(), gold=False, input=r["input"], output=r["output"])
                for r in map(json.loads, open(a.raw))]
    out = []
    for l in open(a.raw if a.raw != RAW else T8_SRC):
        d = json.loads(l)
        if d["source"].get("op") in T8_OPS[a.src]:
            user = next(s for s in d["streams"] if s["name"] == "user")
            q = [g for g in user["segments"] if not g.get("at")]
            ev = [g["text"] for g in user["segments"] if g.get("at")]
            out.append(dict(question="".join(g["text"] for g in q).strip(), ref=d["answer"]["gold"], gold=True,
                            gold_orig=d["answer"].get("gold_orig"), event=ev[0] if ev else None, trace=d))
    return out


def event_index(row: dict) -> int:
    """Index of the event segment (the operator's remark or correction) among the trace's user segments."""
    u = next(s for s in row["trace"]["streams"] if s["name"] == "user")["segments"]
    ev = row["trace"]["source"]["event"].strip()
    (k,) = [k for k, g in enumerate(u) if g["text"].strip() == ev]
    return k


ACK_RE = re.compile(r"correct|instead of|not \d|mistake|typo|changed|updated|replace|now \d|should be|meant",
                    re.I)  # the reply states the correction (R6e acknowledge filter)


def cut_deps(q: list[str], lines: list[str]) -> list[int]:
    """lexical-v0 dependencies for --cut answers, with content-free lines ("Let's solve this step by step:", "---")
    taking the previous line's dependency instead of lexical-v0's fallback (all input), which would forbid every cut
    before a mid-question event."""
    from .import_ms_sec5 import lexical_v0, words
    qw = set().union(*map(words, q))
    content = [j for j, x in enumerate(lines) if words(x) & qw or j == len(lines) - 1]  # the last: lexical-v0's final
    d = dict(zip(content, lexical_v0(q, [lines[j] for j in content])[0])) if content else {}
    out, run = [], 1
    for j in range(len(lines)):
        run = d.get(j, run)
        out.append(run)
    return out


T8_OPS = {"t8plain": ("plain",), "t8inline": ("null_mid", "null_endq"), "t8o1": ("o1_mid", "o1_endq"),
          "t8o3": ("o3", "null_o3")}


def prompt_name(a) -> str:
    name = "bare" if a.prompt == "bare" else ("math500" if a.src == "openmath" else "gsm8k")
    name = name + "+turn" if getattr(a, "o1_turn", False) else name  # R6f: correction as a second user turn
    return name + "+acksys" if getattr(a, "ack_system", False) else name


def user_content(q: dict, a) -> str:
    if a.prompt == "bare":
        return q["question"]
    return math_prompt(q["question"], "auto", gsm8k=a.src != "openmath")


ACK_SYSTEM = (" If the user corrects something in the problem, begin your answer by briefly acknowledging the "
              "correction, then solve the corrected problem.")  # R6f context distillation (generation only)


def prompts(qs: list[dict], tok, a, history: list[list[dict]] | None = None) -> list[str]:
    """Chat prompts; history (o3 stage 2): extra turns after the first user message, per question. --ack_system: the
    generation-time instruction ACK_SYSTEM is appended to the system prompt (the traces keep the plain one)."""
    sys_p = SYSTEM_PROMPT + (ACK_SYSTEM if getattr(a, "ack_system", False) else "")
    return [tok.apply_chat_template([{"role": "system", "content": sys_p},
                                     {"role": "user", "content": user_content(q, a)}] + (history[j] if history else []),
                                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for j, q in enumerate(qs)]


def gen_hf(texts, tok, a):
    import torch
    from transformers import AutoModelForCausalLM
    dt = dict(bf16=torch.bfloat16, fp32=torch.float32)[a.dtype]
    model = load_hf(AutoModelForCausalLM, a.model, torch_dtype=dt, attn_implementation="sdpa").to(a.device).eval()
    tok.padding_side = "left"
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    stop = {im_end, tok.eos_token_id, tok.pad_token_id}
    k = 1 if a.greedy else a.k
    torch.manual_seed(a.seed)
    for b0 in range(0, len(texts), a.batch_size):
        enc = tok(texts[b0: b0 + a.batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(a.device)
        kw = dict(do_sample=False, temperature=None, top_p=None, top_k=None) if a.greedy else dict(do_sample=True, **SAMPLING)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=a.max_new_tokens, num_return_sequences=k,
                               pad_token_id=tok.pad_token_id, eos_token_id=[im_end, tok.eos_token_id], **kw)
        P = enc["input_ids"].shape[1]
        out = []
        for j in range(g.shape[0]):
            ids = g[j, P:].tolist()
            n = next((i for i, x in enumerate(ids) if x in stop), len(ids))
            out.append(dict(text=tok.decode(ids[:n], skip_special_tokens=True).strip(), n_tokens=n,
                            truncated=n >= a.max_new_tokens))
        yield [out[i * k:(i + 1) * k] for i in range(len(out) // k)]


def gen_vllm(texts, tok, a):
    from vllm import LLM, SamplingParams
    llm = load_vllm(LLM, a.model, dtype="bfloat16", seed=a.seed, gpu_memory_utilization=0.85, max_model_len=4096)
    sp = (SamplingParams(n=1, temperature=0.0, max_tokens=a.max_new_tokens) if a.greedy else
          SamplingParams(n=a.k, max_tokens=a.max_new_tokens, seed=a.seed, **SAMPLING))
    step = max(a.batch_size, 512)
    for b0 in range(0, len(texts), step):
        res = llm.generate(texts[b0: b0 + step], sp)
        yield [[dict(text=c.text.strip(), n_tokens=len(c.token_ids), truncated=c.finish_reason == "length")
                for c in r.outputs] for r in res]


def cmd_gen(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, **rtpaths.hf_kwargs(a.model))
    rows = load_src(a)
    idx = list(range(len(rows)))
    if a.limit:
        idx = idx[: a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["row"] for l in open(a.out)}
    idx = [i for i in idx if i not in done]
    idx.sort(key=lambda i: len(rows[i]["question"]))  # similar prompt lengths per batch
    if a.cut and a.cut_from:
        return gen_multicut(rows, tok, a)
    if a.cut:
        return gen_cut(rows, idx, tok, a)
    if a.src == "t8o3" and a.o3_fill:
        return fill_o3(rows, tok, a)
    if a.src == "t8o3":
        return gen_o3(rows, idx, tok, a)
    if a.o1_turn:  # R6f: the question without the correction, then the correction as a second user turn
        assert a.src == "t8o1"
        qs, hist = [], []
        for i in idx:
            u = next(s for s in rows[i]["trace"]["streams"] if s["name"] == "user")["segments"]
            e = event_index(rows[i])
            qs.append(dict(rows[i], question="".join(g["text"] for k, g in enumerate(u) if k != e).strip()))
            hist.append([{"role": "user", "content": rows[i]["trace"]["source"]["event"].strip()}])
        texts = prompts(qs, tok, a, hist)
    else:
        texts = prompts([rows[i] for i in idx], tok, a)
    eng = gen_hf if a.engine == "hf" else gen_vllm
    t0, n_tok, pos = None, 0, 0  # throughput from the end of the first batch (excludes model loading)
    with open(a.out, "a") as f:
        for batch in eng(texts, tok, a):
            for samples in batch:
                i = idx[pos]
                pos += 1
                if t0 is not None:
                    n_tok += sum(s["n_tokens"] for s in samples)
                f.write(json.dumps(dict(row=i, engine=a.engine, greedy=a.greedy, prompt=prompt_name(a),
                                        samples=samples)) + "\n")
            f.flush()
            if t0 is None:
                t0 = time.time()
                continue
            dt = time.time() - t0
            print(f"{pos}/{len(idx)} rows, {n_tok} tokens, {n_tok / dt:.0f} tok/s, {dt / 60:.1f} min", flush=True)


def gen_o3(rows, idx, tok, a):
    """Two-stage o3 / null_o3 generation (vLLM); writes all rows at once (a few thousand questions)."""
    from vllm import LLM, SamplingParams

    from analysis.interaction.rescore_last import eq, last_answer
    assert a.engine == "vllm"
    llm = load_vllm(LLM, a.model, dtype="bfloat16", seed=a.seed, gpu_memory_utilization=0.85, max_model_len=8192)
    sp = SamplingParams(n=a.k, max_tokens=a.max_new_tokens, seed=a.seed, **SAMPLING)
    qs = [rows[i] for i in idx]

    def outs(r):
        return [dict(text=c.text.strip(), n_tokens=len(c.token_ids), truncated=c.finish_reason == "length")
                for c in r.outputs]
    s1 = [outs(r) for r in llm.generate(prompts(qs, tok, a), sp)]
    pre = {}
    for i, ss in zip(idx, s1):
        p = next((s for s in ss if not s["truncated"] and eq(last_answer(s["text"]), rows[i]["gold_orig"])), None)
        if p:
            pre[i] = p
    ids2 = [i for i in idx if i in pre]
    hist = [[{"role": "assistant", "content": pre[i]["text"]}, {"role": "user", "content": rows[i]["event"]}]
            for i in ids2]
    s2 = dict(zip(ids2, (outs(r) for r in llm.generate(prompts([rows[i] for i in ids2], tok, a, hist), sp))))
    with open(a.out + ".tmp", "w") as f:
        for i, ss in zip(idx, s1):
            f.write(json.dumps(dict(row=i, engine=a.engine, prompt=prompt_name(a), pre=pre.get(i), stage1=ss,
                                    samples=s2.get(i, []))) + "\n")
    os.rename(a.out + ".tmp", a.out)
    print(f"o3: {len(idx)} questions, {len(pre)} with a gold_orig pre-event answer", flush=True)


def gen_cut(rows, idx, tok, a):
    """--cut: pre-event answer to the question without the event, cut after m lines, then the reply to the event
    (vLLM); writes all rows at once."""
    import random

    from vllm import LLM, SamplingParams

    from analysis.interaction.rescore_last import eq, last_answer

    from .import_ms_sec5 import FINAL_RE, split_lines
    assert a.engine == "vllm" and a.src in ("t8inline", "t8o1", "t8o3")
    llm = load_vllm(LLM, a.model, dtype="bfloat16", seed=a.seed, gpu_memory_utilization=0.85, max_model_len=8192)
    sp = SamplingParams(n=a.k, max_tokens=a.max_new_tokens, seed=a.seed, **SAMPLING)

    def outs(r):
        return [dict(text=c.text.strip(), n_tokens=len(c.token_ids), truncated=c.finish_reason == "length")
                for c in r.outputs]

    def segs(i):  # question segments without the event, and the event's index
        u = next(s for s in rows[i]["trace"]["streams"] if s["name"] == "user")["segments"]
        e = event_index(rows[i])
        return [g["text"] for k, g in enumerate(u) if k != e], e

    def noev(i):
        return dict(rows[i], question="".join(segs(i)[0]).strip())
    s1 = [outs(r) for r in llm.generate(prompts([noev(i) for i in idx], tok, a), sp)]
    cut = {}
    for i, ss in zip(idx, s1):
        p = next((s for s in ss if not s["truncated"] and eq(last_answer(s["text"]), rows[i]["gold_orig"])), None)
        if p is None:
            continue
        q, e = segs(i)
        lines = split_lines(p["text"])
        deps = cut_deps(q, lines)
        n = 0
        while n < len(lines) and deps[n] <= e and not FINAL_RE.search(lines[n]):
            n += 1
        ok = [m for m in range(1, n + 1) if "".join(lines[:m]).count("$$") % 2 == 0]
        rng = random.Random(f"{a.src}/{i}")
        if a.src == "t8o3" and rng.random() < a.full_frac:
            cut[i] = (p, len(lines))
        elif ok:
            cut[i] = (p, rng.choice(ok))
    ids2 = [i for i in idx if i in cut]
    hist = [[{"role": "assistant", "content": "".join(split_lines(cut[i][0]["text"])[:cut[i][1]]).rstrip()},
             {"role": "user", "content": rows[i]["trace"]["source"]["event"].strip()}] for i in ids2]
    s2 = dict(zip(ids2, (outs(r) for r in llm.generate(prompts([noev(i) for i in ids2], tok, a, hist), sp))))
    with open(a.out + ".tmp", "w") as f:
        for i, ss in zip(idx, s1):
            p, m = cut.get(i, (None, None))
            f.write(json.dumps(dict(row=i, engine=a.engine, prompt=prompt_name(a), pre=p, m=m, stage1=ss,
                                    samples=s2.get(i, []))) + "\n")
    os.rename(a.out + ".tmp", a.out)
    print(f"cut {a.src}: {len(idx)} questions, {len(cut)} cut", flush=True)


def cut_points(lines: list[str], q: list[str], e: int, n_points: int = 3) -> list[int]:
    """Allowed cut points (as gen_cut: leading lines that need only input before the event, before the first final-answer
    line, not inside a $$ block), reduced to n_points spread over the range (smallest, middle, largest)."""
    from .import_ms_sec5 import FINAL_RE
    deps = cut_deps(q, lines)
    n = 0
    while n < len(lines) and deps[n] <= e and not FINAL_RE.search(lines[n]):
        n += 1
    ok = [m for m in range(1, n + 1) if "".join(lines[:m]).count("$$") % 2 == 0]
    if not ok:
        return []
    return sorted({ok[round(j * (len(ok) - 1) / max(1, n_points - 1))] for j in range(n_points)})


def gen_multicut(rows, tok, a):
    """--cut --cut_from FILE (R6d/R6e): the pre-event answers of an earlier --cut run, cut at --cut_points points
    (cut_points); k replies to the event per point. Writes rows {row, pre, cuts, samples: {m: [...]}}; training picks a
    cut point that fits the sampled timing (smodel.cutcheck)."""
    from vllm import LLM, SamplingParams

    from .import_ms_sec5 import split_lines
    assert a.engine == "vllm" and a.src in ("t8inline", "t8o1", "t8o3")
    src = [json.loads(l) for l in open(a.cut_from)]
    jobs, cuts = [], {}
    for d in src:
        if not d.get("pre"):
            continue
        i = d["row"]
        u = next(s for s in rows[i]["trace"]["streams"] if s["name"] == "user")["segments"]
        e = event_index(rows[i])
        q = [g["text"] for k, g in enumerate(u) if k != e]
        lines = split_lines(d["pre"]["text"])
        cuts[i] = cut_points(lines, q, e, a.cut_points)
        for m in cuts[i]:
            jobs.append((i, m, dict(rows[i], question="".join(q).strip()),
                         [{"role": "assistant", "content": "".join(lines[:m]).rstrip()},
                          {"role": "user", "content": rows[i]["trace"]["source"]["event"].strip()}]))
    llm = load_vllm(LLM, a.model, dtype="bfloat16", seed=a.seed, gpu_memory_utilization=0.85, max_model_len=8192)
    sp = SamplingParams(n=a.k, max_tokens=a.max_new_tokens, seed=a.seed, **SAMPLING)
    res = llm.generate(prompts([j[2] for j in jobs], tok, a, [j[3] for j in jobs]), sp)
    s2 = {}
    for (i, m, _, _), r in zip(jobs, res):
        s2.setdefault(i, {})[str(m)] = [dict(text=c.text.strip(), n_tokens=len(c.token_ids),
                                             truncated=c.finish_reason == "length") for c in r.outputs]
    with open(a.out + ".tmp", "w") as f:
        for d in src:
            i = d["row"]
            f.write(json.dumps(dict(row=i, engine=a.engine, prompt=prompt_name(a), pre=d.get("pre"),
                                    cuts=cuts.get(i, []), samples=s2.get(i, {}))) + "\n")
    os.rename(a.out + ".tmp", a.out)
    print(f"multicut {a.src}: {len(src)} rows, {len(cuts)} with a pre-event answer, {len(jobs)} cut points", flush=True)


def pick_o3(a):
    """CPU (math_verify): for t8o3 rows without a pre-event answer, the first usable stage-1 sample whose payload
    matches gold_orig by build's criterion (math_ok). gen_o3 used eq(last_answer), which misses base-style endings
    such as "### Final Answer:\nAngie is **8 years old**." (about half of the bare-prompt rows)."""
    from analysis.interaction.rescore_last import last_payload, math_ok
    rows = load_src(a)
    picks = {}
    for l in open(a.samples):
        d = json.loads(l)
        if d.get("pre") is None:
            g = rows[d["row"]]["gold_orig"]
            j = next((j for j, s in enumerate(d["stage1"]) if not s["truncated"] and (p := last_payload(s["text"]))
                      is not None and (p == g or math_ok(p, g) or math_ok(g, p))), None)
            if j is not None:
                picks[d["row"]] = j
    json.dump(picks, open(a.out, "w"))
    print(f"o3 picks: {len(picks)} rows gain a pre-event answer")


def fill_o3(rows, tok, a):
    """vLLM: stage 2 for the rows in --o3_fill (row -> stage-1 sample index); rewrites --out with them merged."""
    from vllm import LLM, SamplingParams
    picks = {int(k): v for k, v in json.load(open(a.o3_fill)).items()}
    old = [json.loads(l) for l in open(a.out)]
    ids2 = [d["row"] for d in old if d.get("pre") is None and d["row"] in picks]
    pre = {d["row"]: d["stage1"][picks[d["row"]]] for d in old if d["row"] in ids2}
    llm = load_vllm(LLM, a.model, dtype="bfloat16", seed=a.seed, gpu_memory_utilization=0.85, max_model_len=8192)
    sp = SamplingParams(n=a.k, max_tokens=a.max_new_tokens, seed=a.seed, **SAMPLING)
    hist = [[{"role": "assistant", "content": pre[i]["text"]}, {"role": "user", "content": rows[i]["event"]}]
            for i in ids2]
    s2 = {i: [dict(text=c.text.strip(), n_tokens=len(c.token_ids), truncated=c.finish_reason == "length")
              for c in r.outputs]
          for i, r in zip(ids2, llm.generate(prompts([rows[i] for i in ids2], tok, a, hist), sp))}
    with open(a.out + ".tmp", "w") as f:
        for d in old:
            if d["row"] in s2:
                d = dict(d, pre=pre[d["row"]], samples=s2[d["row"]], pre_pick="math_ok")
            f.write(json.dumps(d) + "\n")
    os.rename(a.out + ".tmp", a.out)
    print(f"o3 fill: stage 2 for {len(s2)} rows", flush=True)


def released_answer(output: str):
    from analysis.interaction.rescore_last import last_payload
    return last_payload(output)


def cmd_build(a):
    import collections

    from analysis.interaction.rescore_last import last_payload, math_ok

    from .import_ms_sec5 import FINAL_RE, lexical_v0, row_to_trace, split_lines
    from .trace import Segment, Trace, write_traces
    rows = load_src(a)
    st = collections.Counter()

    def same(x, y):
        return x == y or math_ok(x, y) or math_ok(y, x)

    from analysis.interaction.event_report import restart

    def expand(d):  # multi-cut rows: one pseudo-row per cut point (j = rank of the cut point)
        if "cuts" not in d:
            yield None, d
            return
        for j, m in enumerate(d["cuts"]):
            yield j, dict(d, m=m, samples=d["samples"].get(str(m), []))

    def lines_of():
        for l in open(a.samples):
            yield from expand(json.loads(l))

    def gen():
        for j, d in lines_of():
            i = d["row"]
            pool = d["samples"][: a.first_k] if a.first_k else d["samples"]
            ok = [(s, last_payload(s["text"])) for s in pool]
            ok = [(s, p) for s, p in ok if p is not None and not s["truncated"]]
            op = rows[i]["trace"]["source"].get("op") if "trace" in rows[i] else None
            if a.select in ("r6f", "r6i") and op in ("o1_mid", "o1_endq"):  # explicit acknowledgement (ack v2)
                from analysis.interaction.ack import classify, value_bound
                ex = [(s, p) for s, p in ok if classify(s["text"]) == "explicit"]
                if a.select == "r6i":  # the acknowledgement names the new value and the next use of a value is new
                    src_ = rows[i]["trace"]["source"]
                    ex = [(s, p) for s, p in ex if value_bound(s["text"], src_["N"], src_["N2"])]
                st["ack_dropped_samples"] += len(ok) - len(ex)
                ok = ex
            if a.select == "r6e" and op in ("o1_mid", "o1_endq"):  # acknowledge filter
                ack = [(s, p) for s, p in ok if ACK_RE.search(s["text"][:400])]
                st["ack_dropped_samples"] += len(ok) - len(ack)
                ok = ack
            if a.select in ("r6e", "r6i") and op in ("null_mid", "null_endq", "null_o3") and "m" in d and d.get("pre"):
                pre_text = "".join(split_lines(d["pre"]["text"])[: d["m"]])
                cont = [(s, p) for s, p in ok if not restart(pre_text, s["text"])]
                st["continue_available"] += bool(cont)
                ok = cont + [x for x in ok if x not in cont]  # prefer a continuation; restarts stay as fallback
            st["rows"] += 1
            st["usable_samples"] += len(ok)
            rel = rows[i]["ref"] if rows[i]["gold"] else released_answer(rows[i]["output"])
            pick, how = None, None
            if rel is not None:
                pick = next((s for s, p in ok if same(p, rel)), None)
                how = ("gold" if rows[i]["gold"] else "released") if pick else None
            if pick is None and ok and not rows[i]["gold"]:
                clusters: list[list] = []
                for s, p in ok:
                    c = next((c for c in clusters if same(c[0][1], p)), None)
                    (c.append((s, p)) if c else clusters.append([(s, p)]))
                best = max(clusters, key=len)
                if len(best) >= a.min_votes and sum(len(c) == len(best) for c in clusters) == 1:
                    pick, how = best[0][0], "majority"
            st[how or "dropped"] += 1
            if pick is None:
                continue
            if a.src == "openmath":
                t = row_to_trace("openmath", {"input": rows[i]["input"], "output": pick["text"]}, i)
            else:
                t = Trace.from_dict(rows[i]["trace"])
                user = t.stream("user")
                ans = t.stream("answer")
                if "m" in d:  # --cut: the first m pre-event lines, then the reply after the event
                    e = event_index(rows[i])
                    ev = user.segments[e]
                    full = split_lines(d["pre"]["text"])
                    deps = cut_deps([g.text for k, g in enumerate(user.segments) if k != e], full)
                    stats = {"cut_deps": 1}
                    if a.cut_dep_mode == "question" and not ev.at:  # R6g: the pre-event part starts once all input
                        deps = [max(x, e) for x in deps]  # before the event has arrived, as lexical-v0's fallback does
                    pre_lines, post_lines = full[:d["m"]], split_lines(pick["text"])
                    pre_lines[-1] = pre_lines[-1].rstrip() + "\n"
                    deps = deps[:d["m"]] + [len(user.segments)] * len(post_lines)
                    out_lines = pre_lines + post_lines
                    last = {len(out_lines) - 1} | ({len(pre_lines) - 1} if d["m"] == len(full) else set())
                    if ev.at:
                        ev.at = dict(ev.at, after=f"a{len(pre_lines) - 1}")
                    t.source["cut_lines"] = [d["m"], len(full)]
                elif a.src == "t8o3":
                    qsegs = [g for g in user.segments if not g.at]
                    ev = next(g for g in user.segments if g.at)
                    assert user.segments[-1] is ev
                    pre_lines, post_lines = split_lines(d["pre"]["text"]), split_lines(pick["text"])
                    pre_lines[-1] = pre_lines[-1].rstrip() + "\n"  # the event and the reply follow on new lines
                    deps, stats = lexical_v0([g.text for g in qsegs], pre_lines)
                    deps = deps + [len(user.segments)] * len(post_lines)
                    out_lines = pre_lines + post_lines
                    last = {len(pre_lines) - 1, len(out_lines) - 1}
                    ev.at = dict(ev.at, after=f"a{len(pre_lines) - 1}")
                else:
                    out_lines = split_lines(pick["text"])
                    deps, stats = lexical_v0([g.text for g in user.segments], out_lines)
                    last = {len(out_lines) - 1}
                ans.segments = [Segment(id=f"a{j}", text=x, dep={"user": dp},
                                        kind="final" if FINAL_RE.search(x) or j in last else None)
                                for j, (x, dp) in enumerate(zip(out_lines, deps))]
                t.dep_meta = {"method": "lexical-v0", "unit": "segment", "version": 1, "stats": {"answer": stats}}
            t.id = f"selfdistill/{a.src}{'cut' if 'm' in d else ''}{j if j is not None else ''}/{i:06d}"
            if a.select in ("r6e", "r6i") and op in ("null_mid", "null_endq", "null_o3") and "m" in d:
                st["restart_kept"] += restart("".join(x.text for x in ans.segments[: d["m"]]),
                                              "".join(x.text for x in ans.segments[d["m"]:]))
            t.source.update(generator=dict(model="Qwen3-1.7B", thinking=False, k=len(d["samples"]), select=how,
                                           sampling=SAMPLING, engine=d.get("engine"),
                                           prompt=d.get("prompt", "math500" if a.src == "openmath" else "gsm8k")))
            t.dep_meta["method"] = "selfdistill-full+lexical-v0"
            yield t

    n = write_traces(a.out, gen())
    print(json.dumps(dict(traces=n, **st)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--src", choices=["openmath", *T8_OPS], default="openmath")
    g.add_argument("--prompt", choices=["wrapped", "bare"], default="wrapped")
    g.add_argument("--engine", choices=["hf", "vllm"], default="hf")
    g.add_argument("--model", default=BASE)
    g.add_argument("--raw", default=RAW, help="openmath data.jsonl, or the trace file for t8plain (default T8_SRC)")
    g.add_argument("--out", required=True)
    g.add_argument("--k", type=int, default=4)
    g.add_argument("--greedy", action="store_true")
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--batch_size", type=int, default=32)
    g.add_argument("--max_new_tokens", type=int, default=2048)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16", help="hf engine only")
    g.add_argument("--cut", action="store_true", help="t8inline / t8o1 / t8o3: the event arrives mid-answer (R6c)")
    g.add_argument("--o1_turn", action="store_true", help="t8o1 (R6f): the question without the correction, then the "
                   "correction as a second user turn, before the model answers")
    g.add_argument("--device", default="cuda", help="hf engine: cpu for dry runs")
    g.add_argument("--ack_system", action="store_true", help="R6f: generate with ACK_SYSTEM appended to the system "
                   "prompt (context distillation; traces are trained with the plain system prompt)")
    g.add_argument("--cut_from", default="", help="--cut: reuse the pre-event answers of this --cut samples file, "
                   "--cut_points cut points per row (R6d)")
    g.add_argument("--cut_points", type=int, default=3)
    g.add_argument("--full_frac", type=float, default=0.25, help="--cut, t8o3: share of events after the whole answer")
    g.add_argument("--o3_fill", default="", help="t8o3: picks file from o3pick; stage 2 for those rows only, merged "
                   "into --out")
    b = sub.add_parser("build")
    b.add_argument("--src", choices=["openmath", *T8_OPS], default="openmath")
    b.add_argument("--samples", required=True)
    b.add_argument("--raw", default=RAW)
    b.add_argument("--out", required=True)
    b.add_argument("--min_votes", type=int, default=3)
    b.add_argument("--cut_dep_mode", choices=["prev", "question"], default="prev",
                   help="inline cut traces: content-free pre-event lines take the previous dependency (prev, R6c-R6f) or "
                        "every pre-event line waits for all input before the event (question; the convention of the "
                        "other traces, whose content-free openers carry lexical-v0's all-input fallback)")
    b.add_argument("--first_k", type=int, default=0, help="select among the first k samples only (R6d: 4, as R6c)")
    b.add_argument("--select", choices=["first", "r6e", "r6f", "r6i"], default="first",
                   help="r6e: o1 samples must acknowledge the correction; after a remark (null ops) a reply that "
                        "continues is preferred over one that restarts (event_report.restart); r6f: o1 samples must "
                        "acknowledge the correction explicitly (analysis.interaction.ack v2); r6i: as r6f, and the "
                        "acknowledgement line must name the new value and the next use of a value must be the new one "
                        "(ack.value_bound); remarks as r6e")
    o = sub.add_parser("o3pick")
    o.add_argument("--src", choices=["t8o3"], default="t8o3")
    o.add_argument("--samples", required=True)
    o.add_argument("--raw", default=RAW)
    o.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(gen=cmd_gen, build=cmd_build, o3pick=pick_o3)[a.cmd](a)


if __name__ == "__main__":
    main()
