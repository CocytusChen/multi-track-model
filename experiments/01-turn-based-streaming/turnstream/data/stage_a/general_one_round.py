"""L2s-tx2 (a test only): the L2s-tx mix plus about 700 general non-math one-round items, to test whether
general one-round coverage fixes L2s-tx's empty IFEval replies (74.7%, 93% of them a closed think with nothing after).

prompts  databricks-dolly-15k (CC BY-SA 3.0, $TURNSTREAM_ROOT/data/dolly; not an eval set): categories open_qa,
         general_qa, brainstorming, creative_writing, classification, summarization; instruction (+ context) without
         digits or math words, at most 2,000 characters; 160 per category, seed 0.
gen      the frozen base in thinking mode, one round: the default system prompt, the prompt + the layout's end mark as
         the user message, native CoT (k 2, T 0.6, top-p 0.95, top-k 20, max 4,096 tokens); the first sample that
         stops, closes the think and has a non-empty reply is kept. No correctness filter.
         Writes data/sa/tx2_gen.jsonl {key, category, prompt, think, reply} and tx2_gen.stats.json.
build    one-round layout E traces (the whole prompt in one input segment; think and reply lines dep = 1), up to 720,
         half with the default static prompt and half with livemind_t (seed 0, per trace), appended to the L2s-tx
         mix: data/sa/coldstart_l2s_tx2_mix.jsonl and .stats.json.
Usage: python -m turnstream.data.stage_a.general_one_round gen [--gpu_mem 0.5] | build
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
from turnstream.paths import ROOT, hf_kw, lazy, raw, vllm_kw

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
D = lazy("data", "sa")
CATS = ("open_qa", "general_qa", "brainstorming", "creative_writing", "classification", "summarization")
MATH = re.compile(r"\d|calculat|equation|math|arithmetic|solve|sum of|how many|how much|percent|average", re.I)
THINK_RE = re.compile(r"(?s)^\s*<think>(.*?)</think>\s*(.*)$")


def prompts(per_cat: int = 160, seed: int = 0) -> list[dict]:
    by = collections.defaultdict(list)
    for i, l in enumerate(open(raw("dolly", "databricks-dolly-15k.jsonl"))):
        d = json.loads(l)
        if d["category"] not in CATS:
            continue
        p = d["instruction"].strip() + ("\n\n" + d["context"].strip() if d["context"].strip() else "")
        if MATH.search(p) or len(p) > 2000:
            continue
        by[d["category"]].append(dict(key=f"dolly/{i}", category=d["category"], prompt=p))
    rng = random.Random(seed)
    out = []
    for c in CATS:
        rng.shuffle(by[c])
        out += by[c][:per_cat]
    return out


def cmd_gen(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from turnstream.render.event import END_MARK
    from turnstream.prompts import BASE, SYSTEM_PROMPT
    items = prompts()
    tk = AutoTokenizer.from_pretrained(BASE, **hf_kw(BASE))
    llm = LLM(BASE, **vllm_kw(BASE), dtype="bfloat16", seed=0, gpu_memory_utilization=a.gpu_mem, max_model_len=8192)
    sp = SamplingParams(n=2, temperature=0.6, top_p=0.95, top_k=20, max_tokens=4096)
    msgs = [tk.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": x["prompt"] + END_MARK}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True) for x in items]
    res = llm.generate(msgs, sp)
    st = collections.Counter()
    with open(f"{D}/tx2_gen.jsonl", "w") as f:
        for x, r in zip(items, res):
            st[f"{x['category']}_items"] += 1
            for o in r.outputs:
                t = o.text if o.text.lstrip().startswith("<think>") else "<think>" + o.text
                m = THINK_RE.match(t)
                if o.finish_reason != "stop" or m is None:
                    st["reject_length" if o.finish_reason != "stop" else "reject_no_think"] += 1
                    continue
                think, reply = m.group(1).strip(), m.group(2).strip()
                if not reply:
                    st["reject_empty_reply"] += 1
                    continue
                if not think:
                    st["reject_empty_think"] += 1
                    continue
                f.write(json.dumps(dict(x, think=think, reply=reply)) + "\n")
                st[f"{x['category']}_kept"] += 1
                st["kept"] += 1
                break
    json.dump(dict(sorted(st.items())), open(f"{D}/tx2_gen.stats.json", "w"), indent=1)
    print(json.dumps(dict(sorted(st.items()))), flush=True)


def cmd_build(a):
    from turnstream.prompts import LIVEMIND_SYS_T
    from turnstream.prompts import SYSTEM_PROMPT
    from turnstream.trace import Trace
    gen = [json.loads(l) for l in open(f"{D}/tx2_gen.jsonl")]
    random.Random(a.seed).shuffle(gen)
    gen = gen[:a.n]
    st = collections.Counter()
    out = f"{D}/coldstart_l2s_tx2_mix.jsonl"
    with open(out, "w") as f:
        for l in open(f"{D}/coldstart_l2s_tx_mix.jsonl"):
            f.write(l)
            st["l2s_tx"] += 1
        for g in gen:
            half = "default" if random.Random(f"{a.seed}/{g['key']}").random() < 0.5 else "livemind_t"
            d = dict(id=f"tx2/{g['key']}", task="general",
                     streams=[dict(name="system", role="static", text=SYSTEM_PROMPT if half == "default" else LIVEMIND_SYS_T),
                              dict(name="user", role="input", segments=[dict(id="u0", text=g["prompt"], dep={})]),
                              dict(name="answer", role="output", segments=[
                                  dict(id="t0", text=g["think"] + "\n", dep={"user": 1}, kind="think"),
                                  dict(id="o0", text=g["reply"] + "\n", dep={"user": 1}, kind="final")])],
                     source=dict(dataset="databricks/databricks-dolly-15k", license="CC BY-SA 3.0", key=g["key"],
                                 category=g["category"], op="plain", mix=half,
                                 generator=dict(level="l2s_t", model="base", thinking=True, instruction="default",
                                                sampling=dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=4096))),
                     dep_meta=dict(method="one_round"), answer={}, arrival=None)
            Trace.from_dict(d).validate()
            f.write(json.dumps(d) + "\n")
            st[f"general_{half}"] += 1
            st[f"general_{g['category']}"] += 1
    st["general"] = len(gen)
    st["general_share"] = round(len(gen) / (len(gen) + st["l2s_tx"]), 3)
    json.dump(dict(sorted(st.items())), open(out.replace(".jsonl", ".stats.json"), "w"), indent=1)
    print(json.dumps(dict(sorted(st.items()))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "build"])
    ap.add_argument("--gpu_mem", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=720)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cmd_gen(a) if a.cmd == "gen" else cmd_build(a)


if __name__ == "__main__":
    main()
