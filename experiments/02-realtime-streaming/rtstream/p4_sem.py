"""Completeness labels for the P4 reward v2 : per spec, for every main-input unit j, whether the arrived
prefix (units 0..j) is a complete request, as judged by Qwen3-8B with p2_build.label_sem's question (SEM_ASK, greedy,
one token). Labels the P2 shards already computed (runs/rt_p2/full/8b_s*/sem_labels.json, keyed by the stripped
prefix) are reused; the rest are labelled here.
  cover  SPECS.jsonl [...]          (CPU) prefixes per file and the share already labelled
  label  OUT.json SHARD NSHARD SPECS.jsonl [...] (GPU, 8B) label the missing prefixes -> OUT.json (prefix -> bool)
  attach IN.jsonl OUT.jsonl LABELS.json [...]   (CPU) spec["sem_complete"] = [bool per unit] (None if unlabelled)
Usage (vLLM venv): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt PYTHONPATH=. python -m rtstream.p4_sem cover SPECS.jsonl
"""
from __future__ import annotations

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_vllm

import glob
import json
import os
import sys

S = rtpaths.root()
T8 = rtpaths.teacher_model()


def prefixes(sp, tok, I, stok):
    from .p2_build import episode
    e = episode(sp, tok, I, stok)
    out, text = [], ""
    for j in range(len(e.spec["units"])):
        text += e.unit_meta[(0, j)][0]
        out.append(text.strip())
    return out


def _setup():
    from transformers import AutoTokenizer

    from .format import Ids, extend_tokenizer
    from .stable_tok import StableTokenizer
    tok = extend_tokenizer(AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers"))
    return tok, Ids.of(tok), StableTokenizer(tok)


def p2_cache():
    c = {}
    for f in glob.glob(f"{S}/runs/rt_p2/full/8b_s*/sem_labels.json"):
        c.update(json.load(open(f)))
    return c


def cover(*paths):
    tok, I, stok = _setup()
    c = p2_cache()
    for p in paths:
        n = hit = 0
        for l in open(p):
            for x in prefixes(json.loads(l), tok, I, stok):
                n += 1
                hit += x in c
        print(os.path.basename(p), dict(prefixes=n, labelled=hit, share=round(hit / max(1, n), 4)), flush=True)


def label(out, shard, nshard, *paths):
    tok, I, stok = _setup()
    c = p2_cache()
    todo = {x for p in paths for l in open(p) for x in prefixes(json.loads(l), tok, I, stok)} - set(c)
    label_texts(out, shard, nshard, todo)


def label_jsonl(out, shard, nshard, *paths):
    texts = set()
    for path in paths:
        with open(path) as stream:
            texts.update(json.loads(line)["prefix"] for line in stream)
    label_texts(out, shard, nshard, texts)


def label_texts(out, shard, nshard, texts):
    import math

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from .teacher import SEM_ASK
    shard, nshard = int(shard), int(nshard)
    if not 0 <= shard < nshard:
        raise ValueError("shard must be in [0, nshard)")
    todo = sorted(texts)[shard::nshard]
    print("to label", len(todo), flush=True)
    tk = AutoTokenizer.from_pretrained(T8, **rtpaths.hf_kwargs(T8))
    llm = load_vllm(LLM, T8, gpu_memory_utilization=0.5, max_model_len=4096, seed=0, enable_prefix_caching=True)
    yes = {tk.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes")}
    no = {tk.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no")}
    res = {}
    for i in range(0, len(todo), 20000):
        chunk = todo[i:i + 20000]
        prompts = [tk.apply_chat_template([{"role": "user", "content": SEM_ASK.format(x=t)}], add_generation_prompt=True,
                                          enable_thinking=False, tokenize=False) for t in chunk]
        outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20), use_tqdm=False)
        for t, o in zip(chunk, outs):
            lp = o.outputs[0].logprobs[0]
            res[t] = sum(math.exp(v.logprob) for k, v in lp.items() if k in yes) > \
                sum(math.exp(v.logprob) for k, v in lp.items() if k in no)
        print(f"labelled {min(i + 20000, len(todo))} / {len(todo)}", flush=True)
    json.dump(res, open(out, "w"))


def attach(inp, outp, *label_files):
    tok, I, stok = _setup()
    c = p2_cache()
    for f in label_files:
        c.update(json.load(open(f)))
    n = miss = 0
    with open(outp, "w") as fo:
        for l in open(inp):
            sp = json.loads(l)
            lab = [c.get(x) for x in prefixes(sp, tok, I, stok)]
            n += len(lab)
            miss += sum(x is None for x in lab)
            sp["sem_complete"] = lab
            fo.write(json.dumps(sp) + "\n")
    print(dict(units=n, unlabelled=miss), flush=True)


if __name__ == "__main__":
    {"cover": cover, "label": label, "label_jsonl": label_jsonl, "attach": attach}[sys.argv[1]](*sys.argv[2:])
