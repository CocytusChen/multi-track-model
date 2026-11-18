"""Plain streaming eval on layout E (no counterfactual branches): MATH500 (or GSM8K test) problems arrive one sentence
per round (bare question, "[end of input]" on the last), greedy episodes (turnstream.episodes.run_episodes).

run    (vLLM venv)  writes OUT/records.jsonl (rounds, turns, answer payload, gold, latency fields)
score  (training venv: math_verify)  writes OUT/summary.json: accuracy (turnstream.eval.answers.math_ok on the last answer
       payload of the output stream), post-end tokens, pre-end share, truncation

Usage: python -m turnstream.eval.plain_eval run --model M --task math500 --out DIR
       python -m turnstream.eval.plain_eval score --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

from turnstream.render.event import END_MARK
from turnstream.prompts import SYS_NAMES
from turnstream.paths import hf_kw, vllm_kw


def cmd_run(a):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM

    from turnstream.eval.answers import last_payload
    from turnstream.episodes import run_episodes, sentences
    from turnstream.prompts import sys_prompt
    if a.task == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500")["test"]
        items = [(e["problem"], e["answer"]) for e in ds]
    else:
        ds = load_dataset("openai/gsm8k", "main")["test"]
        items = [(e["question"], e["answer"].split("####")[-1].strip()) for e in ds]
    specs = []
    for i, (q, gold) in enumerate(items):
        rounds = sentences(q) or [q]
        rounds[-1] += END_MARK
        specs.append(dict(eid=str(i), group=str(i), branch="real", bidx=0, sys=sys_prompt(a.sys), rounds=rounds,
                          split=len(rounds), a_tgt=None, gold=gold, L_ref=256))
    for s in specs:
        s["nr"] = a.sys == "livemind_nr"
    tk = AutoTokenizer.from_pretrained(a.model, **hf_kw(a.model))
    llm = LLM(a.model, **vllm_kw(a.model), dtype="bfloat16", seed=0, gpu_memory_utilization=a.gpu_mem, max_model_len=8192,
              enable_prefix_caching=True)
    res = run_episodes(llm, tk, specs, n=1, temperature=0.0, max_round=a.max_round, max_final=a.max_final)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "records.jsonl"), "w") as f:
        for r in res:
            r["payload"] = last_payload("\n".join(t["out"] for t in r["turns"] if t["out"]))
            f.write(json.dumps({k: v for k, v in r.items() if k not in ("ids", "gen")}) + "\n")


def cmd_score(a):
    from turnstream.eval.answers import math_ok
    R = [json.loads(l) for l in open(os.path.join(a.out, "records.jsonl"))]
    ok = [math_ok(r["payload"], r["gold"]) for r in R]
    tot = [r["n_pre"] + r["n_post"] for r in R]
    s = dict(n=len(R), acc=round(100 * statistics.mean(ok), 1), n_post=round(statistics.mean(r["n_post"] for r in R), 1),
             pre_share=round(100 * statistics.mean(r["n_pre"] / t if t else 0 for r, t in zip(R, tot)), 1),
             pre_end_output=round(100 * statistics.mean(any(x["out"] for x in r["turns"][:-1]) for r in R), 1),
             truncated=round(100 * statistics.mean(r["truncated"] > 0 for r in R), 1))
    json.dump(s, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score"])
    ap.add_argument("--model")
    ap.add_argument("--task", default="math500", choices=["math500", "gsm8k"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_round", type=int, default=384)
    ap.add_argument("--max_final", type=int, default=2048)
    ap.add_argument("--gpu_mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    ap.add_argument("--sys", default="default", choices=SYS_NAMES)
    a = ap.parse_args()
    (cmd_run if a.cmd == "run" else cmd_score)(a)


if __name__ == "__main__":
    main()
