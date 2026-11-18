"""Counterfactual eval on layout E (vLLM venv): every branch of every selected group is one greedy episode.

Selection: groups of the first --n_items items that have Q branches, at most --max_splits splits per item
(the deepest and a random other one), so that the eval set is fixed across models. Records drop the token ids.
Writes OUT/records.jsonl and OUT/summary.json (turnstream.eval.cf_metrics: score + branch statistics).

Usage: python -m turnstream.eval.cf_eval --model M --groups $TURNSTREAM_ROOT/data/cf/gsm8k_test/groups.jsonl --out DIR \
          [--n_items 400] [--max_splits 2] [--sys default|none] [--user_prefix TEXT]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import time

from turnstream.render.event import END_MARK
from turnstream.prompts import SYS_NAMES
from turnstream.paths import hf_kw, vllm_kw


def select(groups: list[dict], n_items: int, max_splits: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for g in groups:
        if any(b["src"] in ("q", "null") for b in g["branches"]):  # GSM8K groups with Q samples; T7 event groups
            by[g["gsm8k_idx"]].append(g)
    out = []
    for idx in sorted(by)[:n_items]:
        gs = sorted(by[idx], key=lambda g: g["p"])
        pick = [gs[-1]] + (rng.sample(gs[:-1], min(max_splits - 1, len(gs) - 1)) if max_splits > 1 else [])
        out.extend(sorted(pick, key=lambda g: g["p"]))
    return out


def specs_for(g: dict, sys_prompt, user_prefix: str) -> list[dict]:
    from turnstream.episodes import branch_rounds
    out = []
    for i, b in enumerate(g["branches"]):
        if b.get("a_tgt") is None and b["src"] != "real":
            continue
        rounds = branch_rounds(g, b)
        if user_prefix:
            rounds[0] = user_prefix + rounds[0]
        out.append(dict(eid=f"{g['id']}/b{i}", group=g["id"], task=g.get("task", "gsm8k"), branch=b["src"], bidx=i,
                        sys=sys_prompt, rounds=rounds,
                        split=g["p"], a_tgt=b.get("a_tgt"), gold=b.get("gold_chain"), L_ref=b.get("n_tok") or 256))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_items", type=int, default=400)
    ap.add_argument("--max_splits", type=int, default=2)
    ap.add_argument("--sys", default="default", choices=["none"] + SYS_NAMES,
                    help="system prompt of the model's training data (L2s: livemind)")
    ap.add_argument("--user_prefix", default="")
    ap.add_argument("--max_round", type=int, default=384)
    ap.add_argument("--max_final", type=int, default=1536)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM

    from turnstream.eval.cf_metrics import branch_stats, score
    from turnstream.episodes import run_episodes
    from turnstream.prompts import SYSTEM_PROMPT
    os.makedirs(a.out, exist_ok=True)
    groups = select([json.loads(l) for l in open(a.groups)], a.n_items, a.max_splits)
    if a.sys == "none":
        sys_p = None
    else:
        from turnstream.prompts import sys_prompt
        sys_p = sys_prompt(a.sys)
    specs = [s for g in groups for s in specs_for(g, sys_p, a.user_prefix)]
    for s in specs:
        s["nr"] = a.sys == "livemind_nr"
    tk = AutoTokenizer.from_pretrained(a.model, **hf_kw(a.model))
    llm = LLM(a.model, **vllm_kw(a.model), dtype="bfloat16", seed=0, gpu_memory_utilization=a.gpu_mem, max_model_len=8192,
              enable_prefix_caching=True)
    t0 = time.time()
    res = run_episodes(llm, tk, specs, n=1, temperature=0.0, max_round=a.max_round, max_final=a.max_final)
    dt = time.time() - t0
    with open(os.path.join(a.out, "records.jsonl"), "w") as f:
        for r in res:
            f.write(json.dumps({k: v for k, v in r.items() if k not in ("ids", "gen")}) + "\n")
    summ = dict(model=a.model, groups=len(groups), episodes=len(res), wall_seconds=dt,
                gen_tokens=sum(sum(r["gen"]) for r in res), metrics=score(res, {g["id"]: g for g in groups}),
                branches=branch_stats(groups))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ["metrics"]["main"]), flush=True)


if __name__ == "__main__":
    main()
