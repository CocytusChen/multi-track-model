"""RL rollout worker (vLLM venv): serves layout E episodes to the GRPO trainer (turnstream.train.grpo) through files.

Protocol in the control directory CTL (a tmpfs directory is recommended: the trainer dumps the weights there
every step):
  trainer writes  req_<step>.json   {step, weights (HF dir or null), specs, n, temperature, top_p, max_round,
                                     max_final, budget, share_prefix}   (written as .tmp, then renamed)
  worker writes   res_<step>.json   {step, results, t_reload, t_rollout, n_gen_tokens}
  STOP            the worker exits
New weights are loaded in place (collective_rpc reload_weights from the trainer's safetensors dump) and the prefix
cache is reset, so no rollout of step s uses the KV of older weights.

Usage: CUDA_VISIBLE_DEVICES=G python -m turnstream.train.worker --model INIT --ctl CTL_DIR
"""

from __future__ import annotations

import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctl", required=True)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM

    from turnstream.episodes import run_episodes
    from turnstream.paths import hf_kw, vllm_kw
    os.makedirs(a.ctl, exist_ok=True)
    tk = AutoTokenizer.from_pretrained(a.model, **hf_kw(a.model))
    llm = LLM(a.model, **vllm_kw(a.model), dtype="bfloat16", seed=a.seed, gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_model_len, enable_prefix_caching=True)
    current = a.model
    open(os.path.join(a.ctl, "READY"), "w").write(str(os.getpid()))
    print("worker ready", flush=True)
    step = 0
    while True:
        if os.path.exists(os.path.join(a.ctl, "STOP")):
            print("stop", flush=True)
            return
        req_p = os.path.join(a.ctl, f"req_{step}.json")
        if not os.path.exists(req_p):
            time.sleep(0.2)
            continue
        req = json.load(open(req_p))
        t0 = time.time()
        if req.get("weights") and req["weights"] != current:
            llm.collective_rpc("reload_weights", kwargs=dict(weights_path=req["weights"]))
            llm.reset_prefix_cache()
            current = req["weights"]
        t1 = time.time()
        res = run_episodes(llm, tk, req["specs"], n=req["n"], temperature=req.get("temperature", 1.0),
                           top_p=req.get("top_p", 1.0), max_round=req.get("max_round", 384),
                           max_final=req.get("max_final", 1536), budget=req.get("budget"),
                           share_prefix=req.get("share_prefix", False))
        if any((r.get("meta") or {}).get("kind") == "general" for r in res):  # B3: lm-eval checks (this venv)
            from turnstream.train.pause_env import worker_checks
            worker_checks(res)
        t2 = time.time()
        out = dict(step=step, results=res, t_reload=t1 - t0, t_rollout=t2 - t1,
                   n_gen_tokens=sum(sum(r["gen"]) for r in res))
        tmp = os.path.join(a.ctl, f"res_{step}.json.tmp")
        json.dump(out, open(tmp, "w"))
        os.replace(tmp, os.path.join(a.ctl, f"res_{step}.json"))
        os.remove(req_p)
        print(f"step {step}: {len(res)} episodes, reload {t1 - t0:.1f}s, rollout {t2 - t1:.1f}s", flush=True)
        step += 1


if __name__ == "__main__":
    main()
