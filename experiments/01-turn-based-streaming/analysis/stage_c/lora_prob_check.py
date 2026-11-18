"""vLLM-LoRA vs the training function for a LoRA adapter (check before the corrected LoRA verdicts).

On about N qfirst prefixes at pause ticks (taken from a pause_probe run's greedy histories; ticks after the true end
and after mid sentences, before the first reply), the probability that the first reply token is "[" (the start of
"[wait]"), after an empty think ("<think>\\n\\n</think>\\n\\n"), is computed
  vllm  base + adapter via vLLM-LoRA (bf16), as in the corrected evals       (vLLM venv)
  hf    the training function: fp32 base + unmerged peft adapter under bf16 autocast   (training venv)
Pass if |p_vllm - p_hf| <= 0.02 on every prefix (and reported: mean / max difference).
--adapter none: the same comparison for a full-FT model (--base = its final), the control for vLLM-vs-HF numerics.
--band LO HI (the merge error showed at the decision boundary): scan every pause tick of the given runs
with vLLM-LoRA and keep up to N prefixes with P([) in [LO, HI], then compare those with the training function.
Usage:
  <vllm venv> TURNSTREAM_PAUSE_INDEX=1 python -m analysis.stage_c.lora_prob_check vllm --base B --adapter A --rank R --dir PROBE_DIR --out J
  <train venv> python -m analysis.stage_c.lora_prob_check hf --base B --adapter A --out J      (reads and extends J)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from turnstream.paths import hf_kw, vllm_kw

PAUSE = re.compile(r"^\[pause( \d+)?\]$")
TAIL = "<think>\n\n</think>\n\n"


def prefixes(tk, d: str, n: int, seed: int = 0, all_ticks: bool = False) -> list[dict]:
    from turnstream.eval import pause_probe as pp
    from turnstream.pauses import index_pauses, pause_index_env
    from turnstream.render.event import system_text
    info = json.load(open(os.path.join(d, "run_info.json")))
    R = [json.loads(l) for l in open(os.path.join(d, "records.jsonl"))]
    specs = pp.build_specs(argparse.Namespace(set=info["set"], sys=info["sys"], pauses="ami", seed=info.get("seed", 0),
                                              limit=0, within=info.get("within", "ami")))
    if pause_index_env():
        specs = [dict(s, rounds=index_pauses(s["rounds"])) for s in specs]
    by = {(s["eid"], s["group"], s["branch"], s["bidx"]): s for s in specs}
    enc = lambda s: tk.encode(s, add_special_tokens=False)  # noqa: E731
    rng = random.Random(seed)
    rng.shuffle(R)
    out = []
    for r in R:
        if len(out) >= n:
            break
        s = by[(r["eid"], r["group"], r["branch"], r["bidx"])]
        U, T, e = s["rounds"], r["turns"], r["true_end"]
        first = next((i for i, t in enumerate(T) if t["out"].strip()), len(T))
        cand = [i for i in range(min(first, len(T))) if PAUSE.match(U[i].strip())]
        if not cand:
            continue
        picks = set(cand) if all_ticks else {rng.choice(cand)}
        ids = enc(system_text(s["sys"]))
        for i, t in enumerate(T[: max(picks) + 1]):
            ids += enc(("\n" if i else "") + f"<|im_start|>user\n{U[i]}<|im_end|>\n<|im_start|>assistant\n")
            if i in picks and len(ids) <= 15000:
                out.append(dict(eid=r["eid"], tick=i, after_end=i >= e, ids=ids + enc(TAIL)))
            th = t["think"].strip()
            ids += enc((f"<think>\n{th}\n</think>\n\n" if th else TAIL) + t.get("out_raw", t["out"]).strip())
            ids += [tk.convert_tokens_to_ids("<|im_end|>")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["vllm", "hf"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--band", type=float, nargs=2, default=None,
                    help="scan all pause ticks of --dir (comma-separated runs) and keep prefixes with P([) in [lo, hi]")
    ap.add_argument("--gpu_mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.base, **hf_kw(a.base))
    lb = tk.encode("[wait]", add_special_tokens=False)[0]  # "["
    if a.mode == "vllm":
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        if a.band:  # scan every pause tick of the given runs; keep up to n prefixes with P([) inside the band
            P = [p for d in a.dir.split(",") for p in prefixes(tk, d, 4000, all_ticks=True)]  # at most 4000 per run
        else:
            P = prefixes(tk, a.dir, a.n)
        full = a.adapter == "none"  # control: a full-FT model (--base) without an adapter, same comparison
        llm = LLM(a.base, **vllm_kw(a.base), dtype="bfloat16", seed=0, gpu_memory_utilization=a.gpu_mem, max_model_len=16384,
                  **({} if full else dict(enable_lora=True, max_lora_rank=a.rank, max_loras=1)))
        res = llm.generate([dict(prompt_token_ids=p["ids"]) for p in P], SamplingParams(temperature=0, max_tokens=1,
                           logprobs=20), use_tqdm=False,
                           **({} if full else dict(lora_request=LoRARequest("a", 1, a.adapter))))
        for p, r in zip(P, res):
            lp = r.outputs[0].logprobs[0]
            p["p_vllm"] = math.exp(lp[lb].logprob) if lb in lp else 0.0
        scanned = len(P)
        if a.band:
            lo, hi = a.band
            inb = [p for p in P if lo <= p["p_vllm"] <= hi]
            random.Random(0).shuffle(inb)
            P = inb[: a.n]
        json.dump(dict(adapter=a.adapter, dir=a.dir, scanned=scanned, band=a.band, items=P), open(a.out, "w"))
        print("vllm done: scanned", scanned, "kept", len(P))
        return
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    J = json.load(open(a.out))
    model = AutoModelForCausalLM.from_pretrained(a.base, **hf_kw(a.base), torch_dtype=torch.float32).cuda()
    model = (model if a.adapter == "none" else PeftModel.from_pretrained(model, a.adapter)).eval()
    diffs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for p in J["items"]:
            x = torch.tensor([p["ids"]], device="cuda")
            logits = model(input_ids=x).logits[0, -1].float()
            p["p_hf"] = float(torch.softmax(logits, -1)[lb])
            diffs.append(abs(p["p_hf"] - p["p_vllm"]))
    J["max_abs_diff"], J["mean_abs_diff"] = max(diffs), sum(diffs) / len(diffs)
    J["pass"] = J["max_abs_diff"] <= 0.02
    for p in J["items"]:
        del p["ids"]
    json.dump(J, open(a.out, "w"), indent=1)
    for p in J["items"]:
        print(f"{p['eid'][:28]:28s} tick {p['tick']:4d} {'end' if p['after_end'] else 'mid'}  P([) vllm {p['p_vllm']:.4f}  "
              f"hf {p['p_hf']:.4f}  diff {p['p_vllm'] - p['p_hf']:+.4f}")
    signed = sum(p["p_vllm"] - p["p_hf"] for p in J["items"]) / len(J["items"])
    print(f"max |diff| {J['max_abs_diff']:.4f}  mean {J['mean_abs_diff']:.4f}  mean signed (vllm - hf) {signed:+.4f}  "
          f"pass {J['pass']}")


if __name__ == "__main__":
    main()
