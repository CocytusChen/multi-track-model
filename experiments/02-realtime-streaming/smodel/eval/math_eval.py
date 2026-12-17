"""GSM8K / MATH500 evaluation of Stream (MS) and single-stream models, with the released sec5 prompts and scorers.

Scoring uses math-verify and the released prompt format.
Stream models are decoded with the batched tick decoder (smodel.decode); every assistant token is logged with
its tick.

Usage:
  python -m smodel.eval.math_eval --model RUN/final --kind ms --task gsm8k --out OUT_DIR [--n 0]
  python -m smodel.eval.math_eval --model RUN/final --kind single --task math500 --out OUT_DIR
  python -m smodel.eval.math_eval --model RUN/final --kind ms --task gsm8k --check_released 50 --out OUT_DIR
"""

from __future__ import annotations

from rtstream import paths as rtpaths

import argparse
import json
import os
import re
import time

import torch

from ..arrival import Arrival
from ..decode import DecodeConfig, decode_ms, generate_single
from ..model import load_ms_model, load_single_model
from ..render import Tok
from .latency import ms_latency, single_latency

from .math_answers import gsm8k_gold, math_prompt, sample_rows, scoring_payload, verify_answer


def load_items(task: str, n: int, seed: int = 42, think_mode: str = "auto", bare: bool = False) -> list[dict]:
    from datasets import load_dataset

    if task in ("gsm8k", "gsm8k_train"):
        rows = sample_rows(load_dataset("openai/gsm8k", "main"), n, seed, train=task == "gsm8k_train")
        return [dict(prompt=row["question"].strip() if bare else math_prompt(row["question"], think_mode, gsm8k=True),
                     gold=gsm8k_gold(row["answer"])) for row in rows]
    if task == "math500":
        rows = sample_rows(load_dataset("HuggingFaceH4/MATH-500"), n, seed)
        return [dict(prompt=row["problem"].strip() if bare else math_prompt(row["problem"], think_mode, gsm8k=False),
                     gold=str(row["answer"])) for row in rows if str(row.get("answer", "")).strip()]
    raise ValueError(task)


def score(task: str, text: str, gold: str) -> dict:
    payload = scoring_payload(text, numeric=task in ("gsm8k", "gsm8k_train"))
    ok, parsed = verify_answer(text if payload is None else payload, gold)
    return dict(ok=ok, fmt=boxed_payload(text) is not None, pred=parsed if payload is None else payload)


def boxed_payload(text: str) -> str | None:
    """Last non-placeholder \\boxed{...} payload (balanced braces)."""
    out = []
    for m in re.finditer(r"\\boxed\s*\{", text or ""):
        k, d, s = m.end(), 1, m.end()
        while k < len(text) and d > 0:
            d += (text[k] == "{") - (text[k] == "}")
            k += 1
        if d == 0:
            p = text[s: k - 1].strip()
            if p and "<value>" not in p.lower() and p.lower() != "value":
                out.append(p)
    return out[-1] if out else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", choices=["ms", "single"], required=True)
    ap.add_argument("--task", choices=["gsm8k", "gsm8k_train", "math500"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--items", default=None, help="jsonl with prompt/gold instead of the task's dataset (scored as --task)")
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--think_mode", choices=["auto", "think"], default="auto", help='released prompt; "think" adds "Think step by step."')
    ap.add_argument("--enable_thinking", action="store_true", help="single: Qwen3 thinking chat template; scored after </think>")
    ap.add_argument("--bare", action="store_true", help="the question only (as in training), no released wrapper")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--layout", default="ms_sec5")
    ap.add_argument("--arrival", default="constant")
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--input_idle", choices=["wait", "skip"], default="wait", help="ms_dense input idle ticks")
    ap.add_argument("--input_pos", choices=["tick", "count"], default="tick", help="ms_dense input positions")
    ap.add_argument("--wait_bias", type=float, default=0.0)
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32",
                    help="fp32 batched is verified to match the released batch-1 decoder; bf16 batched is not (iteration only)")
    ap.add_argument("--released_dtype", choices=["fp32", "bf16"], default=None,
                    help="dtype of the batch-1 reference in --check_released (default: same as --dtype)")
    ap.add_argument("--check_released", type=int, default=0,
                    help="also run the released batch-1 generate_stream on the first N items and compare tokens")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.items:  # custom items: jsonl with "prompt" and "gold" (other fields are carried into the records)
        items = [json.loads(l) for l in open(args.items) if l.strip()]
        items = items[: args.n] if args.n else items
    else:
        items = load_items(args.task, args.n, think_mode=args.think_mode, bare=args.bare)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    if args.kind == "ms":
        model = load_ms_model(args.model, dtype=DT[args.dtype]).to(dev).eval()
        from transformers import AutoTokenizer
        tok = Tok(AutoTokenizer.from_pretrained(args.model, **rtpaths.hf_kwargs(args.model)), add_wait=args.layout != "ms_sec5")
        # per-item seeds; speech pauses in units of the mean gap, as in training (smodel.train)
        sp = (3.0 / args.rho, 8.0 / args.rho) if args.arrival == "speech" else (0.0, 0.0)
        arrs = [Arrival(args.arrival, args.rho, *sp, seed=i) for i in range(len(items))]
        res = decode_ms(model, tok, [{"user_text": it["prompt"], "arrival": a} for it, a in zip(items, arrs)],
                        DecodeConfig(layout=args.layout, max_new_tokens=args.max_new_tokens,
                                     batch_size=args.batch_size, wait_bias=args.wait_bias, progress=True,
                                     input_idle=args.input_idle, input_pos=args.input_pos))
    else:
        model = load_single_model(args.model, dtype=DT[args.dtype]).to(dev).eval()
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(args.model, **rtpaths.hf_kwargs(args.model))
        res = generate_single(model, tk, [it["prompt"] for it in items], max_new_tokens=args.max_new_tokens,
                              batch_size=args.batch_size, enable_thinking=args.enable_thinking)
    wall = time.time() - t0

    n_ok = n_fmt = n_trunc = 0
    n_tok = []
    lat = []
    tk_ = tok.tk if args.kind == "ms" else tk
    dec = lambda ids: tk_.decode(ids, skip_special_tokens=True)  # noqa: E731
    with open(os.path.join(args.out, f"{args.task}.jsonl"), "w") as f:
        for it, r in zip(items, res):
            s = score(args.task, r["text"].split("</think>")[-1] if args.enable_thinking else r["text"], it["gold"])
            n_ok += s["ok"]
            n_fmt += s["fmt"]
            n_trunc += bool(r["truncated"])
            nt = len(r["tokens"]) if "tokens" in r else r["n_tokens"]
            n_tok.append(nt)
            if args.kind == "ms":
                L = ms_latency(r, dec, tok.wait, tok.im_end)
            else:
                L = single_latency(r["prompt_tokens"], r["ids"], dec)
            lat.append(L)
            f.write(json.dumps(dict(id=it.get("id"), prompt=it["prompt"], gold=it["gold"], **s, **r, latency=L)) + "\n")
    summ = dict(task=args.task, model=args.model, kind=args.kind, layout=args.layout if args.kind == "ms" else "single",
                arrival=dict(kind=args.arrival, rho=args.rho) if args.kind == "ms" else None,
                input_idle=args.input_idle, input_pos=args.input_pos,
                n=len(items), acc=100 * n_ok / len(items), fmt=100 * n_fmt / len(items), truncated=n_trunc,
                mean_gen_tokens=sum(n_tok) / len(n_tok), max_new_tokens=args.max_new_tokens, wall_seconds=wall,
                batch_size=args.batch_size, dtype=args.dtype)
    def mean(key):
        v = [x[key] for x in lat if x.get(key) is not None]
        return sum(v) / len(v) if v else None

    summ["latency_ticks"] = {k: mean(k) for k in ("T_end", "T_commit", "T_done", "L_ans", "L_done", "TNFT")}
    summ["latency_ticks"]["no_commit"] = sum(x["T_commit"] is None for x in lat)
    if args.kind == "ms":
        batches = {}
        for r in res:
            batches[(r["batch_steps"], r["batch_seconds"])] = r["batch_size"]
        tot_steps = sum(k[0] for k in batches)
        tot_sec = sum(k[1] for k in batches)
        summ.update(decode_ticks=tot_steps, decode_seconds=tot_sec, s_per_tick=tot_sec / max(1, tot_steps))
    if args.check_released:
        rdt = args.released_dtype or args.dtype
        ref_model = model if rdt == args.dtype else None
        if ref_model is None:
            loader = load_ms_model if args.kind == "ms" else load_single_model
            ref_model = loader(args.model, dtype=DT[rdt]).to(dev).eval()
        n = args.check_released
        if args.kind == "ms":
            summ["released_check"] = check_released(ref_model, tok, items[:n], res[:n], args.max_new_tokens,
                                                    args.out, args.task)
        else:
            summ["released_check"] = check_single_b1(ref_model, tk, items[:n], res[:n], args.max_new_tokens, args.task)
        summ["released_check"]["dtype"] = rdt
    summ.update(think_mode=args.think_mode, enable_thinking=args.enable_thinking, bare=args.bare)
    with open(os.path.join(args.out, f"{args.task}_summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ))


DT = {"fp32": torch.float32, "bf16": torch.bfloat16}


def check_single_b1(model, tk, items, res, max_new_tokens, task):
    """HF generate at batch size 1 (no padding) vs our batched generate_single."""
    n_eq, first_div, ok_ref = 0, [], 0
    t0 = time.time()
    for it, r in zip(items, res):
        o = generate_single(model, tk, [it["prompt"]], max_new_tokens=max_new_tokens, batch_size=1)[0]
        eq = o["ids"] == r["ids"]
        n_eq += eq
        if not eq:
            first_div.append(next((j for j, (a, b) in enumerate(zip(o["ids"], r["ids"])) if a != b),
                                  min(len(o["ids"]), len(r["ids"]))))
        ok_ref += score(task, o["text"], it["gold"])["ok"]
    return dict(n=len(items), identical=n_eq, first_divergence_index=first_div, released_seconds=time.time() - t0,
                acc_released=100 * ok_ref / len(items),
                acc_batched=100 * sum(score(task, r["text"], it["gold"])["ok"] for it, r in zip(items, res)) / len(items))


def check_released(model, tok, items, res, max_new_tokens, out_dir, task):
    """Released batch-1 generate_stream (same weights, bf16, greedy) vs our batched decoder."""
    n_eq = 0
    first_div = []
    t0 = time.time()
    ok_ref = 0
    for it, r in zip(items, res):
        o = model.generate_stream(question_text=it["prompt"], max_new_tokens=max_new_tokens, do_sample=False)
        ref = o[0].tolist()
        ours = [i for i, _ in r["tokens"]]
        eq = ref == ours
        n_eq += eq
        if not eq:
            k = next((j for j, (a, b) in enumerate(zip(ref, ours)) if a != b), min(len(ref), len(ours)))
            first_div.append(k)
        text = tok.tk.decode(ref, skip_special_tokens=True).strip()
        ok_ref += score(task, text, it["gold"])["ok"]
    return dict(n=len(items), identical=n_eq, first_divergence_index=first_div, released_seconds=time.time() - t0,
                acc_released=100 * ok_ref / len(items),
                acc_batched=100 * sum(score(task, r["text"], it["gold"])["ok"] for it, r in zip(items, res)) / len(items))


if __name__ == "__main__":
    main()
