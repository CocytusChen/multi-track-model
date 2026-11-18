"""Stage B5 think-track test (docs/method.md). Eval only, base
Qwen3-1.7B, zero-shot, full input, single round, greedy, no stream embedding.

Arms:
  (i)   native: the chat template with thinking. The model writes <think> ... </think> and the reply (cap 4096 in all).
  (ii)  the think as its own track with the marker:  P + "<|im_start|>assistant\\n<think>\\n" + THINK + "\\n</think><|im_end|>\\n"
        + reply track "<|im_start|>assistant\\n" + reply
  (iii) the same think track without <think> / </think>.
- THINK is arm (i)'s own think text, held fixed (teacher-forced), so the arms differ only in how the think is
  presented. Only the reply track is generated (cap 2048).
- Mask: block-causal (the reply sees P, the whole think track and its own past), generated sequentially. The lockstep
  case is left out.
- Positions:
  (a) row index (Multi-Stream Sec 7): contiguous, as native, so this tests framing and the marker. Runs in vLLM.
  (b) per-stream counters (Multi-Stream Sec 5/6): think tokens at |P| + k; the reply track's counter restarts at |P|
      + j, so think and reply share position ids. Runs in HF: the prefix is cached with its normal positions, then
      the reply track is fed with custom position_ids.
Extra arms (not in the confirmed spec; added because the base re-thinks on every new assistant turn): ii_a_nt /
iii_a_nt, the reply track opened with an empty think block, so the reply must use the think track instead of re-solving.
Measures: accuracy (MATH500: math_verify on the reply; GSM8K: same_answer; ifeval1: lm-eval prompt-level strict),
agreement with (i)'s answer, think-vs-reply disagreement (the reply's final answer differs from the think's last
stated answer: does the reply read the think track?), re-think rate (the reply track opens a new <think>; scored on
the text after its last </think>), reply length, and the mean NLL of (i)'s think under each framing.
Sets: MATH500 (500), GSM8K test 400 (the pause-suite selection, full question), ifeval1 (541 prompts).
Usage: <vllm venv> -m turnstream.eval.think_track gen   --out DIR      (arm i, then ii_a / iii_a; GPU)
       <vllm venv> -m turnstream.eval.think_track gen_b --out DIR      (ii_b / iii_b and the think NLL; HF, GPU)
       <venv>      -m turnstream.eval.think_track score --out DIR      (math in the streaming-model venv, ifeval in vllm)
"""

from __future__ import annotations

import argparse
import json
import os
import re
from turnstream.paths import ROOT, hf_kw, vllm_kw

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
CAP_NATIVE, CAP_REPLY_A, CAP_REPLY = 4096, 4096, 2048  # reply caps: scheme (a) in vLLM 4096, (b) in HF 2048
NO_THINK = "<think>\n\n</think>\n\n"  # extra arms *_nt: the reply track opens with an empty think (no re-solve)
THINK_RE = re.compile(r"(?s)^\s*<think>(.*?)</think>\s*(.*)$")


def items(limit: int = 0):
    from datasets import load_dataset

    from turnstream.eval.cf_eval import select
    from turnstream.eval.stream_ifeval import load_docs
    out = [dict(set="math500", id=f"math500/{i}", q=e["problem"], gold=e["answer"])
           for i, e in enumerate(load_dataset("HuggingFaceH4/MATH-500")["test"])]
    gs = select([json.loads(l) for l in open(f"{S}/data/cf/gsm8k_test/groups.jsonl")], 400, 1)
    out += [dict(set="gsm8k", id=f"gsm8k/{g['gsm8k_idx']}", q=" ".join(g["segments"]), gold=g["gold"]) for g in gs]
    out += [dict(set="ifeval1", id=f"ifeval1/{i}", q=d["prompt"], gold=None, doc_idx=i) for i, d in enumerate(load_docs())]
    if limit:  # smoke tests: the first `limit` items of each set
        seen = {}
        out = [x for x in out if seen.setdefault(x["set"], []).append(1) or len(seen[x["set"]]) <= limit]
    return out


HEADER = "<|im_start|>assistant\n"


def prompt0(tk, q):
    """P0: system + user turns, without the assistant header (each track brings its own)."""
    from turnstream.prompts import SYSTEM_PROMPT
    return tk.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}],
                                  tokenize=False, add_generation_prompt=False, enable_thinking=True)


def think_track(think: str, marker: bool) -> str:
    """The think track (header, body, end) followed by the reply track's header."""
    body = f"<think>\n{think}\n</think>" if marker else think
    return f"{HEADER}{body}<|im_end|>\n{HEADER}"


def split_native(text: str):
    t = text if text.lstrip().startswith("<think>") else "<think>" + text
    m = THINK_RE.match(t)
    if m is None:
        return t.replace("<think>", "", 1).strip(), "", True
    return m.group(1).strip(), m.group(2).strip(), False


def reply_body(text: str):
    """The scored part of a reply track: the text after its last </think> (re-think), and whether it re-thought."""
    if "<think>" in text or "</think>" in text:
        return text.split("</think>")[-1].strip(), True
    return text.strip(), False


def cmd_gen(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from turnstream.prompts import BASE
    os.makedirs(a.out, exist_ok=True)
    its = items(a.limit)
    tk = AutoTokenizer.from_pretrained(BASE, **hf_kw(BASE))
    llm = LLM(BASE, **vllm_kw(BASE), dtype="bfloat16", seed=0, gpu_memory_utilization=0.85, max_model_len=8192, enable_prefix_caching=True)
    P = [prompt0(tk, x["q"]) for x in its]
    nat = llm.generate([p + HEADER for p in P], SamplingParams(temperature=0.0, max_tokens=CAP_NATIVE))
    rows = []
    for x, p, r in zip(its, P, nat):
        think, reply, trunc = split_native(r.outputs[0].text)
        rows.append(dict(x, prompt=p, think=think, native_reply=reply, native_truncated=trunc,
                         native_tokens=len(r.outputs[0].token_ids)))
    sp = SamplingParams(temperature=0.0, max_tokens=CAP_REPLY_A)
    for arm, marker, nt in (("ii_a", True, False), ("iii_a", False, False), ("ii_a_nt", True, True), ("iii_a_nt", False, True)):
        res = llm.generate([x["prompt"] + think_track(x["think"], marker) + (NO_THINK if nt else "") for x in rows], sp)
        for x, r in zip(rows, res):
            x[f"{arm}_reply"] = r.outputs[0].text
            x[f"{arm}_tokens"] = len(r.outputs[0].token_ids)
            x[f"{arm}_finish"] = r.outputs[0].finish_reason
    tmp = os.path.join(a.out, "gen.jsonl.tmp")  # renamed when complete, so a waiting step sees only a finished gen.jsonl
    with open(tmp, "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    os.replace(tmp, os.path.join(a.out, "gen.jsonl"))
    print("gen done", len(rows), flush=True)


def cmd_gen_b(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from turnstream.prompts import BASE
    rows = [json.loads(l) for l in open(os.path.join(a.out, "gen.jsonl"))]
    tk = AutoTokenizer.from_pretrained(BASE, **hf_kw(BASE))
    model = AutoModelForCausalLM.from_pretrained(BASE, **hf_kw(BASE), dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    eos = tk.convert_tokens_to_ids("<|im_end|>")
    pad = tk.pad_token_id if tk.pad_token_id is not None else eos
    enc = lambda s: tk.encode(s, add_special_tokens=False)  # noqa: E731

    @torch.no_grad()
    def think_nll(ctx_ids, think_ids):
        ids = torch.tensor([ctx_ids + think_ids], device="cuda")
        lg = model(ids).logits[0, len(ctx_ids) - 1:-1].float()
        return float(torch.nn.functional.cross_entropy(lg, ids[0, len(ctx_ids):]).item())

    @torch.no_grad()
    def gen_restart(batch):
        """batch: (prefix ids = P + think track body, header ids, |P|). The prefix keeps normal positions; the reply
        header and the reply get positions |P| + j (per-stream counter restart). Left padding; greedy."""
        B = len(batch)
        L = max(len(p) for p, _, _ in batch)
        ids = torch.full((B, L), pad, device="cuda")
        att = torch.zeros((B, L), dtype=torch.long, device="cuda")
        pos = torch.zeros((B, L), dtype=torch.long, device="cuda")
        for i, (p, _, _) in enumerate(batch):
            ids[i, L - len(p):] = torch.tensor(p, device="cuda")
            att[i, L - len(p):] = 1
            pos[i, L - len(p):] = torch.arange(len(p), device="cuda")
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        h = batch[0][1]
        hid = torch.tensor([h] * B, device="cuda")
        hpos = torch.stack([torch.arange(n, n + len(h), device="cuda") for _, _, n in batch])
        att = torch.cat([att, torch.ones((B, len(h)), dtype=torch.long, device="cuda")], 1)
        out = model(input_ids=hid, attention_mask=att, position_ids=hpos, past_key_values=past, use_cache=True,
                    logits_to_keep=1)
        past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1)
        cur = hpos[:, -1] + 1
        gen = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device="cuda")
        for _ in range(CAP_REPLY):
            for i in range(B):
                if not done[i]:
                    gen[i].append(int(nxt[i]))
            done |= nxt == eos
            if bool(done.all()):
                break
            att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device="cuda")], 1)
            out = model(input_ids=nxt[:, None], attention_mask=att, position_ids=cur[:, None], past_key_values=past,
                        use_cache=True)
            past, nxt, cur = out.past_key_values, out.logits[:, -1].argmax(-1), cur + 1
        return gen

    header = enc(HEADER)
    for arm, marker in (("ii_b", True), ("iii_b", False)):
        if arm not in a.arms:
            continue
        work = []
        for k, x in enumerate(rows):
            body = think_track(x["think"], marker)[: -len(HEADER)]
            work.append((k, enc(x["prompt"]) + enc(body), len(enc(x["prompt"]))))
        work.sort(key=lambda w: len(w[1]))
        for s in range(0, len(work), a.batch):
            chunk = work[s:s + a.batch]
            res = gen_restart([(p, header, n) for _, p, n in chunk])
            for (k, _, _), g in zip(chunk, res):
                hit = bool(g) and g[-1] == eos
                rows[k][f"{arm}_reply"] = tk.decode([t for t in g if t != eos])
                rows[k][f"{arm}_tokens"] = len(g)
                rows[k][f"{arm}_finish"] = "stop" if hit else "length"
            print(arm, s + len(chunk), "/", len(work), flush=True)
    for x in rows if "nll" in a.arms else []:  # NLL of (i)'s think under each framing (scheme a positions)
        th = enc(x["think"])
        if not th:
            continue
        x["nll_i"] = think_nll(enc(x["prompt"] + HEADER + "<think>\n"), th)  # (i) and (ii): the same context
        x["nll_iii"] = think_nll(enc(x["prompt"] + HEADER), th)
    keep = [k for k in rows[0] if any(k.startswith(arm + "_") for arm in a.arms if arm != "nll")] + \
        (["nll_i", "nll_iii"] if "nll" in a.arms else [])
    with open(os.path.join(a.out, f"gen_b_{'_'.join(a.arms)}.jsonl"), "w") as f:
        for x in rows:
            f.write(json.dumps({"id": x["id"], **{k: x[k] for k in keep if k in x}}) + "\n")
    print("gen_b done", flush=True)


def cmd_score(a):
    import glob
    rows = [json.loads(l) for l in open(os.path.join(a.out, "gen.jsonl"))]
    byid = {x["id"]: x for x in rows}
    for f in sorted(glob.glob(os.path.join(a.out, "gen_b_*.jsonl"))):  # merge the scheme (b) arms and the NLL
        for l in open(f):
            y = json.loads(l)
            byid[y["id"]].update(y)
    arms = ["i"] + [k[:-6] for k in rows[0] if k.endswith("_reply") and k != "native_reply"]
    try:
        import math_verify  # noqa: F401  (math_ok imports it lazily; the vllm venv lacks it)

        from turnstream.eval.answers import last_payload, math_ok
        from turnstream.episodes import same_answer, stream_answer
        have_math = True
    except ImportError:
        have_math = False
    try:
        from lm_eval.tasks.ifeval.utils import process_results

        from turnstream.eval.stream_ifeval import load_docs
        docs = load_docs()
        have_if = True
    except ImportError:
        have_if = False

    def answer(st, text):
        if st == "math500":
            return last_payload(text)
        return stream_answer([text], "gsm8k")

    def same(st, x, y):
        return bool(math_ok(x, y)) if st == "math500" else bool(same_answer(x, y, "gsm8k"))

    def correct(x, st, text):
        if st == "math500":
            return bool(math_ok(last_payload(text), x["gold"]))
        if st == "gsm8k":
            return bool(same_answer(stream_answer([text], "gsm8k"), x["gold"], "gsm8k"))
        return bool(process_results(docs[x["doc_idx"]], [text])["prompt_level_strict_acc"])

    res = {}
    sets = [(st, sub) for st in ("math500", "gsm8k", "ifeval1") for sub in ("all", "native_finished")]
    for st, sub in sets:
        if (st == "ifeval1" and not have_if) or (st != "ifeval1" and not have_math):
            continue
        xs = [x for x in rows if x["set"] == st and (sub == "all" or (not x["native_truncated"] and x["native_tokens"] < CAP_NATIVE))]
        st0, st = st, f"{st}/{sub}"
        res[st] = {}
        for arm in arms:
            acc = agree = dis = re_th = 0
            toks = []
            for x in xs:
                if arm == "i":
                    body, rt = x["native_reply"], False
                else:
                    body, rt = reply_body(x[f"{arm}_reply"])
                acc += correct(x, st0, body)
                re_th += rt
                toks.append(x["native_tokens"] if arm == "i" else x[f"{arm}_tokens"])
                if st0 != "ifeval1":
                    ans, ref = answer(st0, body), answer(st0, x["native_reply"])
                    th = answer(st0, x["think"])
                    agree += bool(ans is not None and ref is not None and same(st0, ans, ref))
                    dis += bool(th is not None and not (ans is not None and same(st0, ans, th)))
            n = len(xs)
            r = dict(n=n, acc=round(100 * acc / n, 1), re_think=round(100 * re_th / n, 1),
                     tokens_median=sorted(toks)[n // 2])
            if st0 != "ifeval1":
                r.update(agree_with_i=round(100 * agree / n, 1), reply_differs_from_think=round(100 * dis / n, 1))
            res[st][arm] = r
        nll = [x for x in xs if "nll_i" in x]
        if nll:
            res[st]["think_nll"] = dict(i_and_ii=round(sum(x["nll_i"] for x in nll) / len(nll), 4),
                                        iii=round(sum(x["nll_iii"] for x in nll) / len(nll), 4))
        res[st]["native_truncated"] = round(100 * sum(x["native_truncated"] for x in xs) / len(xs), 1)
    name = "score_math.json" if have_math and not have_if else "score_ifeval.json" if have_if and not have_math else "score.json"
    json.dump(res, open(os.path.join(a.out, name), "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "gen_b", "score"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", nargs="+", default=["ii_b", "iii_b", "nll"], help="gen_b: ii_b, iii_b, nll")
    a = ap.parse_args()
    {"gen": cmd_gen, "gen_b": cmd_gen_b, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
