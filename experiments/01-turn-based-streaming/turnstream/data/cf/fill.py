"""Fill counterfactual groups with base-model q branches and a_tgt (docs/method.md). vLLM venv.

q      For each group, k raw-text continuations of the question prefix from the frozen base model (Qwen3-1.7B) as
       the prior Q over the rest of the question. Few-shot document of FEWSHOT GSM8K train problems, then
       "Problem: <prefix>"; sampled at T 1.0, top-p 0.95, stop at the end of the line. Kept if the continuation ends
       a question sentence ("?") and its length is within [0.5, 2] x the real continuation's (words); duplicates of
       each other or of the real continuation are dropped (the real branch is already in the group).
SQuAD groups (task "squad", turnstream.data.cf.squad_groups): q continues the passage (the context sentences so far, one per
       line) for at most as many lines as the real continuation (lines of >= 5 words); tgt prompts with the full user
       text and extracts the answer as turnstream.episodes.stream_answer(task="squad").
tgt    a_tgt for every branch question (event branches: `clean_question`, the question with the corrected value and
       no correction sentence, when present): the base model on the full branch input (GSM8K: the problem plus an
       answer-format request, turnstream.prompts.gsm8k_user), non-thinking greedy (a_tgt) and thinking mode
       (a_tgt_think; Qwen3 thinking defaults T 0.6, top-p 0.95, top-k 20, one sample, seed 0). Answers by the last
       answer statement (turnstream.eval.answers.last_payload).
       --a_tgt_from SHIPPED.jsonl: take the precomputed a_tgt fields (a_tgt, trunc, n_tok and, if present, the
       thinking-mode fields) of every branch question found in the shipped CF groups; only the questions not found
       there are generated. The shipped values were computed with a differently worded answer-format request, so
       regenerated values can differ; this keeps the released round reproducible without regenerating a_tgt.

Usage (vLLM venv):
  python -m turnstream.data.cf.fill q   --groups G.jsonl --out G_q.jsonl [--k 8]
  python -m turnstream.data.cf.fill tgt --groups G_q.jsonl --out groups.jsonl [--no_think] [--a_tgt_from SHIPPED.jsonl]
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re

from turnstream.paths import revision
from turnstream.prompts import BASE, SYSTEM_PROMPT, gsm8k_user

FEWSHOT = 4


def fewshot_doc(seed: int = 0) -> str:
    from datasets import load_dataset
    tr = load_dataset("openai/gsm8k", "main")["train"]
    rng = random.Random(seed)
    qs = [tr[i]["question"].replace("\n", " ") for i in rng.sample(range(len(tr)), FEWSHOT)]
    return "".join(f"Problem: {q}\n\n" for q in qs)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def cmd_q(a):
    from vllm import LLM, SamplingParams
    groups = [json.loads(l) for l in open(a.groups)]
    squad = groups and groups[0].get("task") == "squad"
    rev = revision(a.model)
    llm = LLM(a.model, revision=rev, tokenizer_revision=rev, dtype="bfloat16", seed=a.seed,
              gpu_memory_utilization=a.gpu_mem, max_model_len=4096, enable_prefix_caching=True)
    if squad:  # continue the passage (context sentences so far, one per line) for as many lines as the real one
        texts = ["\n".join(g["segments"][1:g["p"]]) + "\n" for g in groups]
        sp = SamplingParams(n=a.k, temperature=1.0, top_p=0.95, max_tokens=320, seed=a.seed)
        return cmd_q_squad(a, groups, llm.generate(texts, sp))
    doc = fewshot_doc(a.seed)
    texts = [doc + "Problem: " + g["prefix"].rstrip() + " " for g in groups]
    sp = SamplingParams(n=a.k, temperature=1.0, top_p=0.95, max_tokens=160, stop=["\n"], seed=a.seed)
    res = llm.generate(texts, sp)
    st = collections.Counter()
    with open(a.out, "w") as f:
        for g, r in zip(groups, res):
            real = next(b for b in g["branches"] if b["src"] == "real")
            nw = len(real["cont"].split())
            seen = {norm(real["cont"])}
            for c in r.outputs:
                cont = c.text.strip()
                st["sampled"] += 1
                if not cont.endswith("?"):
                    st["drop_no_question"] += 1
                    continue
                if not 0.5 * nw <= len(cont.split()) <= 2 * nw:
                    st["drop_length"] += 1
                    continue
                if norm(cont) in seen:
                    st["drop_duplicate"] += 1
                    continue
                seen.add(norm(cont))
                g["branches"].append(dict(src="q", cont=cont, question=g["prefix"] + cont))
                st["kept"] += 1
            f.write(json.dumps(g) + "\n")
    print(json.dumps(st))


def cmd_q_squad(a, groups, res):
    st = collections.Counter()
    with open(a.out, "w") as f:
        for g, r in zip(groups, res):
            real = next(b for b in g["branches"] if b["src"] == "real")
            n_real = len(g["segments"]) - g["p"]
            seen = {norm(real["cont"])}
            for c in r.outputs:
                lines = [l.strip() for l in c.text.split("\n") if len(l.split()) >= 5][:n_real]
                st["sampled"] += 1
                if not lines:
                    st["drop_empty"] += 1
                    continue
                cont = " ".join(lines)
                if norm(cont) in seen:
                    st["drop_duplicate"] += 1
                    continue
                seen.add(norm(cont))
                head = g["segments"][0] + "\n" + "\n".join(g["segments"][1:g["p"]] + lines)
                g["branches"].append(dict(src="q", cont=cont, question=head))
                st["kept"] += 1
            f.write(json.dumps(g) + "\n")
    print(json.dumps(st))


TGT_FIELDS = ("a_tgt", "trunc", "n_tok")
TGT_FIELDS_THINK = ("a_tgt_think", "trunc_think", "n_tok_think")


def qkey(b: dict) -> str:
    return b.get("clean_question") or b["question"]  # events: the clean equivalent input


def shipped_targets(path: str, think: bool) -> dict:
    """question -> the precomputed a_tgt fields of the shipped CF groups (every field of the requested modes)."""
    fields = TGT_FIELDS + (TGT_FIELDS_THINK if think else ())
    out = {}
    for l in open(path):
        for b in json.loads(l)["branches"]:
            if all(k in b for k in fields):
                out[qkey(b)] = {k: b[k] for k in fields}
    return out


def cmd_tgt(a):
    from turnstream.eval.answers import last_payload
    from turnstream.episodes import stream_answer
    groups = [json.loads(l) for l in open(a.groups)]
    qs = sorted({qkey(b) for g in groups for b in g["branches"]})
    out = shipped_targets(a.a_tgt_from, not a.no_think) if a.a_tgt_from else {}
    out = {q: out[q] for q in qs if q in out}
    todo = [q for q in qs if q not in out]
    print(json.dumps(dict(questions=len(qs), from_shipped=len(out), to_generate=len(todo))), flush=True)
    squad = groups and groups[0].get("task") == "squad"
    if todo:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        rev = revision(a.model)
        tok = AutoTokenizer.from_pretrained(a.model, revision=rev)

        def chat(q, think):  # squad: the branch text is the full user text already (question header + context)
            return tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                            {"role": "user", "content": q if squad else gsm8k_user(q)}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=think)
        llm = LLM(a.model, revision=rev, tokenizer_revision=rev, dtype="bfloat16", seed=0,
                  gpu_memory_utilization=a.gpu_mem, max_model_len=10240, enable_prefix_caching=True)
        modes = [(False, SamplingParams(n=1, temperature=0.0, max_tokens=2048))]
        if not a.no_think:
            modes.append((True, SamplingParams(n=1, temperature=0.6, top_p=0.95, top_k=20, max_tokens=8192, seed=0)))
        for think, sp in modes:
            res = llm.generate([chat(q, think) for q in todo], sp)
            for q, r in zip(todo, res):
                c = r.outputs[0]
                text = c.text.split("</think>")[-1] if think else c.text
                ans = stream_answer([text], "squad") if squad else last_payload(text)
                out.setdefault(q, {})["a_tgt_think" if think else "a_tgt"] = ans
                out[q]["trunc_think" if think else "trunc"] = c.finish_reason == "length"
                out[q]["n_tok_think" if think else "n_tok"] = len(c.token_ids)
    with open(a.out, "w") as f:
        for g in groups:
            for b in g["branches"]:
                b.update(out[qkey(b)])
            f.write(json.dumps(g) + "\n")
    print(json.dumps(dict(groups=len(groups), questions=len(qs))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["q", "tgt"])
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_think", action="store_true", help="tgt: skip the thinking-mode answer (training groups)")
    ap.add_argument("--a_tgt_from", default=None,
                    help="tgt: shipped CF groups whose precomputed a_tgt fields are reused (by branch question)")
    ap.add_argument("--gpu_mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    a = ap.parse_args()
    (cmd_q if a.cmd == "q" else cmd_tgt)(a)


if __name__ == "__main__":
    main()
