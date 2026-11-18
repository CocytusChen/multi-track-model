"""Counterfactual groups for GSM8K (docs/method.md): programmatic perturb branches.

A group = (item, split p): the shared prefix is the first p sentences of the question, the branches are alternative
continuations of the remaining sentences. This module builds the `real` branch and the `perturb` branches:
one number literal in the continuation (unique in the question and used by the calculator annotations) is replaced
by a nearby value and the annotation chain is re-executed (turnstream.data.gsm8k_ops.rerun) for the branch's
chain gold. A branch whose chain gold equals the real gold is a same-answer branch (kept: the brief requires them).
`q` branches (base-model continuations) and a_tgt (frozen base model's full-input answer) are added by
turnstream.data.cf.fill (vLLM).

Splits: every sentence boundary p (1 <= p < K) whose continuation holds at least one chain literal or the question
sentence (the last one). Per group at most MAX_LIT literals x MAX_SUB substitutions.

Usage: python -m turnstream.data.cf.gsm8k_groups --split test --out $TURNSTREAM_ROOT/data/cf/gsm8k_test/groups_perturb.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re

from turnstream.data.gsm8k_ops import ANN, COMMON, NUM, fmt, rerun, split_sentences

MAX_LIT, MAX_SUB = 2, 2
SUBS = (lambda n: n + 1, lambda n: n + 2, lambda n: n - 1, lambda n: 2 * n, lambda n: n + 3, lambda n: n - 2,
        lambda n: n * 3 // 2, lambda n: n // 2)


def segments(q: str) -> tuple[list[str], list[int]]:
    """Sentences and their start offsets in q."""
    sents, starts, pos = split_sentences(q), [], 0
    for s in sents:
        j = q.find(s, pos)
        starts.append(j)
        pos = j + len(s)
    return sents, starts


def chain_literals(q: str, a: str) -> list[tuple[int, int, int]]:
    """(start, end, value) of plain-integer literals that occur once in q and appear in the annotation expressions."""
    toks = list(NUM.finditer(q))
    counts = collections.Counter(m.group(0) for m in toks)
    ann = {float(x) for e, _ in ANN.findall(a) for x in re.findall(r"\d+(?:\.\d+)?", e)}
    return [(m.start(), m.end(), int(m.group(0))) for m in toks
            if counts[m.group(0)] == 1 and float(m.group(0)) in ann and int(m.group(0)) >= 1]


def perturbations(q: str, a: str, gold: float, lit: tuple[int, int, int], rng: random.Random) -> list[dict]:
    s, e, n = lit
    present = set(m.group(0) for m in NUM.finditer(q))
    cands = []
    for f in SUBS:
        n2 = f(n)
        if n2 < 1 or n2 == n or str(n2) in present or (n in COMMON and n2 != n):
            continue  # unit-like constants (12 months, 60 minutes, ...) are not perturbed
        r = rerun(a, {float(n): float(n2)})
        if r is None:
            continue
        m, used = r
        if not used:
            continue
        g2 = m.get(gold, gold)
        if g2 < 0 or abs(g2 - round(g2)) > 1e-9:
            continue
        cands.append(dict(N=n, N2=n2, question=q[:s] + str(n2) + q[e:], gold_chain=fmt(g2),
                          same_answer_chain=abs(g2 - gold) < 1e-9))
    rng.shuffle(cands)
    # prefer one answer-changing and one same-answer substitution when both exist
    out = [c for c in cands if not c["same_answer_chain"]][:1] + [c for c in cands if c["same_answer_chain"]][:1]
    out += [c for c in cands if c not in out]
    return out[:MAX_SUB]


def groups_for(idx: int, q: str, a: str, rng: random.Random) -> list[dict]:
    final = a.split("####")[-1].strip().replace(",", "")
    try:
        gold = float(final)
    except ValueError:
        return []
    sents, starts = segments(q)
    K = len(sents)
    lits = chain_literals(q, a)
    out = []
    for p in range(1, K):
        cut = starts[p]
        later = [l for l in lits if l[0] >= cut]
        if not later and p != K - 1:
            continue
        branches = [dict(src="real", cont=q[cut:], question=q, gold_chain=fmt(gold), same_answer_chain=True)]
        for lit in rng.sample(later, min(MAX_LIT, len(later))):
            for c in perturbations(q, a, gold, lit, rng):
                branches.append(dict(src="perturb", cont=c["question"][cut:], **c))
        out.append(dict(id=f"gsm8k/{idx}/p{p}", gsm8k_idx=idx, p=p, K=K, prefix=q[:cut], segments=sents,
                        gold=fmt(gold), n_later_literals=len(later), branches=branches))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")[a.split]
    rng = random.Random(a.seed)
    st = collections.Counter()
    with open(a.out, "w") as f:
        for i, ex in enumerate(ds):
            gs = groups_for(i, ex["question"], ex["answer"], rng)
            st["items"] += 1
            st["items_with_groups"] += bool(gs)
            for g in gs:
                pb = [b for b in g["branches"] if b["src"] == "perturb"]
                st["groups"] += 1
                st["groups_with_perturb"] += bool(pb)
                st["perturb_branches"] += len(pb)
                st["perturb_same_answer"] += sum(b["same_answer_chain"] for b in pb)
                f.write(json.dumps(g) + "\n")
    st["perturb_same_answer_share"] = round(st["perturb_same_answer"] / max(1, st["perturb_branches"]), 3)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
