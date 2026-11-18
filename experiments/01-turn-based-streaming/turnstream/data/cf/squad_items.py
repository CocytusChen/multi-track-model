"""SQuAD evaluation items and counterfactual pairs (docs/method.md).

Items come from SQuAD v1.1 validation, excluding the questions that also occur in the SQuAD training data released
with Multi-Stream LLMs (Su et al., 2026). That data is not part of this release; the ids of the dropped validation
questions ship as the manifest data/squad_hotpotqa/manifests/squad_dev_dropped_ids.json.
The user text follows the training format: "<question> based on the provided context below.\n\nContext:\n" + one
context sentence per line. oracle_line = the line holding the answer span (the answer is determined once it and
the question have arrived).

Counterfactual pairs (span substitution): when the answer sentence is in the second half of the context and the
answer is a number or a capitalised name, the answer span (every occurrence) is replaced by a same-type span from
elsewhere in the same context; gold' = the replacement. Both members share the input up to the answer sentence
(t_c = its first token).

Usage: python -m turnstream.data.cf.squad_items --out items.jsonl [--dropped MANIFEST] [--n 500 --pairs 300]
"""

from __future__ import annotations

import argparse
import json
import random
import re

from turnstream.paths import manifest

NUM = re.compile(r"^(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
NAME = re.compile(r"^[A-Z][\w'-]*(?:\s+(?:of\s+|de\s+|the\s+)?[A-Z][\w'-]*)*$")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(ctx: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(ctx.strip()) if s.strip()]


def kind(span: str) -> str | None:
    s = span.strip()
    if NUM.match(s):
        return "num"
    if NAME.match(s) and len(s) > 2:
        return "name"
    return None


def candidates(ctx: str, k: str, avoid: str, question: str) -> list[str]:
    if k == "num":
        c = re.findall(r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w])", ctx)
        c = [x for x in c if len(x) == len(avoid)]  # same digit count (years -> years)
    else:
        # capitalised names not at a sentence start, with the same number of words, not in the question
        c = [m.group() for m in re.finditer(r"(?<=[a-z,;] )[A-Z][a-z][\w'-]*(?:\s+[A-Z][\w'-]*)*", ctx)]
        c = [x for x in c if len(x.split()) == len(avoid.split()) and x.lower() not in question.lower()]
    return sorted({x for x in c if x != avoid and avoid not in x and x not in avoid})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dropped", default=None,
                    help="JSON manifest {\"ids\": [...]} of validation ids to leave out (default: the shipped manifest)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from datasets import load_dataset
    dropped = set(json.load(open(args.dropped or manifest("squad_hotpotqa", "squad_dev_dropped_ids.json")))["ids"])
    ds = load_dataset("rajpurkar/squad")["validation"]
    idx = list(range(len(ds)))
    rng = random.Random(args.seed)
    rng.shuffle(idx)
    items, pairs = [], []
    seen_ctx = set()
    for i in idx:
        ex = ds[i]
        q = ex["question"].strip()
        if ex["id"] in dropped:
            continue
        sents = split_sentences(ex["context"])
        a_text, a_start = ex["answers"]["text"][0], ex["answers"]["answer_start"][0]
        pos, line = 0, None
        for j, s in enumerate(sents):
            p = ex["context"].find(s, pos)
            if p <= a_start < p + len(s) + 1:
                line = j
                break
            pos = max(pos, p)
        if line is None or a_text not in sents[line]:
            continue
        user = f"{q} based on the provided context below.\n\nContext:\n" + "\n".join(sents)
        item = dict(id=ex["id"], question=q, sentences=sents, user_text=user, gold=ex["answers"]["text"],
                    oracle_line=line, n_lines=len(sents))
        if len(items) < args.n:
            items.append(item)
        k = kind(a_text)
        n_num = sum(p["kind"] == "num" for p in pairs)
        quota = args.pairs if k == "num" else args.pairs // 3  # numbers first; names are noisier
        if (n_num if k == "num" else len(pairs) - n_num) < quota and k and line >= len(sents) / 2 and ex["context"] not in seen_ctx:
            c = candidates(ex["context"], k, a_text, q)
            if c:
                rep = rng.choice(c)
                cf_sents = [s.replace(a_text, rep) if j >= line else s for j, s in enumerate(sents)]
                if all(a_text not in s for s in cf_sents[line:]):
                    cf_user = f"{q} based on the provided context below.\n\nContext:\n" + "\n".join(cf_sents)
                    pairs.append(dict(id=ex["id"], kind=k, orig=dict(item), cf=dict(item, sentences=cf_sents,
                                      user_text=cf_user, gold=[rep]), span=a_text, repl=rep, t_c_line=line))
                    seen_ctx.add(ex["context"])
        if len(items) >= args.n and sum(p["kind"] == "num" for p in pairs) >= args.pairs:
            break
    with open(args.out, "w") as f:
        for it in items:
            f.write(json.dumps(dict(type="item", **it)) + "\n")
        for p in pairs:
            f.write(json.dumps(dict(type="pair", **p)) + "\n")
    print(f"{len(items)} items, {len(pairs)} pairs ({sum(p['kind'] == 'num' for p in pairs)} num)")


if __name__ == "__main__":
    main()
