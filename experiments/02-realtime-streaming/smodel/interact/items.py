"""T8 / R4 step 1: operator items from GSM8K train (and the held-out O-null test set from GSM8K test).

Every train item gets its question split into sentences (input segments; joined by "\\n" as in openmath, or by
" " as a paragraph, 50/50). Operators:
  o1_mid   correction "…N'…N…" inserted as its own segment after sentence k (sN <= k < last sentence); input continues
  o1_endq  correction appended as the last segment (end of question)
  o3       correction during the answer: the model has solved the original problem up to a cut in its output
           (after the last sentence line, after the conclusion intro, the summary, the check, or after the final
           answer = committed); the correction arrives while the cut line is being written
  null_*   the same three positions with an interjection that changes nothing (gold stays the original)
Corrections use build_o1 (unique number N in question and annotations, N' re-executed through the calculator
annotations -> exact gold_new). Every candidate yields one O1 trace (mid if possible, 60%) and one O3 trace;
O-null traces are 20% of all event traces, from items without a substitution first.

Train templates exclude the T7 phrasing ("Sorry, I meant N' instead of N."); the O-null test uses held-out
interjection templates.

Usage: python -m smodel.interact.items --out $RTSTREAM_ROOT/data/r4/items.jsonl \
          --null_test_out $RTSTREAM_ROOT/data/t7/null_items.jsonl --t7_items $RTSTREAM_ROOT/data/t7/o1_items.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re

from analysis.interaction.build_o1 import NUM, build, split_sentences

CORR_TRAIN = [
    "Sorry, I meant {N2}, not {N}.",
    "Correction: it should be {N2}, not {N}.",
    "Oops, that {N} should be {N2}.",
    "Wait, I made a mistake: replace {N} with {N2}.",
    "Actually, make that {N2} instead of {N}.",
    "Let me correct that: {N2}, not {N}.",
    "Sorry, typo: {N} should read {N2}.",
    "Please change {N} to {N2}.",
]
NULL_TRAIN = [
    "No rush, take your time.",
    "Just to confirm, the {N} is correct.",
    "Take your time with this one.",
    "To be clear, it really is {N}.",
    "Thanks, keep going.",
    "Yes, {N} is right.",
]
NULL_TEST = [
    "No hurry at all.",
    "Just double-checking: it's {N}, as written.",
    "Okay, go on.",
]
O3_CUTS = [("last_sentence", 0.25), ("intro", 0.1), ("summary", 0.2), ("check", 0.2), ("final", 0.25)]
NULL_POS = [("mid", 0.35), ("endq", 0.25), ("o3", 0.4)]


def pick(rng: random.Random, weighted):
    r, c = rng.random(), 0.0
    for v, w in weighted:
        c += w
        if r < c:
            return v
    return weighted[-1][0]


def unique_number(q: str, rng: random.Random) -> str | None:
    cnt = collections.Counter(m.group(0) for m in NUM.finditer(q))
    once = [n for n, c in cnt.items() if c == 1]
    return rng.choice(sorted(once)) if once else None


def n_sentence(sents: list[str], n: str) -> int | None:
    for i, s in enumerate(sents):
        if re.search(rf"(?<![\d.,$]){re.escape(n)}(?![\d.,]\d)", s):
            return i
    return None


def null_test_item(item_id, question, gold, rng):
    """Apply the held-out O-null item rules and retain the original gold."""
    sents = split_sentences(question)
    if len(sents) < 3:
        return None, "fewer_than_three_sentences"
    n = unique_number(question, rng)
    tpl = rng.choice(NULL_TEST)
    if "{N}" in tpl and n is None:
        return None, "no_unique_number_for_template"
    sN = n_sentence(sents, n) if n else 0
    mid_after = min(max(sN or 0, 0) + 1, len(sents) - 2)
    return dict(id=item_id, question=question, question_corrected=question, gold_orig=gold, gold_new=gold,
                event=tpl.format(N=n), N=n, N2=n, new_only=[], mid_after=mid_after, null=True), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--null_test_out", required=True)
    ap.add_argument("--t7_items", required=True)
    ap.add_argument("--null_frac", type=float, default=0.2)
    ap.add_argument("--n_null_test", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")
    rng = random.Random(a.seed)
    st = collections.Counter()
    out, plain = [], []
    for i, ex in enumerate(ds["train"]):
        sents = split_sentences(ex["question"])
        gold = ex["answer"].split("####")[-1].strip().replace(",", "")
        base = dict(id=f"gsm8k_train/{i}", gsm8k_idx=i, sentences=sents, sep=rng.choice(["\n", " "]), gold_orig=gold)
        if len(sents) < 2:
            st["lt2_sentences"] += 1
            continue
        c = build(ex)
        if c is None or c["n_sentence_idx"] is None:
            plain.append(base)
            continue
        st["candidates"] += 1
        sN, ns = c["n_sentence_idx"], len(sents)
        if ns != c["n_sentences"]:
            plain.append(base)
            st["sentence_mismatch"] += 1
            continue
        common = dict(base, N=c["N"], N2=c["N2"], gold_new=c["gold_new"], n_sentence_idx=sN)
        mid_ok = sN < ns - 1
        if mid_ok and rng.random() < 0.6:
            k = rng.randrange(sN, ns - 1)
            out.append(dict(common, op="o1_mid", k=k, event=rng.choice(CORR_TRAIN).format(N=c["N"], N2=c["N2"])))
        else:
            out.append(dict(common, op="o1_endq", k=ns - 1, event=rng.choice(CORR_TRAIN).format(N=c["N"], N2=c["N2"])))
        out.append(dict(common, op="o3", cut=pick(rng, O3_CUTS), event=rng.choice(CORR_TRAIN).format(N=c["N"], N2=c["N2"])))
    n_null = round(a.null_frac / (1 - a.null_frac) * len(out))
    rng.shuffle(plain)
    for b in plain[:n_null]:
        q = " ".join(b["sentences"])
        tpl = rng.choice(NULL_TRAIN)
        n = unique_number(q, rng)
        if "{N}" in tpl and n is None:
            tpl = NULL_TRAIN[0]
        pos = pick(rng, NULL_POS)
        ns = len(b["sentences"])
        sN = n_sentence(b["sentences"], n) if n else 0
        d = dict(b, gold_new=b["gold_orig"], event=tpl.format(N=n), null=True)
        if pos == "mid":
            d.update(op="null_mid", k=rng.randrange(min(sN or 0, ns - 2), ns - 1))
        elif pos == "endq":
            d.update(op="null_endq", k=ns - 1)
        else:
            d.update(op="null_o3", cut=pick(rng, O3_CUTS))
        out.append(d)
    rng.shuffle(out)
    with open(a.out, "w") as f:
        for d in out:
            f.write(json.dumps(d) + "\n")
    st.update(collections.Counter(d["op"] for d in out))
    st["o3_cuts"] = dict(collections.Counter(d["cut"] for d in out if "cut" in d))
    st["written"] = len(out)
    print(json.dumps(st))

    # held-out O-null test (GSM8K test, not in the T7 set), in the T7 item format
    t7 = {json.loads(l)["id"] for l in open(a.t7_items)}
    rt = random.Random(a.seed + 1)
    test = []
    idx = [i for i in range(len(ds["test"])) if i not in t7]
    rt.shuffle(idx)
    for i in idx:
        ex = ds["test"][i]
        gold = ex["answer"].split("####")[-1].strip().replace(",", "")
        item, _ = null_test_item(i, ex["question"], gold, rt)
        if item is None:
            continue
        test.append(item)
        if len(test) >= a.n_null_test:
            break
    with open(a.null_test_out, "w") as f:
        for d in sorted(test, key=lambda r: r["id"]):
            f.write(json.dumps(d) + "\n")
    print(json.dumps(dict(null_test=len(test), templates=dict(collections.Counter(
        next(t for t in NULL_TEST if t.split("{")[0] in d["event"]) for d in test)))))


if __name__ == "__main__":
    main()
