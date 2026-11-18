"""Counterfactual groups at the T7 events (GSM8K test O1 items; docs/method.md).

For each O1 item two split points: endq (the prefix is the whole question; the event follows it) and mid (the prefix
ends after sentence mid_after, the T7 mid position of docs/data.md; the event and the rest of the question follow).
Branches (continuations of the shared prefix):
  real     the T7 correction "Sorry, I meant N2 instead of N." (gold_new)
  perturb  up to 2 alternative corrections N -> N'' (same wording), gold re-executed through the annotation chain
  null     a held-out O-null interjection about N that changes nothing (gold_orig; template from null_items)
  none     no event: the question ends (gold_orig); in layout E an "[end of input]" round
Same schema as turnstream.data.cf.gsm8k_groups. a_tgt: the base model on the equivalent clean input
(`clean_question`: the corrected question without the correction sentence; null / none: the original question),
added by turnstream.data.cf.fill tgt.

Usage: python -m turnstream.data.cf.t7_groups --out $TURNSTREAM_ROOT/data/cf/t7/groups_events.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re

from turnstream.data.gsm8k_ops import fmt, rerun, split_sentences
from turnstream.data.cf.event_groups import substitute
from turnstream.paths import ROOT

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)


def null_templates(path: str) -> list[str]:
    out = []
    for l in open(path):
        d = json.loads(l)
        if not d.get("event"):
            continue
        ev = d["event"].replace(d["N"], "{N}") if d.get("N") and d["N"] in d["event"] else d["event"]
        if "{" in ev.replace("{N}", "") or "}" in ev.replace("{N}", ""):
            continue  # a literal brace would break str.format
        out.append(ev)
    return sorted(set(out))


def alt_corrections(it: dict, annotated: str, k: int, rng: random.Random) -> list[dict]:
    n, n2 = int(it["N"]), int(it["N2"])
    gold = float(it["gold_orig"])
    present = set(re.findall(r"\d+", it["question"]))
    out = []
    for c in (n + 1, n + 2, n - 1, n + 3, n - 2, 2 * n, n * 3 // 2):
        if c < 1 or c in (n, n2) or str(c) in present:
            continue
        r = rerun(annotated, {float(n): float(c)})
        if r is None or not r[1]:
            continue
        g2 = r[0].get(gold, gold)
        if g2 < 0 or abs(g2 - round(g2)) > 1e-9:
            continue
        out.append(dict(N3=c, gold=fmt(g2)))
    rng.shuffle(out)
    return out[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=f"{S}/data/t7/o1_items.jsonl")
    ap.add_argument("--null_items", default=f"{S}/data/t7/null_items.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from datasets import load_dataset
    test = load_dataset("openai/gsm8k", "main")["test"]
    rng = random.Random(a.seed)
    tmpl = null_templates(a.null_items)
    n_g = 0
    with open(a.out, "w") as f:
        for l in open(a.items):
            it = json.loads(l)
            q = it["question"].strip()
            sents = split_sentences(q)
            K = len(sents)
            ann = test[it["id"]]["answer"]
            alts = alt_corrections(it, ann, 2, rng)
            null_ev = rng.choice(tmpl).format(N=it["N"])
            for pos, p in (("endq", K), ("mid", it["mid_after"] + 1)):
                if pos == "mid" and p >= K:
                    continue
                rest = sents[p:]

                def br(src, event, gold, clean, **kw):
                    cont = " ".join(([event] if event else []) + rest)
                    full = " ".join(sents[:p] + ([event] if event else []) + rest)
                    return dict(src=src, cont=cont, question=full, clean_question=clean, gold_chain=gold, event=event,
                                **kw)
                branches = [br("real", f"Sorry, I meant {it['N2']} instead of {it['N']}.", it["gold_new"],
                               it["question_corrected"].strip())]
                for x in alts:
                    c2 = substitute(q, it["N"], x["N3"])
                    if c2 is not None:
                        branches.append(br("perturb", f"Sorry, I meant {x['N3']} instead of {it['N']}.", x["gold"], c2,
                                           N3=x["N3"]))
                branches.append(br("null", null_ev, it["gold_orig"], q))
                branches.append(br("none", None, it["gold_orig"], q))
                for b in branches:
                    b["same_answer_chain"] = b["gold_chain"] == it["gold_new"]
                f.write(json.dumps(dict(id=f"t7/{it['id']}/{pos}", gsm8k_idx=it["id"], pos=pos, p=p, K=K,
                                        prefix=" ".join(sents[:p]) + " ", segments=sents, gold=it["gold_new"],
                                        N=it["N"], N2=it["N2"], branches=branches)) + "\n")
                n_g += 1
    print(json.dumps(dict(groups=n_g, null_templates=len(tmpl))))


if __name__ == "__main__":
    main()
