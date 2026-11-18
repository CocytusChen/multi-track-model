"""Counterfactual groups for SQuAD-style QA (docs/method.md), from the span-substitution pairs of
turnstream.data.cf.squad_items (SQuAD v1.1 validation).

Rounds: the question header ("<question> Answer with the shortest span ... based on the provided context below.
\\n\\nContext:") then one context
sentence per round, so segments = [header] + sentences and the split p = 1 + oracle_line (before the answer
sentence). Branches:
  real        the original context from the answer sentence on (gold = SQuAD answers)
  perturb     the pair's counterfactual: the answer span replaced by a same-type span (gold' = the replacement)
  irrelevant  the answer sentence dropped (the rest follows): unanswerable, excluded from accuracy, kept for
              the commitment metrics
  q           base-model continuations of the passage (turnstream.data.cf.fill q --task squad)
a_tgt: turnstream.data.cf.fill tgt --task squad (base model on the full user text).

Usage: python -m turnstream.data.cf.squad_groups --out $TURNSTREAM_ROOT/data/cf/squad/groups_perturb.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from turnstream.paths import ROOT

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
HEADER = ("{q} Answer with the shortest span from the context, in the form \"The answer is X.\", based on the provided "
          "context below.\n\nContext:")  # short answers: free-form sentences cannot be compared across branches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=f"{S}/data/eval/squad_items.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = 0
    with open(a.out, "w") as f:
        for l in open(a.items):
            d = json.loads(l)
            if d["type"] != "pair":
                continue
            o, c = d["orig"], d["cf"]
            k = o["oracle_line"]
            if k < 1 or len(o["sentences"]) != len(c["sentences"]):
                continue
            segs = [HEADER.format(q=o["question"])] + o["sentences"]
            p = 1 + k

            def br(src, sents, gold):
                cont = " ".join(sents)
                return dict(src=src, cont=cont, question=HEADER.format(q=o["question"]) + "\n" +
                            "\n".join(o["sentences"][:k] + sents), gold_chain=gold)
            branches = [br("real", o["sentences"][k:], o["gold"]),
                        br("perturb", c["sentences"][k:], c["gold"])]
            if len(o["sentences"]) > k + 1:
                branches.append(br("irrelevant", o["sentences"][k + 1:], None))
            f.write(json.dumps(dict(id=f"squad/{o['id']}", gsm8k_idx=o["id"], task="squad", kind=d["kind"], p=p,
                                    K=len(segs), prefix=segs[0] + "\n" + "\n".join(o["sentences"][:k]) + "\n",
                                    segments=segs, gold=o["gold"], branches=branches)) + "\n")
            n += 1
    print(json.dumps(dict(groups=n)))


if __name__ == "__main__":
    main()
