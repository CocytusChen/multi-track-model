"""Counterfactual groups at the events of the operator items on GSM8K train (RL environment and L2s), in the
schema of turnstream.data.cf.t7_groups (Stage A).

Per item one group at its event:
  o1_mid / null_mid    the prefix ends after sentence k; the event and the rest of the question follow
  o1_endq / null_endq  the prefix is the whole question; the event follows
  o3 / null_o3         after_answer: the question ends ("[end of input]"), the model answers, then the event arrives as
                       a new user round (layout E: a follow-up message; voluntary yield, no preemption)
Branches: real (the item's own event), perturb (up to 2 alternative corrections N -> N'' with the item's wording,
gold re-executed through the annotation chain; o1 / o3 items only), null (a train interjection; for null items
their own event is the real branch), none (no event).
a_tgt: the frozen base model on the equivalent clean input, i.e. the question with the corrected
value and no correction sentence (`clean_question`; null / none: the original question); turnstream.data.cf.fill tgt uses
clean_question when present. Gold accuracy is reported alongside.

Usage: python -m turnstream.data.cf.event_groups --out $TURNSTREAM_ROOT/data/cf/events_train/groups_events.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re

from turnstream.data.gsm8k_ops import fmt, rerun
from turnstream.paths import ROOT

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
NULL_TRAIN = ["No rush, take your time.", "Thanks for helping with this.", "I hope that makes sense.",
              "Take your time with it.", "Let me know if anything is unclear."]


def substitute(text: str, n, n2) -> str | None:
    """text with the (unique) integer literal n replaced by n2; None if n does not occur exactly once."""
    pat = re.compile(rf"(?<![\d.,]){re.escape(str(n))}(?![\d]|[.,]\d)")
    if len(pat.findall(text)) != 1:
        return None
    return pat.sub(str(n2), text)


def alt_values(question: str, annotated: str, n: int, n2: int, gold: float, k: int, rng) -> list[dict]:
    present = set(re.findall(r"\d+", question))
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
    ap.add_argument("--items", default=f"{S}/data/r4/items.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from datasets import load_dataset
    train = load_dataset("openai/gsm8k", "main")["train"]
    rng = random.Random(a.seed)
    n_g = 0
    with open(a.out, "w") as f:
        for l in open(a.items):
            it = json.loads(l)
            sents = [s.strip() for s in it["sentences"]]
            q = " ".join(sents)
            K = len(sents)
            op = it["op"]
            after = op in ("o3", "null_o3")
            p = K if (after or op.endswith("endq")) else it["k"] + 1
            rest = sents[p:]
            is_null = op.startswith("null")
            n, n2 = it.get("N"), it.get("N2")
            ann = train[it["gsm8k_idx"]]["answer"]
            gold_o = it["gold_orig"]

            def br(src, event, gold, clean, **kw):
                cont = " ".join(([event] if event else []) + rest)
                full = " ".join(sents[:p] + ([event] if event else []) + rest)
                return dict(src=src, cont=cont, question=full, clean_question=clean, gold_chain=gold, event=event, **kw)
            branches = []
            if not is_null:
                clean = substitute(q, n, n2)
                if clean is None:
                    continue
                branches.append(br("real", it["event"], it["gold_new"], clean))
                for x in alt_values(q, ann, int(n), int(n2), float(gold_o), 2, rng):
                    ev = it["event"].replace(str(n2), str(x["N3"]))
                    c2 = substitute(q, n, x["N3"])
                    if c2 is not None and ev != it["event"]:
                        branches.append(br("perturb", ev, x["gold"], c2, N3=x["N3"]))
                branches.append(br("null", rng.choice(NULL_TRAIN), gold_o, q))
            else:
                branches.append(br("real", it["event"], gold_o, q))
            branches.append(br("none", None, gold_o, q))
            f.write(json.dumps(dict(id=f"ev/{it['id']}/{op}", gsm8k_idx=it["gsm8k_idx"], op=op, after_answer=after,
                                    p=p, K=K, prefix=" ".join(sents[:p]) + " ", segments=sents, gold=branches[0]["gold_chain"],
                                    N=n, N2=n2, branches=branches)) + "\n")
            n_g += 1
    print(json.dumps(dict(groups=n_g)))


if __name__ == "__main__":
    main()
