"""Concurrency test cell : one gsm8k-task cell from every base item whose gold is already confirmed, so no
new vote is needed: the vote8 'orig' items confirmed in runs/p2v2_vote8 (Numina olympiads + MATH L1-3; the original
question solved to the dataset gold by >= 6/8 teacher samples) plus the AQuA items confirmed in runs/p2v2_vote8_aqua.
Specs through p2_build.make_spec as rtstream.p2v2_specs / aqua_source build them (fresh spec seeds and ids).
Usage: PYTHONPATH=. python -m rtstream.conc_specs DEST.jsonl
"""
from rtstream import paths as rtpaths

import json
import os
import sys

S = rtpaths.root()


def confirmed(out, kind=None):
    dec = json.load(open(f"{out}/decisions.json"))["items"]
    for l in open(f"{out}/items.jsonl"):
        it = json.loads(l)
        if dec.get(it["key"], {}).get("verdict") == "confirmed" and (kind is None or it.get("kind") == kind):
            yield it


def main(dest):
    from . import p2_build as pb
    rows = [(it, it.get("pool")) for it in confirmed(f"{S}/runs/p2v2_vote8", "orig")]
    rows += [(it, "aqua_rat") for it in confirmed(f"{S}/runs/p2v2_vote8_aqua")]
    n = 0
    with open(dest, "w") as fo:
        for k, (it, pool) in enumerate(rows):
            gold = it.get("ref") if it.get("ref") is not None else it.get("gold")
            sp = pb.make_spec("gsm8k", (None, it["question"], gold), pb.spec_rng(f"p2v2_conc/{k}", 20261126), f"p2v2_conc_{k}")
            sp.update(id=f"gsm8k/conc_{k}", src=it.get("base_id") or it["key"], base_pool=pool, gold_source="dataset+vote8",
                      solvable_check="vote8_orig")
            fo.write(json.dumps(sp) + "\n")
            n += 1
    print(n, "specs ->", dest)


if __name__ == "__main__":
    main(*sys.argv[1:])
