"""MATH500 under pauses: reasoning length, level and truncation (the sa_c12dirl MATH500 drop).

Per run and prompt (pause_probe math500 records; graded with pause_probe's acc_post):
  think / reply tokens per item (sum over the item's rounds; median and IQR), with the Qwen3 tokenizer
  accuracy by MATH level 1-5
  cap: share of items with a round cut at the round cap (truncated); no_final: items with a reply after the end but no
       extractable final answer
And for a pair (A, B): items correct in B and wrong in A, the share where A's think is shorter than B's.
Usage: $TRAIN_PYTHON -m analysis.stage_c.math_diag TOKENIZER RUN_DIR [RUN_DIR ...] [--pair A B]
       (RUN_DIR relative to $TURNSTREAM_ROOT/runs, e.g. sa_c12dirl/c_pause_final)
"""

from __future__ import annotations

import collections
import json
import os
import statistics
import sys

from turnstream.eval import pause_probe as pp
from turnstream.paths import hf_kw, runs

_rows = []
_orig = pp.summarize


def _cap(rows, st, kmax=pp.K_END):
    _rows.append(rows)
    return _orig(rows, st, kmax)


pp.summarize = _cap


def q(v, f):
    v = sorted(v)
    return v[min(len(v) - 1, int(f * len(v)))] if v else None


def load(d, tk, levels):
    _rows.clear()
    pp.score_dir(d)
    rows = _rows[0]
    from turnstream.eval.answers import last_payload
    out = {}
    for r, row in zip(map(json.loads, open(os.path.join(d, "records.jsonl"))), rows):
        T, e = r["turns"], r["true_end"]
        think = sum(len(tk.encode(t["think"], add_special_tokens=False)) for t in T if t["think"].strip())
        reply = sum(len(tk.encode(t["out"], add_special_tokens=False)) for t in T if t["out"].strip())
        post = [t["out"] for t in T[e:]]
        has_reply = any(o.strip() for o in post)
        final = last_payload("\n".join(o for o in post if o)) if has_reply else None
        out[r["eid"]] = dict(ok=bool(row["acc_post"]), think=think, reply=reply, level=levels.get(int(r["eid"])),
                             cap=r["truncated"] > 0, no_final=has_reply and not final)
    return out


def main():
    args = sys.argv[1:]
    pair = None
    if "--pair" in args:
        i = args.index("--pair")
        pair = args[i + 1: i + 3]
        args = args[:i]
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(args[0], **hf_kw(args[0]))
    levels = {i: e["level"] for i, e in enumerate(load_dataset("HuggingFaceH4/MATH-500")["test"])}
    R = runs()
    data = {}
    for run in args[1:] + (pair or []):
        for p in ("livemind_tp", "default_p"):
            key = (run, p)
            if key in data:
                continue
            data[key] = D = load(f"{R}/{run}/{p}_math500", tk, levels)
            v = list(D.values())
            byl = collections.defaultdict(list)
            for x in v:
                byl[x["level"]].append(x["ok"])
            th, rp = [x["think"] for x in v], [x["reply"] for x in v]
            print(f"{run:26s} {p:11s} acc {100 * statistics.mean(x['ok'] for x in v):5.1f}  think med {q(th, .5)} "
                  f"IQR {q(th, .25)}-{q(th, .75)}  reply med {q(rp, .5)} IQR {q(rp, .25)}-{q(rp, .75)}  "
                  f"cap {100 * statistics.mean(x['cap'] for x in v):4.1f}%  no_final {100 * statistics.mean(x['no_final'] for x in v):4.1f}%  "
                  f"| by level: " + " ".join(f"L{lv} {100 * statistics.mean(byl[lv]):.0f}" for lv in sorted(k for k in byl if k)))
    if pair:
        for p in ("livemind_tp", "default_p"):
            A, B = data[(pair[0], p)], data[(pair[1], p)]
            loss = [k for k in A if k in B and B[k]["ok"] and not A[k]["ok"]]
            gain = [k for k in A if k in B and A[k]["ok"] and not B[k]["ok"]]
            shorter = sum(A[k]["think"] < B[k]["think"] for k in loss)
            ratio = [A[k]["think"] / max(1, B[k]["think"]) for k in loss]
            allr = [A[k]["think"] / max(1, B[k]["think"]) for k in A if k in B]
            print(f"pair {pair[0]} vs {pair[1]} ({p}): losses {len(loss)}, gains {len(gain)}; losses with a shorter think "
                  f"in {pair[0]}: {shorter} ({100 * shorter / max(1, len(loss)):.0f}%), median think ratio on losses "
                  f"{q(ratio, .5):.2f}, on all items {q(allr, .5):.2f}")


if __name__ == "__main__":
    main()
