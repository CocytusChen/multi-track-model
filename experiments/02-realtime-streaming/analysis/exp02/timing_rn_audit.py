"""Label audit of the R-vs-N discrimination check (CPU only, read-only).

For every position scored by timing_rn_auc on the common W2 traces, find the timing policy's state at that clock
(timing_policy.states with the structural labels, threshold 0.5): R / N / explicit wait. The N class of the check
(input ongoing, last delivered unit not sentence-final) can contain positions the policy treats as R: completed
request / constraint boundaries with more input following (option-A structural R), especially in speech forms where
units carry no punctuation. Those are label mismatches, not lost discrimination.
Reports per model (S, W2, D1, FIX, BAL): the class x policy-state table, and the head AUC on all positions, with
intermediate-R excluded from N, and on policy-defined classes (R = policy R, N = policy N), each overall and at wakes.
The per-position rows of timing_rn_auc carry no index, so positions are recomputed here in the scorer's exact order and
aligned (asserted by count and class).
Usage: PYTHONPATH=. python -m analysis.exp02.timing_rn_audit --out DIR
"""
from rtstream import paths as rtpaths

import argparse
import collections
import gzip
import json
import os
from pathlib import Path

from analysis.exp02 import timing_rn_auc as ra

SUITES = ("content", "v2", "null_heldout", "wait_a")
ROWS = {
    "S": "runs/timing/diag/rn_auc/common_w2traces_S.rows.jsonl",
    "W2": "runs/timing/diag/rn_auc/common_w2traces_W2.rows.jsonl",
    "D1": "runs/timing/diag/rn_auc/common_w2traces_D1.rows.jsonl",
    "FIX": "runs/timing/diag/rn_auc/common_w2traces_FIX.rows.jsonl",
    "BAL": "runs/timing/b28/rn_auc/common_w2traces_BAL.rows.jsonl",
}


def policy_kind(states, clock):
    kind = None
    for s in states:
        if s.start <= clock and (s.stop is None or clock < s.stop):
            kind = s.kind
    return kind or "none"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    S = Path(rtpaths.root())
    from analysis.exp02 import p3v3_mix_export as v3, timing_diag as td, timing_policy as policy
    from analysis.exp02.timing_prepare import label_cache
    from rtstream.arrival import sentence_final

    tok = v3.load_tokenizer(S)
    M = td.markers(tok)
    labels, _ = label_cache(S, [S / "runs/timing/b18/strict.json"], threshold=.5)
    ctx = {}
    for line in open(S / "runs/timing/b18/replanned/eval_context.jsonl"):
        r = json.loads(line)
        ctx[r["dataset"], r["spec"]["id"]] = r
    root = S / "runs/timing/b21/eval/timing_w2"
    tags = []   # (cls, kind, policy state) in the scorer's order
    for suite in SUITES:
        for path in sorted(root.glob(f"{suite}/*/dump/*seed0.jsonl.gz")):
            for line in gzip.open(path, "rt"):
                trace = json.loads(line)
                pos = ra.positions(trace, M, sentence_final, ra.unit_texts(trace, M, tok))
                if not pos:
                    continue
                c = ctx[suite, trace["spec"]["id"]]
                states = list(policy.states(c["spec"], c["arrivals"], labels, end=c["clock"], threshold=.5))
                for i, cls, kind in pos:
                    tags.append((cls, kind, policy_kind(states, trace["clock_at"][i])))
    report = {}
    for arm, rel in ROWS.items():
        rows = [json.loads(line) for line in open(S / rel)]
        if len(rows) != len(tags) or any(r["cls"] != t[0] or r["kind"] != t[1] for r, t in zip(rows, tags)):
            raise ValueError(f"{arm}: rows do not align with the recomputed positions ({len(rows)} vs {len(tags)})")
        for r, t in zip(rows, tags):
            r["policy"] = t[2]
        table = collections.Counter((r["cls"], r["policy"]) for r in rows)

        def auc_of(rs, pos_fn, neg_fn):
            pos_ = [r["p"] for r in rs if pos_fn(r)]
            neg = [r["p"] for r in rs if neg_fn(r)]
            v = ra.auc(pos_, neg)
            sub = [r for r in rs if pos_fn(r) or neg_fn(r)]
            cls_rows = [dict(r, cls="R" if pos_fn(r) else "N") for r in sub]
            return dict(auc=None if v is None else round(v, 4), ci95=ra.boot(cls_rows, n=300) if v is not None else None,
                        n_pos=len(pos_), n_neg=len(neg))

        out = dict(table={f"{c}/{p}": n for (c, p), n in sorted(table.items())})
        for scope, rs in (("all", rows), ("wake", [r for r in rows if r["kind"] == "wake"])):
            out[scope] = dict(
                as_scored=auc_of(rs, lambda r: r["cls"] == "R", lambda r: r["cls"] == "N"),
                intermediate_R_excluded=auc_of(rs, lambda r: r["cls"] == "R",
                                               lambda r: r["cls"] == "N" and r["policy"] == "N"),
                policy_classes=auc_of(rs, lambda r: r["policy"] == "R" and r["cls"] == "R",
                                      lambda r: r["policy"] == "N"),
            )
        report[arm] = out
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "label_audit.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
