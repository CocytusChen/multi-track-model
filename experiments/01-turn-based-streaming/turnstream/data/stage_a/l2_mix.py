"""L2s-c cold-start mix: the L2s-fcf samples without explicit answer statements while the question is
incomplete. The fcf filter checks only the final answer, so a sample that states "Final answer" early and revises
later passes it.

A sample is dropped if an output segment (thinking excluded) of a round where the question is incomplete holds an
explicit answer statement (turnstream.eval.claims.explicit: abstentions and placeholders do not count). Incomplete rounds:
  literal  (the design definition) plain math: before the last input round; T7-type mid (o1_mid, null_mid): up to the
           event (rounds <= p); endq and O3 samples are kept whatever they claim
  strict   every kind: before the round that completes the question (plain and mid: the last input round; endq: round
           p; O3: the round before the event)
Per item the first clean sample of the fcf shards is kept (another sample may replace a claiming one).
--shares fcf subsamples the event kinds so that the kind shares match the L2s-fcf mix as far as the plain math yield
allows; --shares all keeps every clean item.

Writes $TURNSTREAM_ROOT/data/sa/coldstart_l2s_c[_strict|_twin|2][_all].jsonl and a .stats.json next to it.
  none     no claim filter: the size / epoch twin of L2s-c (L2s-fcf samples, same shares and size)
  c2       L2s-c2: the strict rule under the fixed detector (a "Final Answer" header with the answer on
           the next line counts), and also drop a sample whose output writes the end-of-input mark in a round
           before the last input round (the mark is an input token: writing it early fabricates input). endq / O3
           samples that answer after the question is complete stay.
Usage: python -m turnstream.data.stage_a.l2_mix [--rule literal|strict|none|c2] [--shares fcf|all] [--n N] [--level l2s|l2s_n]
       L2s-n mix: python -m turnstream.data.stage_a.l2_mix --level l2s_n --rule none   (-> coldstart_l2s_n_mix.jsonl)
       twin: python -m turnstream.data.stage_a.l2_mix --rule none --n 3251
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re

from turnstream.eval.claims import explicit
from turnstream.trace import Trace
from turnstream.paths import ROOT

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
MARK = re.compile(r"(?i)\[\s*end of input\s*\]")
KIND = dict(plain="plain", o1_endq="endq", null_endq="endq", o1_mid="mid", null_mid="mid", o3="o3", null_o3="o3")
# Kind counts of the L2s-fcf mix (the fcf samples of the earlier L2s generation, without the end-mark-only rule), the
# reference shares for --shares fcf. That mix is not part of this release; its counts are fixed here.
FCF_KIND_COUNTS = dict(o3=2414, plain=2309, endq=1324, mid=1282)


def incomplete_until(kind: str, n_in: int, p: int | None, rule: str) -> int:
    """Rounds (dep.user) below this value see an incomplete question."""
    if kind == "plain":
        return n_in
    if rule == "none":
        return 0
    if rule == "c2":
        rule = "strict"
    if rule == "literal":
        return p + 1 if kind == "mid" else 0
    return {"mid": n_in, "endq": p, "o3": n_in - 1}[kind]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="literal", choices=["literal", "strict", "none", "c2"])
    ap.add_argument("--shares", default="fcf", choices=["fcf", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=0, help="cap the mix at about N traces (shares kept); twin: 3251")
    ap.add_argument("--level", default="l2s", help="generation shards <level>_s{0,1}.fcf.jsonl (L2s-n: l2s_n, with "
                    "--rule none: the fcf samples at L2s-fcf shares, no claim filter)")
    a = ap.parse_args()
    D = f"{S}/data/sa"
    groups = {g["id"]: g for g in map(json.loads, open(f"{S}/data/cf/events_train/groups.jsonl"))}
    ref = collections.Counter(FCF_KIND_COUNTS)
    st = collections.Counter()
    clean, seen = {}, set()
    for sh in (0, 1):
        for l in open(f"{D}/{a.level}_s{sh}.fcf.jsonl"):
            d = json.loads(l)
            key = d["source"]["key"]
            kind = KIND[d["source"].get("op", "plain")]
            st[f"{kind}_samples"] += 1
            if key not in seen:
                seen.add(key)
                st[f"{kind}_items"] += 1
            if key in clean:
                continue
            t = Trace.from_dict(d)
            p = groups[key]["p"] if kind != "plain" else None
            q = incomplete_until(kind, len(t.inputs[0].segments), p, a.rule)
            pre = "\n".join(g.text for g in t.outputs[0].segments if g.kind != "think" and g.dep.get("user", 0) < q)
            if a.rule != "none" and pre and explicit(pre) is not None:
                st[f"{kind}_samples_claim"] += 1
                continue
            if a.rule == "c2" and any(MARK.search(g.text) for g in t.outputs[0].segments
                                      if g.kind != "think" and g.dep.get("user", 0) < len(t.inputs[0].segments)):
                st[f"{kind}_samples_mark"] += 1
                continue
            clean[key] = (kind, l)
    by = collections.defaultdict(list)
    for key, (kind, l) in clean.items():
        by[kind].append(l)
    for kind in by:
        st[f"{kind}_clean_items"] = len(by[kind])
    if a.shares == "fcf":  # plain math is the binding kind: scale the event kinds to the L2s-fcf shares
        scale = min(1.0, min(len(by[k]) / ref[k] for k in ref), (a.n / sum(ref.values())) if a.n else 1.0)
        rng = random.Random(a.seed)
        for k in by:
            n = min(len(by[k]), round(scale * ref[k]))
            by[k] = rng.sample(by[k], n)
    tot = sum(len(v) for v in by.values())
    for k in sorted(by):
        st[f"{k}_kept"] = len(by[k])
        st[f"{k}_share"] = round(len(by[k]) / tot, 3)
        st[f"{k}_share_fcf"] = round(ref[k] / sum(ref.values()), 3)
    st["kept"] = tot
    tag = {"literal": "", "strict": "_strict", "none": "_twin", "c2": "2"}[a.rule]
    name = f"{D}/coldstart_l2s_c{tag}{'_all' if a.shares == 'all' else ''}" if a.level == "l2s" else \
        f"{D}/coldstart_{a.level}_mix{'' if a.rule == 'none' else '_' + a.rule}{'_all' if a.shares == 'all' else ''}"
    lines = [l for k in sorted(by) for l in by[k]]
    random.Random(a.seed).shuffle(lines)
    with open(name + ".jsonl", "w") as f:
        f.writelines(lines)
    json.dump(dict(st), open(name + ".stats.json", "w"), indent=1)
    print(name, json.dumps(dict(st)))


if __name__ == "__main__":
    main()
