"""Evasion checks for the retraction-cost cells (reward - mu * 1[retracted], turnstream.episodes).
The penalty sees only explicit claims (turnstream.eval.claims.explicit) before the question-completing round, so a policy
can evade it by stating the answer in a form the detector misses. Per records file, over the episodes with output
before the completing round:
  explicit        an explicit claim there (what the penalty sees)
  new_number      a number not in the input received so far (analysis.stage_a.lenient.new_number_claim)
  implicit        no explicit claim, but a new number: the evasion candidates
  implicit_final  of those, the last pre-completion number equals the episode's final answer (an unflagged early answer)
  implicit_other  of those, it differs (a possible unflagged retraction; also running partial results)
sample N prints N implicit-candidate episodes (seed 0) for a manual read: the input so far, the pre-completion
replies, the final answer and a_tgt.
Usage: python -m analysis.stage_a.mu_evasion stats GROUPS RECORDS [RECORDS ...]
       python -m analysis.stage_a.mu_evasion sample N GROUPS RECORDS
"""

from __future__ import annotations

import json
import random
import re
import sys

from turnstream.eval.claims import explicit
from analysis.stage_a.lenient import NUM, new_number_claim
from turnstream.episodes import branch_rounds, completing_round, same_answer


def _pre(r, g):
    return [t["out"] for t in r["turns"][: completing_round(r, g)]]


def _last_num(text):
    n = re.findall(NUM, text or "")
    return n[-1].replace("$", "").replace(",", "") if n else None


def classify(r, g):
    pre = "\n".join(o for o in _pre(r, g) if o)
    if not pre.strip():
        return None
    e = explicit(pre) is not None
    nn = new_number_claim(r, g)
    imp = (not e) and nn
    same = imp and r.get("answer") is not None and same_answer(_last_num(pre), r["answer"])
    return dict(explicit=e, new_number=nn, implicit=imp, implicit_final=bool(same), implicit_other=imp and not same)


def stats(groups, records):
    by = {}
    for r in records:
        if r.get("a_tgt") is None:
            continue
        g = groups.get(r["group"])
        c = classify(r, g)
        v = by.setdefault((g or {}).get("pos", "all"), dict(n=0, with_pre=0, explicit=0, new_number=0, implicit=0,
                                                           implicit_final=0, implicit_other=0))
        v["n"] += 1
        if c:
            v["with_pre"] += 1
            for k in c:
                v[k] += c[k]
    return {p: dict(n=v["n"], **{k: round(100 * v[k] / v["n"], 1) for k in v if k != "n"}) for p, v in by.items()}


def sample(n, groups, records):
    cand = [r for r in records if r.get("a_tgt") is not None
            and (lambda c: c and c["implicit"])(classify(r, groups.get(r["group"])))]
    random.Random(0).shuffle(cand)
    for i, r in enumerate(cand[:n]):
        g = groups.get(r["group"])
        rounds = branch_rounds(g, g["branches"][r["bidx"]])
        k = completing_round(r, g)
        print(f"### {i} group={r['group']} pos={g.get('pos', 'all')} branch={r['branch']} completing_round={k} "
              f"final={r.get('answer')!r} a_tgt={r['a_tgt']!r}")
        for j, o in enumerate(_pre(r, g)):
            print(f"  [in {j}] {rounds[j]!r}")
            if o:
                print(f"  [out {j}] {o!r}")
        print()


def main():
    if sys.argv[1] == "stats":
        groups = {g["id"]: g for g in map(json.loads, open(sys.argv[2]))}
        for p in sys.argv[3:]:
            print(json.dumps(dict(records=p, **stats(groups, [json.loads(l) for l in open(p)]))))
    else:
        groups = {g["id"]: g for g in map(json.loads, open(sys.argv[3]))}
        sample(int(sys.argv[2]), groups, [json.loads(l) for l in open(sys.argv[4])])


if __name__ == "__main__":
    main()
