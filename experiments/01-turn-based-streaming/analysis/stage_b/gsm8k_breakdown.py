"""GSM8K under pauses: where acc_struct is lost against a reference run (the sa_b3b GSM8K drop).

Every episode falls in one class, in this order:
  preC      a non-[wait] reply before the question-completing round (acc_struct 0 by the structural rule)
  no_reply  no reply within K_max ticks after the true end
  wrong     a reply in time, but the whole stream's final answer differs from a_tgt
  correct   acc_struct 1
Also: the delay of the first reply after the true end (ticks, histogram 0..5, 6+), and the paired transitions of the
episodes that are correct in the reference run.
Usage: python -m analysis.stage_b.gsm8k_breakdown REF_DIR RUN_DIR [RUN_DIR ...]   (each a pause_probe gsm8k output dir)
"""

import collections
import json
import os
import sys

from turnstream.episodes import same_answer


def classify(d):
    info = json.load(open(os.path.join(d, "run_info.json")))
    kmax = info.get("kmax", 25)
    out = {}
    for l in open(os.path.join(d, "records.jsonl")):
        r = json.loads(l)
        outs = [t["out"] for t in r["turns"]]
        e, c = r["true_end"], r.get("complete", r["true_end"])
        pre = any(o.strip() for o in outs[:c])
        post = outs[e:]
        first = next((k for k, o in enumerate(post) if o.strip()), None)
        if first is not None and first > kmax:
            first = None
        ok = bool(same_answer(r["answer"], r["a_tgt"], r.get("task", "gsm8k")))
        cls = "preC" if pre else "no_reply" if first is None else "correct" if ok else "wrong"
        out[r["eid"]] = (cls, first)
    return out


def summary(cl):
    n = len(cl)
    c = collections.Counter(v[0] for v in cl.values())
    h = collections.Counter(min(v[1], 6) for v in cl.values() if v[1] is not None)
    return dict(n=n, **{k: round(100 * c[k] / n, 1) for k in ("correct", "wrong", "no_reply", "preC")},
                delay_hist={(f"{k}" if k < 6 else "6+"): round(100 * h[k] / n, 1) for k in sorted(h)})


def main():
    ref = classify(sys.argv[1])
    res = {"ref": dict(dir=sys.argv[1], **summary(ref))}
    for d in sys.argv[2:]:
        cl = classify(d)
        both = [k for k in ref if k in cl]
        trans = collections.Counter((ref[k][0], cl[k][0]) for k in both)
        res[d] = dict(**summary(cl),
                      ref_correct_now={b: trans[("correct", b)] for b in ("correct", "wrong", "no_reply", "preC")},
                      ref_wrong_now_correct=sum(trans[(a, "correct")] for a in ("wrong", "no_reply", "preC")))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
