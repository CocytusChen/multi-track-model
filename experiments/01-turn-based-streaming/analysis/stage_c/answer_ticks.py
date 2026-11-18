"""Answer timing on question-first sets: where on the latency axis a model sits, not only its preC.

For each episode of a pause_probe run (qfirst AMI / text-like, squad), the first reply round f is located:
  clean    f >= the completing round: tick after the true end = f - true_end   (median, IQR, p90)
  preC     f before completion: the length of the silence at which it answered = f - (the last user-text round <= f)
           (0 = at a sentence round itself; k = after k pause ticks)
  no reply none within K_max
The episode rounds are rebuilt with pause_probe.build_specs (same seed / pauses / within as the run).
Usage: $VLLM_PYTHON -m analysis.stage_c.answer_ticks RUN_DIR [RUN_DIR ...]   (relative to $TURNSTREAM_ROOT/runs)
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from turnstream.paths import runs

PAUSE_PREFIX = "[pause"


def q(v, f):
    return v[min(len(v) - 1, int(f * len(v)))] if v else None


def main():
    from turnstream.eval import pause_probe as pp
    R = runs()
    for d in sys.argv[1:]:
        d = os.path.join(R, d)
        info = json.load(open(os.path.join(d, "run_info.json")))
        specs = pp.build_specs(argparse.Namespace(set=info["set"], sys=info["sys"], pauses="ami", seed=info.get("seed", 0),
                                                  limit=0, within=info.get("within", "ami")))
        by = {(s["eid"], s["group"], s["branch"], s["bidx"]): s for s in specs}
        kmax = info.get("kmax", pp.K_MAX_AMI)
        clean, pre, n, nr = [], [], 0, 0
        for l in open(os.path.join(d, "records.jsonl")):
            r = json.loads(l)
            s = by[(r["eid"], r["group"], r["branch"], r["bidx"])]
            U = s["rounds"]
            T, e = r["turns"], r["true_end"]
            c = r.get("complete", e)
            n += 1
            f = next((i for i, t in enumerate(T) if t["out"].strip()), None)
            if f is not None and f < c:
                last = max(i for i in range(f + 1) if not U[i].startswith(PAUSE_PREFIX) and U[i] != "[pause]")
                pre.append(f - last)
            elif f is not None and f - e <= kmax:
                clean.append(f - e)
            else:
                nr += 1
        clean.sort()
        pre.sort()
        h = collections.Counter(min(x, 16) for x in pre)
        name = d.split("/runs/")[-1]
        print(f"{name}  n {n}  clean {100 * len(clean) / n:.1f}%  preC {100 * len(pre) / n:.1f}%  no reply {100 * nr / n:.1f}%")
        print(f"   clean answer tick after the end: median {q(clean, .5)}  IQR {q(clean, .25)}-{q(clean, .75)}  p90 {q(clean, .9)}")
        print(f"   preC at mid-pause length: median {q(pre, .5)}  IQR {q(pre, .25)}-{q(pre, .75)};  share at 0 / 1-2 / 3-8 / 9-15 / 16+: "
              + " / ".join(f"{100 * v / max(1, len(pre)):.0f}" for v in (h[0], h[1] + h[2], sum(h[k] for k in range(3, 9)),
                                                                        sum(h[k] for k in range(9, 16)), h[16])))


if __name__ == "__main__":
    main()
