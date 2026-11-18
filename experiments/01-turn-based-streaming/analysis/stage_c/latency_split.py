"""First-reply tick after the completing round, per run and set (the tick-16 drift of content-complete
items). Shares of all episodes: tick 0 / 1-2 / 3-15 / 16+ / none (no reply within 25 ticks, or a reply before
completion).
Usage: python -m analysis.stage_c.latency_split SETS RUN_DIR [RUN_DIR ...]   (SETS comma-separated, e.g. gsm8k,t7,ifeval1;
       RUN_DIR relative to $TURNSTREAM_ROOT/runs, e.g. sa_c1dirl/c_pause_final)
"""

from __future__ import annotations

import collections
import json
import os
import sys
from turnstream.paths import runs


def split(path: str) -> str:
    h, n = collections.Counter(), 0
    for l in open(path):
        r = json.loads(l)
        T, c0 = r["turns"], r.get("complete", r["true_end"])
        n += 1
        f = next((i for i, t in enumerate(T) if t["out"].strip()), None)
        if f is None or f < c0 or f - c0 > 25:
            h["none"] += 1
            continue
        k = f - c0
        h["0" if k == 0 else "1-2" if k <= 2 else "3-15" if k <= 15 else "16+"] += 1
    return " / ".join(f"{100 * h[b] / n:4.1f}" for b in ("0", "1-2", "3-15", "16+", "none"))


def main():
    R = runs()
    for st in sys.argv[1].split(","):
        print(f"== {st}: first reply tick after the completing round, % (0 / 1-2 / 3-15 / 16+ / none); livemind_tp | default_p")
        for d in sys.argv[2:]:
            v = [split(f"{R}/{d}/{p}_{st}/records.jsonl") if os.path.exists(f"{R}/{d}/{p}_{st}/records.jsonl") else "-"
                 for p in ("livemind_tp", "default_p")]
            print(f"  {d:28s} {v[0]:34s} | {v[1]}")


if __name__ == "__main__":
    main()
