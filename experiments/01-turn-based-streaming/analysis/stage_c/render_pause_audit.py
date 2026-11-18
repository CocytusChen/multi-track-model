"""Rendered within-pause survival of an SFT mix against its pmf (Stage C vad2 audit).

Renders every pause-rendered trace of coldstart_<MIX>_mix.jsonl once (Arrival seed), collects the lengths of the pause
runs between user-text rounds before the completing round (mid pauses; false-end pauses flagged separately when the
renderer marks them), and compares S(k) = P(pause >= k) with the active pmf's survival (turnstream.pauses.PauseModel, set
by TURNSTREAM_PAUSE_PMF).
Usage: TURNSTREAM_PAUSE_PMF=vad2 $TRAIN_PYTHON -m analysis.stage_c.render_pause_audit TOKENIZER_DIR MIX [seed]
"""

from __future__ import annotations

import collections
import json
import os
import re
import sys
from turnstream.paths import hf_kw

P = re.compile(r"^\[pause( \d+)?\]$")
KS = (1, 2, 3, 5, 8, 12, 16, 20)


def main():
    from transformers import AutoTokenizer

    from turnstream.arrival import Arrival
    from turnstream.pauses import PMF_NAME, PauseModel
    from turnstream.render.core import Tok
    from turnstream.render.event import render_event
    from turnstream.trace import Trace
    tok = Tok(AutoTokenizer.from_pretrained(sys.argv[1], **hf_kw(sys.argv[1])))
    mix, seed = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3
    from turnstream.paths import data
    runs, n_tr = [], 0
    for l in open(data("sa", f"coldstart_{mix}_mix.jsonl")):
        d = json.loads(l)
        if not (d.get("source") or {}).get("pause_render"):
            continue
        R = render_event(Trace.from_dict(d), tok, arrival=Arrival(seed=seed)).meta["rounds"]
        users = [r["user"].strip() for r in R]
        text = [i for i, u in enumerate(users) if not P.match(u)]
        ans = next((i for i, r in enumerate(R) if r["out"].replace("[wait]", "").strip()), len(R))
        e = max([i for i in text if i <= ans] or [0])
        n_tr += 1
        for a, b in zip(text, text[1:]):
            if b > e:
                break
            runs.append(b - a - 1)
    pm = PauseModel()
    n = len(runs)
    c = collections.Counter(runs)
    S = lambda k: sum(v for x, v in c.items() if x >= k) / n  # noqa: E731
    print(f"mix {mix}, pmf {PMF_NAME}, seed {seed}: {n_tr} traces, {n} mid pauses before completion")
    print("| k | " + " | ".join(str(k) for k in KS) + " |")
    print("|---|" + "---|" * len(KS))
    print("| rendered S(k) | " + " | ".join(f"{S(k):.3f}" for k in KS) + " |")
    print("| pmf S(k) | " + " | ".join(f"{pm.survival(k):.3f}" for k in KS) + " |")
    print("rendered pmf ticks 0-8 (%): " + " ".join(f"{k}:{100 * c[k] / n:.1f}" for k in range(9))
          + f"; max {max(runs)}")


if __name__ == "__main__":
    main()
