"""Mixed-prompt cold-start mixes: the same traces and targets, half rendered with the matched prompt and half with a
second one, chosen per trace with a fixed seed. No new generation.
  nrx the L2s-nr traces; the other half with the format clause in the system prompt (the livemind_nf
       render: static LIVEMIND_SYS_NF and level l2s_nf, so the render puts no clause after the end mark)
  tx the L2s-t traces; the other half with the default system prompt (the L0 / L1 plain prompt)
The render reads the system prompt from the trace's static stream and adds NR_CLAUSE after the end mark only for
source.generator.level == "l2s_nr"; source.mix records the half ("nr" / "nf", "livemind_t" / "default").
Writes $TURNSTREAM_ROOT/data/sa/coldstart_l2s_{nrx,tx}_mix.jsonl and a .stats.json next to it.
Usage: python -m turnstream.data.stage_a.prompt_mix [--cell nrx|tx] [--seed 0]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random

from turnstream.prompts import LIVEMIND_SYS_N, LIVEMIND_SYS_NF, LIVEMIND_SYS_T
from turnstream.data.stage_a.l2_mix import KIND
from turnstream.prompts import SYSTEM_PROMPT
from turnstream.paths import ROOT

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
# cell: (source mix, source level, matched static, (name, level) of the matched half, (name, static, level) of the other)
CELLS = {"nrx": ("coldstart_l2s_nr_mix", "l2s_nr", LIVEMIND_SYS_N, "nr", ("nf", LIVEMIND_SYS_NF, "l2s_nf")),
         "tx": ("coldstart_l2s_t_mix", "l2s_t", LIVEMIND_SYS_T, "livemind_t", ("default", SYSTEM_PROMPT, "l2s_t"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="nrx", choices=sorted(CELLS))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    D = f"{S}/data/sa"
    src, level, static_text, same, (alt, alt_static, alt_level) = CELLS[a.cell]
    st = collections.Counter()
    with open(f"{D}/coldstart_l2s_{a.cell}_mix.jsonl", "w") as f:
        for l in open(f"{D}/{src}.jsonl"):
            d = json.loads(l)
            assert d["source"]["generator"]["level"] == level, d["id"]
            static = [s for s in d["streams"] if s["role"] == "static"]
            assert len(static) == 1 and static[0]["text"] == static_text, d["id"]
            if random.Random(f"{a.seed}/{d['id']}").random() < 0.5:
                static[0]["text"] = alt_static
                d["source"]["generator"]["level"] = alt_level
                d["source"]["mix"] = alt
            else:
                d["source"]["mix"] = same
            kind = KIND[d["source"].get("op", "plain")]
            st[f"{kind}_{d['source']['mix']}"] += 1
            st[d["source"]["mix"]] += 1
            f.write(json.dumps(d) + "\n")
    json.dump(dict(sorted(st.items())), open(f"{D}/coldstart_l2s_{a.cell}_mix.stats.json", "w"), indent=1)
    print(json.dumps(dict(sorted(st.items()))))


if __name__ == "__main__":
    main()
