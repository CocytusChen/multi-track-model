"""Think vs empty think by round type in the rendered question-first SFT traces (mid sentence, end sentence by answer
tick, pause rounds before the answer). Usage: python -m analysis.stage_c.think_struct TOKENIZER_DIR MIX (c1b, c1t; read from $TURNSTREAM_ROOT/data/sa)
"""
import collections
import json
import re
import sys

from transformers import AutoTokenizer
from turnstream.trace import Trace
from turnstream.render.core import Tok
from turnstream.render.event import render_event
from turnstream.arrival import Arrival
from turnstream.paths import data, hf_kw


def main():
    M, MIX = sys.argv[1], sys.argv[2]
    tok = Tok(AutoTokenizer.from_pretrained(M, **hf_kw(M)))
    P = re.compile(r"^\[pause( \d+)?\]$")
    c = collections.Counter()
    for l in open(data("sa", f"coldstart_{MIX}_mix.jsonl")):
        d = json.loads(l)
        if d["source"].get("form") != "question_first":
            continue
        R = render_event(Trace.from_dict(d), tok, arrival=Arrival(seed=3)).meta["rounds"]
        sent = [i for i, r in enumerate(R) if not P.match(r["user"].strip())]
        e = sent[-1]
        ans = next(i for i, r in enumerate(R) if r["out"].replace("[wait]", "").strip())
        for i in sent[:-1]:
            c[("mid sentence", "think" if R[i]["think"].strip() else "empty")] += 1
        c[("end sentence, answer at tick %s" % ("0" if ans == e else "1-2" if ans - e <= 2 else "3-8"), "think" if R[e]["think"].strip() else "empty")] += 1
        for i in range(e + 1, ans):
            c[("pause before answer", "think" if R[i]["think"].strip() else "empty")] += 1
    for k, v in sorted(c.items()):
        print(k, v)


if __name__ == "__main__":
    main()
