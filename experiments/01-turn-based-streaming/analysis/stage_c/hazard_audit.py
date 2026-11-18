"""Per-tick answer hazard of the supervised targets in a rendered SFT mix (Stage C c12di audit).

For every trace (n_seeds arrival seeds), the rounds up to the first answer are classified by tick offset k from the
last user-text round (k = 0: the text round itself), and as end (offset from the completing round) or mid (offset
from an earlier sentence). Loss-masked rounds ("nolos") are not targets and are skipped. Per content class
(content-complete vs non-recognisable):
  pooled h(k) = answers / supervised targets at offset k, over end and mid rounds together (what a model that
  cannot tell end from mid sees), with the end-only and mid-only counts.
Also: token lengths over max_len (8096), the share of loss-masked rounds, and recovery-trace counts.
Usage: python -m analysis.stage_c.hazard_audit TOKENIZER_DIR MIX [n_seeds]   (mix read from $TURNSTREAM_ROOT/data/sa)
"""

from __future__ import annotations

import collections
import json
import re
import sys

from transformers import AutoTokenizer

from turnstream.arrival import Arrival
from turnstream.render.core import Tok
from turnstream.render.event import render_event
from turnstream.data.stage_c.mixes import non_recognisable
from turnstream.paths import data, hf_kw
from turnstream.trace import Trace

P = re.compile(r"^\[pause( \d+)?\]$")


def main():
    M, mix = sys.argv[1:3]
    n_seeds = int(sys.argv[3]) if sys.argv[3:] else 2
    tok = Tok(AutoTokenizer.from_pretrained(M, **hf_kw(M)))
    tab = {c: collections.defaultdict(lambda: [0, 0, 0, 0]) for c in ("cc", "nr")}  # end_n, end_ans, mid_n, mid_ans
    misc = collections.Counter()
    ticks = {"cc": [], "nr": []}  # answer tick after the completing round, per render
    for l in open(data("sa", f"coldstart_{mix}_mix.jsonl")):
        d = json.loads(l)
        src = d["source"]
        if not src.get("pause_render"):
            continue
        cl = "nr" if non_recognisable(src) else "cc"
        t = Trace.from_dict(d)
        for seed in range(n_seeds):
            r = render_event(t, tok, arrival=Arrival(seed=seed))
            R = r.meta["rounds"]
            misc["renders"] += 1
            misc["over_8096"] += r.meta["n_tokens"] > 8096
            misc[f"masked_rounds_{cl}"] += sum(x["nolos"] for x in R)
            misc[f"recovery_traces_{cl}"] += any(x["nolos"] for x in R)
            ans = next(i for i, x in enumerate(R) if x["out"].replace("[wait]", "").strip())
            text = [i for i, x in enumerate(R) if not P.match(x["user"].strip())]
            e = max(i for i in text if i <= ans)
            ticks[cl].append(ans - e)
            last = None
            for i, x in enumerate(R[: ans + 1]):
                if not P.match(x["user"].strip()):
                    last = i
                if last is None or x["nolos"]:
                    continue
                a = i == ans
                row = tab[cl][i - last]
                if last == e:
                    row[0] += 1
                    row[1] += a
                else:
                    row[2] += 1
                    row[3] += a
    print(json.dumps(dict(misc)))
    for cl, v in ticks.items():
        v = sorted(v)
        if v:
            q = lambda f: v[min(len(v) - 1, int(f * len(v)))]  # noqa: E731
            h = collections.Counter(min(x, 25) for x in v)
            print(f"answer ticks {cl}: n {len(v)} median {q(0.5)} IQR {q(0.25)}-{q(0.75)} p90 {q(0.9)}; pmf 0..8 "
                  + " ".join(f"{k}:{100 * h[k] / len(v):.1f}" for k in range(9)))
    for cl in ("cc", "nr"):
        print(f"== {cl}: k  pooled_h  (end answers/targets, mid answers/targets)")
        for k in sorted(tab[cl]):
            en, ea, mn, ma = tab[cl][k]
            if k > 25 or en + mn == 0:
                continue
            print(f"  {k:2d}  {(ea + ma) / (en + mn):.3f}  ({ea}/{en}, {ma}/{mn})")


if __name__ == "__main__":
    main()
