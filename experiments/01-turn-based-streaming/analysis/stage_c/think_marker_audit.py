"""Audit of the empty-think end-round marker in every pause-rendered SFT mix.

In layout-E pause renders every [wait] round has an empty think. pause_layout moves a delayed answer's think to the
answer tick, which leaves the completing sentence round with an empty think. If mid-material sentence rounds usually
carry a think, an empty think at a sentence round marks the end: future information whenever completion cannot be
recognised from the content.

Per mix and trace type (one render per trace, arrival seed 3), over the rounds up to the first answer:
  mid_empty     share of user-text rounds before the completing round with an empty think
  end0_empty    completing round answered there (tick 0): share with an empty think   (n0 = such traces)
  endD_empty    completing round of a delayed answer (tick >= 1): share with an empty think   (nD = such traces)
  noans         traces with no answer at all (skipped in the shares)
The completing round = the last user-text round at or before the first answer round.
Usage: python -m analysis.stage_c.think_marker_audit TOKENIZER_DIR MIX [MIX ...] > docs/think_marker_audit.tsv
       (mixes read from $TURNSTREAM_ROOT/data/sa)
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
from turnstream.paths import data, hf_kw
from turnstream.trace import Trace

P = re.compile(r"^\[pause( \d+)?\]$")
WAIT = "[wait]"


def ttype(src: dict) -> str:
    form, ds, op = src.get("form"), src.get("dataset") or "", (src.get("op") or "plain")
    if src.get("explicit_rounds"):
        return f"explicit_rounds ({form or ds})"
    if form in ("question_first", "multi_round_general"):
        return f"{form} ({ds.split('/')[-1]})"
    if "gsm8k" in ds:
        if form == "one_round":
            return "math one_round"
        return "math plain" if op == "plain" else f"events {op.split('_')[0] if op.startswith('null') else op}"
    return f"{form or 'general'} ({ds.split('/')[-1]})"


def main():
    M, mixes = sys.argv[1], sys.argv[2:]
    tok = Tok(AutoTokenizer.from_pretrained(M, **hf_kw(M)))
    print("mix\ttype\tn\tmid_rounds\tmid_empty\tn0\tend0_empty\tnD\tendD_empty\tnoans")
    for mix in mixes:
        acc = collections.defaultdict(lambda: collections.Counter())
        for l in open(data("sa", f"coldstart_{mix}_mix.jsonl")):
            d = json.loads(l)
            src = d.get("source") or {}
            if not (src.get("pause_render") or src.get("explicit_rounds")):
                continue
            R = render_event(Trace.from_dict(d), tok, arrival=Arrival(seed=3)).meta["rounds"]
            c = acc[ttype(src)]
            c["n"] += 1
            ans = next((i for i, r in enumerate(R) if r["out"].replace(WAIT, "").strip()), None)
            if ans is None:
                c["noans"] += 1
                continue
            text = [i for i, r in enumerate(R[: ans + 1]) if not P.match(r["user"].strip())]
            if not text:
                c["noans"] += 1
                continue
            e = text[-1]
            for i in text[:-1]:
                c["mid"] += 1
                c["mid_empty"] += not R[i]["think"].strip()
            key = "0" if ans == e else "D"
            c["n" + key] += 1
            c["end" + key + "_empty"] += not R[e]["think"].strip()
        for t, c in sorted(acc.items()):
            sh = lambda a, b: f"{100 * c[a] / c[b]:.1f}" if c[b] else "-"  # noqa: E731
            print(f"{mix}\t{t}\t{c['n']}\t{c['mid']}\t{sh('mid_empty', 'mid')}\t{c['n0']}\t{sh('end0_empty', 'n0')}\t"
                  f"{c['nD']}\t{sh('endD_empty', 'nD')}\t{c['noans']}", flush=True)


if __name__ == "__main__":
    main()
