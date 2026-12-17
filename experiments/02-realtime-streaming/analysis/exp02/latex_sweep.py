"""Extended spoken-reply LaTeX detector, swept over kept episodes before it becomes a gate. The detector
(rtstream.p2_filter.latex_ext_hits) finds in a reply, outside the final \\boxed{}, code blocks and inline code:
  cmd      any backslash command (\\pi, \\Rightarrow, \\frac, ...)
  dollar   a $ that is not currency ($ not followed by a digit), and $...$ math spans
  caret    ^ inside a math-like token (x^2, (a+b)^2, 10^{3})
  sub      a one-letter subscript (x_1, z_a, a_{n}); snake_case words are not hits
  (the existing markdown_latex rule's lists / ** stay in spoken_defect)
Sets: the old math in *_clean_nobox4 (agg_v9 kept, by set and task) and the P2v2 pilot runs given (kept per spec).
Per set: kept, episodes with >= 1 hit, hits by kind, 10 random hit examples (for the false-positive check).
Usage (vLLM venv): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_CLEAN5=1 RT_RELAYOUT2=1 RT_ARM=A PYTHONPATH=. python
    analysis/exp02/latex_sweep.py OUT.json RUN [RUN ...]
"""
from rtstream import paths as rtpaths

import collections
import importlib.util
import json
import os
import random
import sys

S = rtpaths.root()
F = f"{S}/runs/rt_p2/full"
HERE = os.path.dirname(os.path.abspath(__file__))


def nobox4_kept(set_, task, tok, pf):
    from rtstream.jsonl_io import open_jsonl
    kept = {x.strip() for x in open(f"{F}/agg_v9_{set_}/kept_{task}.txt") if x.strip()}
    for s in range(16):
        p = (f"{F}/{set_}_s{s:02d}_corr_clean_nobox4" if task == "corr"
             else f"{F}/agg_v8_relayout_{set_}/{set_}_s{s:02d}_math_clean_nobox4")
        by = collections.defaultdict(list)
        for l in open_jsonl(p + "/episodes.jsonl"):
            d = json.loads(l)
            if d["spec"]["task"] == task and d["spec"]["id"] in kept:
                by[d["spec"]["id"]].append(d)
        for sid, ds in by.items():
            ds.sort(key=lambda d: (d["spec"].get("round", 0), (d.get("resume") or {}).get("attempt") or 0))
            k = next((d for d in ds if pf.accept(d, tok)), None)
            if k is not None:
                yield sid, k


def main(out, *runs):
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer

    import rtstream.p2_filter as pf
    spec = importlib.util.spec_from_file_location("tc", os.path.join(HERE, "teacher_compare.py"))
    tc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tc)
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    rng = random.Random(20261126)
    sets = [(f"nobox4_{s}_{t}", lambda s=s, t=t: nobox4_kept(s, t, tok, pf))
            for s in ("8b", "1p7b") for t in ("gsm8k", "null", "corr")]
    for r in runs:
        sets.append((os.path.basename(r), lambda r=r: tc.kept_by_spec(r, tok)[0].items()))
    res, pool = {}, []
    for name, it in sets:
        c, kinds = collections.Counter(), collections.Counter()
        for sid, d in it():
            reply = pf.final_reply(d, tok) or pf.stream_text(d, tok, "reply")
            hits = pf.latex_ext_hits(reply)
            c["kept"] += 1
            c["with_hit"] += bool(hits)
            for k, h in hits:
                kinds[k] += 1
            if hits:
                pool.append(dict(set=name, id=sid, hits=[h for _, h in hits][:6], kinds=sorted({k for k, _ in hits}),
                                 reply=reply[-600:]))
        res[name] = dict(kept=c["kept"], with_hit=c["with_hit"],
                         pct=round(100 * c["with_hit"] / max(1, c["kept"]), 2), hits_by_kind=dict(kinds))
        print(name, json.dumps(res[name]), flush=True)
    rng.shuffle(pool)
    json.dump(dict(per_set=res, examples=pool[:10]), open(out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
