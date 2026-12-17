"""corr cue variants v2 / v3: measure each against the no-cue baseline and pick the corr cell's flag.
Per variant (analysis/exp02/corr_cue_report.stats) plus, over first candidates with a reply after the correction:
  template_copy_pct   the acknowledgement (the first sentence of the reply spoken after the correction arrived)
                      opens with the example's frame "Got it, with X instead of Y" or a near copy ("Okay, with X
                      instead of Y", "Got it, using X instead of Y", or "with X instead of Y" in its first 12 words)
  openings            the 5 most common first-3-word openings of that sentence
Pass: third person <= 10%, not-acknowledged share not above the baseline's, keep >= 0.29, 0 cue leaks, template copy
<= 20%. Pick: v3 if it passes, else v2 if it passes, else as built. Prints the pick as the last line
("PICK RT_CORR_DIRECT=3|2|0") and writes OUT.json.
Usage (vLLM venv, corr flags): PYTHONPATH=. python analysis/exp02/corr_cue_pick.py OUT.json V2_RUN V3_RUN BASE_RUN
"""
import collections
import importlib.util
import json
import os
import re
import sys
from rtstream import paths as rtpaths

FRAME = re.compile(r"^\W*(?:got it|okay|ok|alright|all right|sure|thanks|thank you)\W+(?:so\s+)?(?:with|using)\s+"
                   r"\S+(?:\s+\S+){0,2}?\s+instead of\b", re.I)
NEAR = re.compile(r"\b(?:with|using)\s+\S+(?:\s+\S+){0,2}?\s+instead of\b", re.I)


def ack_sentence(d, tok):
    ev = [st for st, utt, *_ in d["arrivals"] if utt == 1]
    if not ev:
        return None
    t0 = min(ev)
    txt = tok.decode([t for t, k, c in zip(d["ids"], d["kinds"], d["clock_at"]) if k == "reply" and c >= t0]).strip()
    if not txt:
        return None
    return re.split(r"(?<=[.!?])\s+", txt)[0]


def template(eps_dir, tok):
    eps = [json.loads(l) for l in open(f"{eps_dir}_clean/episodes.jsonl")]
    n = copy = 0
    opens = collections.Counter()
    for d in eps:
        if d["spec"].get("round", 0) != 0:
            continue
        s = ack_sentence(d, tok)
        if s is None:
            continue
        n += 1
        first12 = " ".join(s.split()[:12])
        copy += bool(FRAME.search(s) or NEAR.search(first12))
        opens[" ".join(re.sub(r"[^\w' ]+", " ", s.lower()).split()[:3])] += 1
    return dict(with_ack=n, template_copy=copy, template_copy_pct=round(100 * copy / max(1, n), 1),
                openings=opens.most_common(5))


def main(out, v2, v3, base):
    from transformers import AutoTokenizer
    import rtstream.p2_filter as pf
    from smodel.rl.episodes import stream_answer
    spec = importlib.util.spec_from_file_location("ccr", os.path.join(os.path.dirname(__file__), "corr_cue_report.py"))
    ccr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ccr)
    tok = AutoTokenizer.from_pretrained(rtpaths.runs("rt_base_markers"))
    b = ccr.stats(base, tok, pf, stream_answer)
    res = dict(baseline=dict(b, **template(base, tok)))
    for name, run in (("v2", v2), ("v3", v3)):
        r = dict(ccr.stats(run, tok, pf, stream_answer), **template(run, tok))
        r["checks"] = dict(third_person=r["third_person_pct"] <= 10, not_ack=r["not_ack_pct"] <= b["not_ack_pct"],
                           keep=r["keep"] >= 0.29, cue_leaks=r["cue_leaks"] == 0,
                           template_copy=r["template_copy_pct"] <= 20)
        r["passed"] = all(r["checks"].values())
        res[name] = r
    pick = "3" if res["v3"]["passed"] else "2" if res["v2"]["passed"] else "0"
    res["pick"] = pick
    json.dump(res, open(out, "w"), indent=1)
    for k in ("baseline", "v2", "v3"):
        print(k, json.dumps(res[k]), flush=True)
    print(f"PICK RT_CORR_DIRECT={pick}")


if __name__ == "__main__":
    main(*sys.argv[1:])
