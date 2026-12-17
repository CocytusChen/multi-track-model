"""corr direct-address cue smoke. For the cue run and the no-cue baseline (both RUN_clean): first
candidates (round 0): reply_third_person share, correction_not_acknowledged, cue leaks in the reply or the thinking
(p2_filter.cue_leak), reject reasons; spec keep (an accepted episode in rounds 0-1); and per episode the answer class
under the offline rule: accepted / rejected with the uncorrected question's answer (gold_old) / rejected other.
Also the same numbers on the specs both runs share (same ids). Pass: reply_third_person <= 10% of first
candidates, correction_not_acknowledged not above the baseline's share, keep >= 0.29, 0 cue leaks. Exit 0 / 3.
Usage (vLLM venv, corr flags): PYTHONPATH=. python analysis/exp02/corr_cue_report.py OUT.json CUE_RUN BASE_RUN
"""
import collections
import json
import sys
from rtstream import paths as rtpaths



def stats(run, tok, pf, stream_answer, only=None):
    eps = [json.loads(l) for l in open(f"{run}_clean/episodes.jsonl")]
    specs = {s["id"] for s in json.load(open(f"{run}/specs.json"))}
    if only is not None:
        specs &= only
        eps = [d for d in eps if d["spec"]["id"] in specs]
    c, reasons, kept = collections.Counter(), collections.Counter(), set()
    for d in eps:
        sp = d["spec"]
        if sp.get("round", 0) > 1:
            continue
        rr = pf.reject_reason(d, tok)
        ok = pf.accept(d, tok)
        if ok:
            kept.add(sp["id"])
        elif rr is None:
            reply = pf.stream_text(d, tok, "reply")
            a = d.get("box_answer") if d.get("box_answer") is not None else stream_answer([reply], "gsm8k")
            c["rejected_uncorrected_answer" if pf._same_answer_any(a, sp.get("gold_old")) else "rejected_answer_other"] += 1
        if sp.get("round", 0) == 0:
            c["first"] += 1
            reasons[rr or ("accepted" if ok else "answer")] += 1
            th, rp = pf.stream_text(d, tok, "think"), pf.stream_text(d, tok, "reply")
            c["third_person"] += pf.reply_third_person(rp)
            c["cue_leak"] += pf.cue_leak(rp) or pf.cue_leak(th)
            c["not_ack"] += rr == "correction_not_acknowledged"
    n = max(1, c["first"])
    return dict(specs=len(specs), specs_kept=len(kept), keep=round(len(kept) / max(1, len(specs)), 3),
                first_candidates=c["first"], third_person_pct=round(100 * c["third_person"] / n, 1),
                not_ack_pct=round(100 * c["not_ack"] / n, 1), cue_leaks=c["cue_leak"],
                rejected_uncorrected_answer=c["rejected_uncorrected_answer"],
                rejected_answer_other=c["rejected_answer_other"], first_reasons=dict(reasons.most_common()))


def main(out, cue, base):
    from transformers import AutoTokenizer
    import rtstream.p2_filter as pf
    from smodel.rl.episodes import stream_answer
    tok = AutoTokenizer.from_pretrained(rtpaths.runs("rt_base_markers"))
    a, b = stats(cue, tok, pf, stream_answer), stats(base, tok, pf, stream_answer)
    shared = ({s["id"] for s in json.load(open(f"{cue}/specs.json"))}
              & {s["id"] for s in json.load(open(f"{base}/specs.json"))})
    a2, b2 = stats(cue, tok, pf, stream_answer, shared), stats(base, tok, pf, stream_answer, shared)
    ok = a["third_person_pct"] <= 10 and a["not_ack_pct"] <= b["not_ack_pct"] and a["keep"] >= 0.29 and a["cue_leaks"] == 0
    rep = dict(cue=a, baseline=b, shared_ids=len(shared), cue_shared=a2, baseline_shared=b2, passed=ok)
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps(rep, indent=1))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
