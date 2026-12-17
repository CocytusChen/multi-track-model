"""Measures of a P2 run dir, first candidates (the numbers in p2_results.md v4.2 - v4.5):
  pass        filter acceptance (p2_filter.accept) per task, of the spec count; specs kept after resampling
  gold        gold accuracy over the surviving first candidates (v3_accuracy.correct), and over all specs with dropped
              episodes counted as not correct
  ack         corr episodes without an explicit acknowledgement of the correction (Exp 01 detector) after it arrived
  think       think tokens written before the main input's end, math vs dolly
  leftovers   unconditional answer announcements before the question ends (math), revise-cue echoes, template lines
  reasons     first rejection reason
Usage (vLLM venv): RT_V3=1 RT_V4=1 RT_ARM=A PYTHONPATH=. python analysis/exp02/clean_eval.py DIR [DIR ...] [--specs 300]  (specs in total; per task = specs / tasks present)
"""
from rtstream import paths as rtpaths

import collections
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(__file__))

S = rtpaths.root()


def main():
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer

    from analysis.interaction.ack import EXPLICIT_RE
    from rtstream.p2_clean import REVISE_ECHO_RE, announcements, conditional, sentences, thought_segments
    from rtstream.p2_filter import TEMPLATE_RE, accept, reject_reason
    from rtstream.teacher_rules import garble1
    from v3_accuracy import correct
    args = sys.argv[1:]
    n_specs = 300
    if "--specs" in args:
        k = args.index("--specs")
        n_specs = int(args[k + 1])
        del args[k:k + 2]
    tok = AutoTokenizer.from_pretrained(os.environ.get("RT_MODEL", f"{S}/runs/rt_base_markers"))

    def acked(d):
        ev = [a[0] for a in d["arrivals"] if a[1] == 1]
        if d["spec"].get("event_pos") == "inside":
            txt = tok.decode([t for t, k in zip(d["ids"], d["kinds"]) if k in ("think", "reply")])
        else:
            first = min(ev) if ev else None
            txt = tok.decode([t for t, k, c in zip(d["ids"], d["kinds"], d["clock_at"])
                              if k in ("think", "reply") and first is not None and c >= first])
        return bool(EXPLICIT_RE.search(txt))

    from rtstream import feature_stats as FS
    for d0 in args:
        FS.reset()
        rows = [json.loads(l) for l in open(os.path.join(d0, "episodes.jsonl"))]
        per_task = n_specs // max(1, len({d["spec"]["task"] for d in rows}))
        first = [d for d in rows if d["spec"].get("round", 0) == 0]
        kept = {d["spec"]["id"] for d in rows if accept(d, tok)}
        acc, gold = collections.defaultdict(list), collections.defaultdict(list)
        reasons, think = collections.Counter(), collections.Counter()
        left = collections.Counter(announcements=0, echoes=0, templates=0)
        ack = []
        for d in first:
            t = d["spec"]["task"]
            acc[t].append(accept(d, tok))
            reasons[reject_reason(d, tok) if d["done"] and not d["overlong"] else "unfinished"] += 1
            if not garble1(d["spec"]):
                gold[t].append(correct(d, tok)[0])
                if t == "corr":
                    ack.append(acked(d))
            ie = d["input_end"]
            last_main = max(a[0] for a in d["arrivals"] if a[1] == 0)
            think["dolly" if t == "dolly" else "math"] += sum(1 for k, c in zip(d["kinds"], d["clock_at"])
                                                              if k == "think" and ie is not None and c < ie)
            for seg in thought_segments(d):
                for pos, text in sentences(tok, seg, d["ids"]):
                    ms = announcements(text)
                    if t != "dolly" and ms and max(d["clock_at"][q] for q in pos) < last_main \
                            and not any(conditional(text, m) for m in ms):
                        left["announcements"] += 1
                    left["echoes"] += bool(re.search(REVISE_ECHO_RE, text, re.I))
                    left["templates"] += bool(re.search(TEMPLATE_RE, text, re.I))
        n_pass = sum(sum(v) for v in acc.values())
        out = dict(
            run=os.path.basename(d0.rstrip("/")), first_candidates=len(first),
            pass_pct=round(100 * n_pass / n_specs, 1), pass_by_task={t: sum(v) for t, v in acc.items()},
            specs_kept=len(kept),
            gold_survivors={t: round(100 * statistics.mean(v), 1) for t, v in gold.items()},
            gold_all_specs={t: round(100 * sum(v) / per_task, 1) for t, v in gold.items()},
            corr_not_acknowledged=f"{len(ack) - sum(ack)}/{len(ack)}",
            pre_end_think_tokens=dict(think), leftovers=dict(left), reasons=dict(reasons.most_common()))
        print(json.dumps(out))
        # applied counters of the filter features over this directory (rtstream.feature_stats)
        json.dump(FS.snapshot("filter", n_episodes=len(rows)), open(os.path.join(d0, "feature_stats_filter.json"), "w"),
                  indent=1)


if __name__ == "__main__":
    main()
