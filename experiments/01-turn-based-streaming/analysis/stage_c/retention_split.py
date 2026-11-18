"""Split retention scores into timing and knowledge parts (LoRA bridge cells).

Every episode of a pause_probe set falls in one class, in this order:
  preC      a reply before the question-completing round (scored 0 by the structural rule)
  no_reply  no reply within K_max after the true end
  wrong     a reply in time whose graded answer is wrong
  correct
Reported per cell, set and prompt: the four shares, the official score, and the answered accuracy
correct / (correct + wrong), i.e. accuracy given an in-time answer (the "knowledge" reading).
Grading: acc_struct for GSM8K / T7 / SQuAD (whole-stream final answer); acc_post (the first reply after the end) for
IFEval / ifeval1 / MATH500.
Usage: python -m analysis.stage_c.retention_split SETS RUN_DIR [RUN_DIR ...]
       SETS comma-separated, e.g. gsm8k,t7,ifeval,ifeval1 (vLLM venv: lm-eval) or math500 (training venv: math_verify);
       RUN_DIR relative to $TURNSTREAM_ROOT/runs (e.g. sa_e_c12di/c_pause, sa_e_b2p/b2_pause)
"""

from __future__ import annotations

import os
import sys

from turnstream.eval import pause_probe as pp
from turnstream.paths import runs

_rows = []
_orig = pp.summarize


def _capture(rows, st, kmax=pp.K_END):
    _rows.append(rows)
    return _orig(rows, st, kmax)


pp.summarize = _capture


def split(d: str, st: str) -> dict:
    _rows.clear()
    s = pp.score_dir(d)
    rows = _rows[0]
    key = "acc_post" if st in ("ifeval", "ifeval1", "math500") else "acc_struct"
    c = dict(preC=0, no_reply=0, wrong=0, correct=0)
    for r in rows:
        if r["pre_completion"]:
            c["preC"] += 1
        elif r["delay"] is None:
            c["no_reply"] += 1
        elif r.get(key):
            c["correct"] += 1
        else:
            c["wrong"] += 1
    n = len(rows)
    out = {k: round(100 * v / n, 1) for k, v in c.items()}
    out["answered_acc"] = round(100 * c["correct"] / max(1, c["correct"] + c["wrong"]), 1)
    out["score"] = s.get(key)
    out["n"] = n
    return out


def main():
    try:
        from langdetect import DetectorFactory
        DetectorFactory.seed = 0
    except ImportError:
        pass
    sets = sys.argv[1].split(",")
    R = runs()
    print("run\tprompt\tset\tn\tscore\tcorrect\twrong\tno_reply\tpreC\tanswered_acc")
    for d in sys.argv[2:]:
        for p in ("livemind_tp", "default_p"):
            for st in sets:
                path = f"{R}/{d}/{p}_{st}"
                if not os.path.exists(path + "/records.jsonl"):
                    continue
                o = split(path, st)
                print("\t".join(str(x) for x in (d, p, st, o["n"], o["score"], o["correct"], o["wrong"], o["no_reply"],
                                                o["preC"], o["answered_acc"])), flush=True)


if __name__ == "__main__":
    main()
