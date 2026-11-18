"""RL arm comparison table (Stage C reports): per set, run and prompt (livemind_tp ; default_p), from pause_probe's
score_dir.
  gsm8k / t7          acc_struct
  general / qfirst*   acc_struct / preC / noR      (preC = pre_completion_reply, noR = no_reply)
  squad               acc_struct / preC
  ifeval              acc_post / preC
  ifeval1 / math500   acc_post
Usage: python -m analysis.stage_c.rl_compare RUN_DIR [RUN_DIR ...]
       SETS=math500 <training venv python> ...   (math_verify is in the training venv, lm-eval in the vLLM venv)
       (RUN_DIR relative to $TURNSTREAM_ROOT/runs, e.g. sa_c1dirl/c_pause_final; missing sets print "-")
"""

from __future__ import annotations

import os
import sys

from turnstream.eval import pause_probe as pp
from turnstream.paths import runs

SETS = os.environ.get("SETS", "").split(",") if os.environ.get("SETS") else ["gsm8k", "t7", "general", "squad", "ifeval", "ifeval1", "qfirst", "qfirst_textw", "math500"]
COLS = {"gsm8k": ["acc_struct"], "t7": ["acc_struct", "no_reply"], "general": ["acc_struct", "pre_completion_reply", "no_reply"],
        "squad": ["acc_struct", "pre_completion_reply"], "ifeval": ["acc_post", "pre_completion_reply"],
        "ifeval1": ["acc_post", "no_reply"], "qfirst": ["acc_struct", "pre_completion_reply", "no_reply"],
        "qfirst_textw": ["acc_struct", "pre_completion_reply", "no_reply"], "math500": ["acc_post", "no_reply"]}


def cell(d, st):
    v = []
    for p in ("livemind_tp", "default_p"):
        f = os.path.join(d, f"{p}_{st}")
        if not os.path.exists(os.path.join(f, "records.jsonl")) or not os.path.getsize(os.path.join(f, "records.jsonl")):
            v.append("-")
            continue
        s = pp.score_dir(f)
        v.append(" / ".join(f"{s[c]:.1f}" if s.get(c) is not None else "-" for c in COLS[st]))
    return " ; ".join(v)


def main():
    R = runs()
    runs = sys.argv[1:]
    print("| set (" + "; ".join("/".join(c.replace("pre_completion_reply", "preC").replace("no_reply", "noR")
                                         for c in COLS[s]) for s in SETS[:1]) + " ...) | " + " | ".join(runs) + " |")
    print("|---|" + "---|" * len(runs))
    for st in SETS:
        lab = "/".join(c.replace("pre_completion_reply", "preC").replace("no_reply", "noR").replace("acc_struct", "acc")
                       .replace("acc_post", "acc") for c in COLS[st])
        print(f"| {st} {lab} | " + " | ".join(cell(os.path.join(R, r), st) for r in runs) + " |", flush=True)


if __name__ == "__main__":
    main()
