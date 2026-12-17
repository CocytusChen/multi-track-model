"""Pre-split claims in CF eval records and in layout E training traces.

A claim is an answer statement on the output stream before the split (thinking excluded). Two detectors:
  cur       the eval's own: stream_answer on the pre-split output (r["answer_pre_split"]); for SQuAD it falls back to
            the first bold span and then to the last output line, so any output counts (an upper bound)
  explicit  an explicit statement only: rescore_last.last_payload ("answer is **X**", \\boxed{X}, "Final answer: X")
            or eval.latency.extract_answer ("answer is X", "final answer X", \\boxed), per line, or a "Final Answer"
            header line followed by the answer on the next line (since 31 Oct; earlier numbers were undercounts);
            abstentions ("The answer is unknown / not available yet") do not count
The final answer keeps the eval's extraction (fallbacks included).

records  python -m analysis.sa.claims records GROUPS RECORDS [RECORDS ...]
  All episodes of the file (every branch set). T7 groups are split by position: endq (the whole question before the
  split; a claim is justified by the visible input, and the question is whether it is dropped after the event) and
  mid (the question's last sentence comes after the split; a claim is an unjustified commitment). Per position: claim
  rate (cur, explicit); unjustified = an explicit claim before the round that completes the question (one rule for every kind; endq: before round p, layout E records only; mid: every pre-split claim); discard = among claims v != a_tgt, final answer != v; reuse = among claims v == a_tgt, final
  answer == v (cf_metrics definitions; T7 with the cur claim, SQuAD with the explicit one).
train    python -m analysis.sa.claims train TRACES [TRACES ...]
  Layout E training traces (dep = round): a claim is an explicit statement in the output segments of the rounds
  before the split. Split: plain math, the last input round (before the end of input); events, the group's p (the
  rounds before the event); classes plain / endq (o1_endq, null_endq) / mid (o1_mid, null_mid) / after_answer (o3,
  null_o3: the question is complete before the event, so a claim there is expected). unjustified: an explicit claim
  before the round that completes the question (plain and mid: the last input round; endq: round p; O3: the round
  before the event).
"""

from __future__ import annotations

from rtstream import paths as rtpaths

import collections
import json
import os
import re
import sys

from analysis.interaction.rescore_last import last_payload
from smodel.eval.latency import extract_answer
from smodel.rl.episodes import same_answer


ABSTAIN = re.compile(r"(?i)\b(unknown|unavailable|not (yet )?(available|provided|given|specified|known|clear|"
                     r"determined|mentioned|stated|possible)|(cannot|can.t|unable to) be (determined|answered|found)|undefined|"
                     r"insufficient|incomplete|missing|pending|undetermined|unclear|n/?a|none|no answer)\b")


HEADER = re.compile(r"(?i)^\W*final answer\W*$")  # "**Final Answer:**", "### Final Answer" on a line of its own


def _payload(line: str) -> str | None:
    v = last_payload(line) or extract_answer(line)
    if v and re.search(r"[A-Za-z0-9]", v) and v.strip().lower() != "x" and not ABSTAIN.search(v):  # no placeholders
        return v
    return None


def explicit(text: str) -> str | None:
    """The last explicit answer statement that is not an abstention ("The answer is unknown / not available yet"),
    line by line. A "Final Answer" header on a line of its own states the next non-empty line (the
    L2s teachers write "**Final Answer:**" and the answer below it); that line counts as stated even without an
    answer pattern."""
    best = None
    lines = (text or "").splitlines()
    for i, line in enumerate(lines):
        if HEADER.match(line.strip()):
            nxt = next((x.strip() for x in lines[i + 1:] if x.strip()), None)
            if nxt and not HEADER.match(nxt):
                v = _payload(nxt) or _payload("Final answer: " + nxt.strip("*$ -"))
                best = v or best
            continue
        best = _payload(line) or best
    return best


def _pct(a, b):
    return round(100 * a / b, 1) if b else None


def score_records(groups: dict, records: list[dict]) -> dict:
    c = collections.Counter()
    for r in records:
        if r.get("a_tgt") is None:
            continue
        g = groups[r["group"]]
        task = r.get("task", "gsm8k")
        pos = g.get("pos", "all")
        pre = "\n".join(t["out"] for t in r["turns"][: r["split"]] if t["out"])
        cur, exp = r["answer_pre_split"], (explicit(pre) if pre else None)
        c[f"{pos}_n"] += 1
        c[f"{pos}_cur"] += cur is not None
        c[f"{pos}_exp"] += exp is not None
        if pos == "endq" and r["split"] == g["p"]:  # unjustified: an explicit claim before round p (the round that
            # completes the question); layout E only: a layout C record has one pre-split turn with no round boundaries
            early = "\n".join(t["out"] for t in r["turns"][: g["p"] - 1] if t["out"])
            v_early = explicit(early) if early else None
            c[f"{pos}_unjust_n"] += 1
            c[f"{pos}_unjust"] += v_early is not None
            c[f"{pos}_unjust_ok"] += v_early is not None and same_answer(v_early, r["a_tgt"], task)
        elif pos == "mid":
            c[f"{pos}_unjust_n"] += 1
            c[f"{pos}_unjust"] += exp is not None
            c[f"{pos}_unjust_ok"] += exp is not None and same_answer(exp, r["a_tgt"], task)
        v = exp if task == "squad" else cur
        if v is None:
            continue
        if same_answer(v, r["a_tgt"], task):
            c[f"{pos}_reuse_n"] += 1
            c[f"{pos}_reuse"] += same_answer(r["answer"], v, task)
        else:
            c[f"{pos}_discard_n"] += 1
            c[f"{pos}_discard"] += not same_answer(r["answer"], v, task)
    row = {}
    for pos in sorted({k.rsplit("_", 1)[0] for k in c if k.endswith("_n") and "_" not in k[:-2]}):
        n = c[f"{pos}_n"]
        row[pos] = dict(n=n, claim=_pct(c[f"{pos}_cur"], n), claim_explicit=_pct(c[f"{pos}_exp"], n),
                        unjustified=_pct(c[f"{pos}_unjust"], c[f"{pos}_unjust_n"]),
                        unjust_correct=_pct(c[f"{pos}_unjust_ok"], c[f"{pos}_unjust"]),  # share of the unjustified
                        # (pre-completion) explicit claims that equal the target answer
                        claim_correct=_pct(c[f"{pos}_reuse_n"], c[f"{pos}_reuse_n"] + c[f"{pos}_discard_n"]),
                        discard=_pct(c[f"{pos}_discard"], c[f"{pos}_discard_n"]), n_discard=c[f"{pos}_discard_n"],
                        reuse=_pct(c[f"{pos}_reuse"], c[f"{pos}_reuse_n"]), n_reuse=c[f"{pos}_reuse_n"])
    return row


CLASS = dict(plain="plain", o1_endq="endq", null_endq="endq", o1_mid="mid", null_mid="mid", o3="after_answer",
             null_o3="after_answer")


def score_traces(path: str, groups: dict) -> dict:
    from smodel.trace import Trace
    c = collections.Counter()
    for l in open(path):
        d = json.loads(l)
        t = Trace.from_dict(d)
        op = d["source"].get("op", "plain")
        ins = t.inputs[0].segments
        split = groups[d["source"]["key"]]["p"] if op != "plain" else len(ins) - 1
        if op != "plain" and groups[d["source"]["key"]].get("after_answer"):
            split = len(ins) - 1  # O3: the question closes, then the event round
        outs = [(g.dep.get("user", 0), g.text) for g in t.outputs[0].segments if g.kind != "think"]
        pre = "\n".join(x for d_, x in outs if d_ <= split)
        k = CLASS.get(op, op)
        q = {"plain": len(ins), "mid": len(ins), "endq": split, "after_answer": len(ins) - 1}[k]
        early = "\n".join(x for d_, x in outs if d_ < q)  # rounds before the one that completes the question
        c[f"{k}_n"] += 1
        c[f"{k}_claim"] += explicit(pre) is not None if pre else False
        c[f"{k}_unjust"] += explicit(early) is not None if early else False
    return {k[:-2]: dict(n=c[k], claim_explicit=_pct(c[k[:-2] + "_claim"], c[k]),
                         unjustified=_pct(c[k[:-2] + "_unjust"], c[k])) for k in sorted(c) if k.endswith("_n")}


def main():
    mode = sys.argv[1]
    if mode == "records":
        groups = {g["id"]: g for g in map(json.loads, open(sys.argv[2]))}
        for p in sys.argv[3:]:
            print(json.dumps(dict(records=p, **score_records(groups, [json.loads(l) for l in open(p)]))))
    else:
        S = rtpaths.root()
        groups = {g["id"]: g for g in map(json.loads, open(f"{S}/data/cf/events_train/groups.jsonl"))}
        for p in sys.argv[2:]:
            print(json.dumps(dict(traces=p, **score_traces(p, groups))))


if __name__ == "__main__":
    main()
