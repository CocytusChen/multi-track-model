"""Rescore T7/T8 interaction records and GSM8K math records by the LAST answer statement.

The default scorer (vendor math_verify on the last 12 lines) can pick up an earlier "final answer … X" mention.
That happens when a model writes lines about the answer-format block ("the final answer must be a single integer,
and 20 is an integer") before a later correction changes the answer. This rescorer takes the last occurrence of
"answer is **X**" / "\\boxed{X}" / "Final answer: X" and compares it numerically with the gold.

Usage: python -m analysis.interaction.rescore_last --eval_root $RTSTREAM_ROOT/data/t7/eval --models r2b r4 \
          --math RUN_DIR/eval_ms_dense_rho1.0/gsm8k.jsonl ...
"""

import argparse
import glob
import json
import os
import re

PAT = re.compile(r"answer is[:\s]*\**\s*\$?\s*(-?[\d,]*\.?\d+)|\\boxed\{\s*\$?(-?[\d,]*\.?\d+)|"
                 r"Final answer:\s*\$?\s*(-?[\d,]*\.?\d+)", re.I)


FA = re.compile(r"(?:^|\n)[ \t#*✅]*(?:final answer\**[ \t]*:?|answer\**[ \t]*:)", re.I)  # line-opening marker
NUM = re.compile(r"-?[\d,]*\.?\d+")
BOLD_NUM = re.compile(r"\*\*[^*\d]*?(-?[\d,]*\.?\d+)")


def _num(g: str) -> float | None:
    try:
        return float(g.replace(",", ""))
    except ValueError:
        return None


def last_answer(text: str) -> float | None:
    """Number of the last answer statement. A "Final answer" (or "Answer:") marker after the last PAT match whose payload PAT cannot
    read (base-style endings under the bare prompt: "### ✅ Final Answer:\nAngie is **8 years old**.", "Final Answer:
    **$130**") is read from its first content line: the first bold number, else the first number of a short line
    (<= 40 characters; a prose sentence is not read). The marker must open a line (so "The final answer must be a
    single integer, and 20 is ..." is not read); a payload with LaTeX commands is left to PAT. Texts without such a
    marker score as before."""
    text = text or ""
    ms = list(PAT.finditer(text))
    fa = list(FA.finditer(text))
    if fa and (not ms or fa[-1].start() > ms[-1].start()):
        rest = text[fa[-1].end():].lstrip(" :\t")  # keep "**": the bold payload
        line = next((x for x in rest.split("\n") if x.strip(" $*")), "")
        m = None if "\\" in line else (BOLD_NUM.search(line) or (NUM.search(line) if len(line) <= 40 else None))
        if m:
            return _num(m.group(1) if m.re is BOLD_NUM else m.group(0))
    if not ms:
        return None
    return _num(next(x for x in ms[-1].groups() if x))


PAT_STR = re.compile(r"answer is[:\s]*\*\*(.+?)\*\*|Final answer:\s*(.+)", re.I)


def last_payload(text: str) -> str | None:
    """Last answer payload as a string (MATH500): "answer is **X**", "\\boxed{X}" or "Final answer: X", whichever
    comes last."""
    from smodel.eval.math_eval import boxed_payload
    text = text or ""
    best, pos = None, -1
    for m in PAT_STR.finditer(text):
        best, pos = next(x for x in m.groups() if x), m.start()
    bi = text.rfind("\\boxed")
    if bi > pos:
        b = boxed_payload(text)
        if b is not None:
            best = b
    return best.strip() if best else None


def math_ok(payload: str | None, gold: str) -> bool:
    """MATH500: math_verify of a final-answer payload against the gold. The vendor mv_verify_pred parses the gold
    without math delimiters, which turns expression golds ("6r^2-4r-24", "1+2i") into a fragment and rejects correct
    answers; here the gold is parsed as $gold$ and the payload as given, as $payload$ and as \\boxed{payload}."""
    if payload is None:
        return False
    from math_verify import parse, verify
    payload = re.sub(r"√\s*(\d+|[a-zA-Z])", r"\\sqrt{\1}", payload).replace("π", "\\pi ")  # unicode math
    g = parse("$" + str(gold) + "$")
    return any(verify(g, parse(q)) for q in (payload, "$" + payload + "$", "\\boxed{" + payload + "}"))


def eq(v, gold) -> bool:
    try:
        return v is not None and abs(v - float(str(gold).replace(",", ""))) < 1e-6
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_root", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--items", default=None, help="dir with o1_items.jsonl and null_items.jsonl (default: eval_root/..)")
    ap.add_argument("--math", nargs="*", default=[])
    ap.add_argument("--math500", nargs="*", default=[], help="math500.jsonl files (math_verify on the last payload)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    idir = a.items or os.path.dirname(a.eval_root.rstrip("/"))
    items = {"o1": {json.loads(l)["id"]: json.loads(l) for l in open(f"{idir}/o1_items.jsonl")},
             "null": {json.loads(l)["id"]: json.loads(l) for l in open(f"{idir}/null_items.jsonl")}}
    res = {}
    for m in a.models:
        for d in sorted(glob.glob(f"{a.eval_root}/{m}/*/records.jsonl")):
            cond = d.split("/")[-2]
            its = items["null" if "null" in cond else "o1"]
            rs = [json.loads(l) for l in open(d)]
            ok = stale = none = 0
            for r in rs:
                it = its[r["id"]]
                v = last_answer(r["text"])
                none += v is None
                ok += eq(v, it["gold_new"])
                stale += eq(v, it["gold_orig"]) and not eq(v, it["gold_new"])
            n = len(rs)
            res[f"{m}/{cond}"] = dict(n=n, acc_last=100 * ok / n, stale_last=100 * stale / n, no_answer=100 * none / n,
                                      acc_default=100 * sum(r["ok"] for r in rs) / n)
    for p in a.math:
        rs = [json.loads(l) for l in open(p)]
        res[p] = dict(n=len(rs), acc_last=100 * sum(eq(last_answer(r["text"]), r["gold"]) for r in rs) / len(rs),
                      acc_default=100 * sum(bool(r["ok"]) for r in rs) / len(rs))
    if a.math500:
        for p in a.math500:
            rs = [json.loads(l) for l in open(p)]
            ok = 0
            for r in rs:
                ok += math_ok(last_payload(r["text"]), r["gold"])
            res[p] = dict(n=len(rs), acc_last=100 * ok / len(rs), acc_default=100 * sum(bool(r["ok"]) for r in rs) / len(rs))
    for k, v in res.items():
        print(f"{k:60s} " + " ".join(f"{kk}={vv:.1f}" if isinstance(vv, float) else f"{kk}={vv}" for kk, vv in v.items()))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
