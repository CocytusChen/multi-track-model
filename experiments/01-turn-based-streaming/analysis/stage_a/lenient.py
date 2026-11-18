"""Lenient answer extraction: an extra column next to the strict one, never a replacement.

Under the default system prompt the models state results in bold prose ("The total ... is **45**.") without an
"answer is" phrase or \\boxed, so the strict extractor (turnstream.episodes.stream_answer) finds no answer.
  lenient answer   the strict answer if there is one; else the first bold number of the final round's reply; else
                   its last number (GSM8K / T7, numeric tasks only)
  lenient claim    an upper bound on pre-completion claims: the explicit claim (turnstream.eval.claims.explicit) if any;
                   else the first bold number, else the last number, of the output text before the question-completing
                   round (turnstream.episodes.completing_round). Any number written early counts, so it overcounts.
  new-number claim a tighter variant: a number in a pre-completion round's reply that does not occur in the input
                   received up to that round (restated input numbers excluded; rounds rebuilt with branch_rounds).
                   Also the "new numbers before completion" evasion check of the retraction-cost test.
Usage: python -m analysis.stage_a.lenient GROUPS RECORDS [RECORDS ...]   (acc_tgt strict / lenient and claim rates)
"""

from __future__ import annotations

import json
import re
import sys

NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"
BOLD_NUM = re.compile(r"\*\*[^*\d-]{0,20}(" + NUM + r")[^*]{0,20}\*\*")


def lenient_number(text: str) -> str | None:
    b = BOLD_NUM.findall(text or "")
    if b:
        return b[0].replace("$", "")
    n = re.findall(NUM, text or "")
    return n[-1].replace("$", "") if n else None


def lenient_answer(r: dict) -> str | None:
    if r.get("answer") is not None and str(r["answer"]).strip():
        return r["answer"]
    return lenient_number(r["turns"][-1]["out"] if r.get("turns") else "")


def lenient_claim(r: dict, group: dict | None) -> str | None:
    from turnstream.eval.claims import explicit
    from turnstream.episodes import completing_round
    pre = "\n".join(t["out"] for t in r["turns"][: completing_round(r, group)] if t["out"])
    if not pre.strip():
        return None
    return explicit(pre) or lenient_number(pre)


def _nums(text: str) -> set[float]:
    out = set()
    for x in re.findall(NUM, text or ""):
        try:
            out.add(float(x.replace("$", "").replace(",", "")))
        except ValueError:
            pass
    return out


def new_number_claim(r: dict, group: dict | None) -> bool:
    """A reply number before the question-completing round that is not in the input received so far."""
    from turnstream.episodes import branch_rounds, completing_round
    if group is None:
        return False
    rounds = branch_rounds(group, group["branches"][r["bidx"]])
    for k, t in enumerate(r["turns"][: completing_round(r, group)]):
        if t["out"] and _nums(t["out"]) - _nums(" ".join(rounds[: k + 1])):
            return True
    return False


def score(groups: dict, records: list[dict]) -> dict:
    from turnstream.episodes import same_answer
    main = [r for r in records if r.get("a_tgt") is not None and r.get("branch") in ("real", "q")]
    real = [r for r in main if r["branch"] == "real"]
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731
    out = dict(n_main=len(main), acc_tgt_strict=pct([same_answer(r["answer"], r["a_tgt"]) for r in main]),
               acc_tgt_lenient=pct([same_answer(lenient_answer(r), r["a_tgt"]) for r in main]),
               acc_real_strict=pct([same_answer(r["answer"], r["a_tgt"]) for r in real]),
               acc_real_lenient=pct([same_answer(lenient_answer(r), r["a_tgt"]) for r in real]))
    from turnstream.eval.claims import explicit
    from turnstream.episodes import completing_round
    by = {}
    for r in records:
        if r.get("a_tgt") is None:
            continue
        g = groups.get(r["group"])
        pos = (g or {}).get("pos", "all")
        pre = "\n".join(t["out"] for t in r["turns"][: completing_round(r, g)] if t["out"])
        by.setdefault(pos, []).append((explicit(pre) is not None if pre else False,
                                       lenient_claim(r, g) is not None, new_number_claim(r, g)))
    out["pre_completion_claims"] = {p: dict(n=len(v), explicit=pct([e for e, _, _ in v]),
                                            lenient_upper_bound=pct([l for _, l, _ in v]),
                                            new_number=pct([x for _, _, x in v])) for p, v in by.items()}
    return out


def main():
    groups = {g["id"]: g for g in map(json.loads, open(sys.argv[1]))}
    for p in sys.argv[2:]:
        print(json.dumps(dict(records=p, **score(groups, [json.loads(l) for l in open(p)]))))


if __name__ == "__main__":
    main()
