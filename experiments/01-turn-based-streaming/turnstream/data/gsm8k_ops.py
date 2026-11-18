"""GSM8K number substitution with re-execution of the calculator annotations (shared by the CF group builders and the
operator items), and the T7 candidate list.

For an item, pick a number N that occurs exactly once in the question (plain integer token) and as a literal in
the calculator annotations <<expr=result>>; substitute N' (small change that keeps every intermediate result a
non-negative integer where the original one was) and re-execute the annotation chain, propagating changed results.
The new answer is the propagated value of the final answer; items whose answer does not change are dropped.
GSM-Symbolic is not used (CC-BY-NC-ND: no derivatives; instances only, no templates).

T7 (mid-stream correction) items: the main entry writes these candidates for GSM8K test. The shipped item set
(data/gsm8k/t7/o1_items.jsonl, 300 items) was selected from them after an independent Qwen3-8B thinking-mode check
of the corrected problems, which is not part of this release (docs/data.md); the T7 builders read the shipped items.

Usage: python -m turnstream.data.gsm8k_ops --out o1_candidates.jsonl
"""

import argparse
import json
import re

NUM = re.compile(r"(?<![\d.,$])\d+(?![\d.,]\d)")  # plain integer token (not part of 1,000 / 2.5)
ANN = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
COMMON = {2, 3, 4, 5, 6, 7, 10, 12, 24, 30, 31, 52, 60, 100, 365, 1000}  # likely used as unit constants too


def fmt(x: float) -> str:
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else repr(x)


def safe_eval(expr: str) -> float | None:
    if not re.fullmatch(r"[\d.+\-*/() ]+", expr):
        return None
    try:
        return float(eval(expr, {"__builtins__": {}}, {}))
    except Exception:
        return None


def rerun(answer: str, mapping: dict[float, float]) -> tuple[dict[float, float], bool] | None:
    """Re-execute the annotation chain with old->new value substitutions; returns the extended mapping, or None if
    an expression cannot be evaluated or a result stops being a non-negative integer when it was one."""
    m = dict(mapping)
    used = False
    for expr, res in ANN.findall(answer):
        old = safe_eval(expr)
        if old is None:
            return None

        def sub(mo):
            nonlocal used
            v = float(mo.group(0))
            if v in m:
                used = True
                return fmt(m[v])
            return mo.group(0)

        new_expr = re.sub(r"\d+(?:\.\d+)?", sub, expr)
        new = safe_eval(new_expr)
        if new is None:
            return None
        if abs(old - round(old)) < 1e-9 and old >= 0 and (new < 0 or abs(new - round(new)) > 1e-9):
            return None
        if abs(new - old) > 1e-9:
            m[old] = new
    return m, used


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


def build(item: dict) -> dict | None:
    q, a = item["question"], item["answer"]
    final = a.split("####")[-1].strip().replace(",", "")
    try:
        gold = float(final)
    except ValueError:
        return None
    toks = [mo for mo in NUM.finditer(q)]
    counts = {}
    for mo in toks:
        counts[mo.group(0)] = counts.get(mo.group(0), 0) + 1
    ann_nums = {float(x) for e, _ in ANN.findall(a) for x in re.findall(r"\d+(?:\.\d+)?", e)}
    for mo in toks:
        n = int(mo.group(0))
        if counts[mo.group(0)] != 1 or n in COMMON or n < 2 or float(n) not in ann_nums:
            continue
        for n2 in (n + 1, n + 2, n - 1, n + 3, n - 2, 2 * n):
            if n2 < 1 or n2 == n or str(n2) in counts:
                continue
            r = rerun(a, {float(n): float(n2)})
            if r is None:
                continue
            m, used = r
            if not used or gold not in m or abs(m[gold] - round(m[gold])) > 1e-9 or m[gold] < 0:
                continue
            new_gold = m[gold]
            if new_gold == gold:
                continue
            q2 = q[: mo.start()] + str(n2) + q[mo.end():]
            sents = split_sentences(q)
            pos_char = 0
            s_idx = None
            for i, s in enumerate(sents):
                j = q.find(s, pos_char)
                if j <= mo.start() < j + len(s):
                    s_idx = i
                    break
                pos_char = j + len(s)
            return dict(N=n, N2=n2, question=q, question_corrected=q2, gold_orig=fmt(gold), gold_new=fmt(new_gold),
                        new_values=sorted({fmt(v) for v in m.values()}), n_sentences=len(sents), n_sentence_idx=s_idx,
                        correction=f"Sorry, I meant {n2} instead of {n}.")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")["test"]
    out, n = [], 0
    for i, ex in enumerate(ds):
        r = build(ex)
        if r is None:
            continue
        r["gsm8k_idx"] = i
        out.append(r)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    mid = sum(r["n_sentence_idx"] is not None and r["n_sentence_idx"] < r["n_sentences"] - 1 for r in out)
    print(json.dumps(dict(gsm8k_test=len(ds), candidates=len(out), mid_possible=mid)))


if __name__ == "__main__":
    main()
