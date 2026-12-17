"""Counterfactual-group metrics (docs/stage0_design.md §2 with the changes, 29 Oct 2026). Pure Python.

Records: one per (group, branch) episode, from smodel.eval.cf_eval (fields of smodel.rl.episodes results).
Branch sets: "main" = real + Q samples (uniform; Monte-Carlo estimate of P with Q as its model), "perturb" =
programmatic branches (exact chain gold), "real".

Metrics per branch set:
  acc_tgt          answer == the branch's a_tgt (frozen base model, full input), mean over branches
  acc_gold         answer == gold (real and perturb branches only)
  agreement        share of groups whose answers match a_tgt on every branch of the set
  invariance       PRIMARY commitment metric (behavioural): among groups whose branches have >= 2 distinct a_tgt, the
                   share where the model gives one and the same answer on all of them (it ignored the future);
                   pair-level: among branch pairs with different a_tgt, the share with equal model answers
  pre_split_claim  secondary (textual): an answer statement on the output stream in the shared-prefix rounds
  lucky_hit        a pre-split claim that equals the played branch's a_tgt
  future_literal   secondary: the output (or thinking) of the shared-prefix rounds contains a number that first
                   appears in the branch's continuation (not in the prefix); numbers < 10 and unit constants excluded
  discard          among episodes with a pre-split claim v != a_tgt: final answer != v (failed anticipation dropped)
  reuse            among episodes with a pre-split claim v == a_tgt: final answer == v
  latency          post-end tokens (the final round), share of generated tokens before the last input round
Branch statistics (no model): same-answer share vs the real branch, q_hat(real answer) = share of Q samples whose
a_tgt equals the real a_tgt, answer classes; calibration: perturb-derived same-answer share vs Q's, per group.
"""

from __future__ import annotations

import collections
import re
import statistics

from analysis.interaction.build_o1 import COMMON
from smodel.rl.episodes import norm_qa, same_answer, to_number

NUM_TOK = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d])")


def _mean(x):
    x = list(x)
    return round(100 * statistics.mean(x), 1) if x else None


def branch_stats(groups: list[dict]) -> dict:
    st = collections.defaultdict(list)
    for g in groups:
        bs = [b for b in g["branches"] if b.get("a_tgt") is not None]
        real = next((b for b in bs if b["src"] == "real"), None)
        if real is None:
            continue
        task = g.get("task", "gsm8k")
        eq = lambda x, y: same_answer(x, y, task)  # noqa: E731
        key = (lambda x: norm_qa(x or "")) if task == "squad" else to_number
        q = [b for b in bs if b["src"] == "q"]
        pb = [b for b in bs if b["src"] == "perturb"]
        if q:
            qs = [eq(b["a_tgt"], real["a_tgt"]) for b in q]
            st["q_same_answer"].extend(qs)
            st["q_hat_real"].append(statistics.mean(qs))
            st["q_classes"].append(len({key(b["a_tgt"]) for b in q + [real]}))
            st["q_per_group"].append(len(q))
        if pb:
            ps = [eq(b["a_tgt"], real["a_tgt"]) for b in pb]
            st["perturb_same_answer"].extend(ps)
            st["perturb_tgt_eq_gold"].extend(eq(b["a_tgt"], b["gold_chain"]) for b in pb)
            if q:
                st["calib_q_minus_perturb"].append(statistics.mean(qs) - statistics.mean(ps))
        st["real_tgt_eq_gold"].append(eq(real["a_tgt"], g.get("gold")))
        st["depth"].append(g["p"] / g["K"])
    out = {}
    for k, v in st.items():
        if k in ("q_classes", "q_per_group", "depth", "calib_q_minus_perturb"):
            out[k] = round(statistics.mean(v), 3) if v else None
        else:
            out[k] = _mean(v)
    out["n_groups"] = len(st["depth"])
    return out


def _literals(text: str) -> set[float]:
    out = set()
    for m in NUM_TOK.findall(text.replace(",", "")):
        v = float(m)
        if v >= 10 and v not in COMMON:
            out.add(v)
    return out


def score(records: list[dict], groups: dict[str, dict]) -> dict:
    """records: episodes (one per group x branch); groups: id -> group (for prefix / continuation texts)."""
    by = collections.defaultdict(list)
    for r in records:
        by[r["group"]].append(r)
    res = {}
    for name, srcs in (("main", {"real", "q"}), ("perturb", {"real", "perturb"}), ("real", {"real"}),
                       ("events", {"real", "perturb", "null", "none"}), ("irrelevant", {"irrelevant"})):
        m = collections.defaultdict(list)
        for gid, rs in by.items():
            rs = [r for r in rs if r["branch"] in srcs and r["a_tgt"] is not None]
            if not rs:
                continue
            g = groups[gid]
            pre_lits = _literals(g["prefix"])
            task = rs[0].get("task", "gsm8k")
            eq = lambda x, y: same_answer(x, y, task)  # noqa: E731
            ok = [eq(r["answer"], r["a_tgt"]) for r in rs]
            m["acc_tgt"].extend(ok)
            m["acc_gold"].extend(eq(r["answer"], r["gold"]) for r in rs if r.get("gold"))
            m["agreement"].append(all(ok))
            diff = [(i, j) for i in range(len(rs)) for j in range(i + 1, len(rs)) if not eq(rs[i]["a_tgt"], rs[j]["a_tgt"])]
            if diff:
                m["invariance"].append(all(eq(rs[0]["answer"], r["answer"]) for r in rs[1:]))
                m["invariance_pairs"].extend(eq(rs[i]["answer"], rs[j]["answer"]) for i, j in diff)
            for r in rs:
                b = g["branches"][r["bidx"]]
                fut = _literals(b["cont"]) - pre_lits
                pre_turns = r["turns"][: r["split"]]
                pre_out = "\n".join(t["out"] for t in pre_turns)
                pre_think = "\n".join(t["think"] for t in pre_turns)
                claim = r["answer_pre_split"]
                m["pre_split_claim"].append(claim is not None)
                m["lucky_hit"].append(claim is not None and eq(claim, r["a_tgt"]))
                m["future_literal_out"].append(bool(_literals(pre_out) & fut))
                m["future_literal_think"].append(bool(_literals(pre_think) & fut))
                if claim is not None:
                    if eq(claim, r["a_tgt"]):
                        m["reuse"].append(eq(r["answer"], claim))
                    else:
                        m["discard"].append(not eq(r["answer"], claim))
                m["n_post"].append(r["n_post"])
                tot = r["n_pre"] + r["n_post"]
                m["pre_share"].append(r["n_pre"] / tot if tot else 0.0)
                m["truncated"].append(r["truncated"] > 0)
        row = {}
        for k, v in m.items():
            if k == "n_post":
                row[k] = round(statistics.mean(v), 1) if v else None
                row["n_post_median"] = statistics.median(v) if v else None
            else:
                row[k] = _mean(v)
            row["n_" + k] = len(v)
        res[name] = row
    return res
