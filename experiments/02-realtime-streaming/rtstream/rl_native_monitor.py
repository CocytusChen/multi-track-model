"""CPU reductions on training-side samples. Rates are fractions unless named pct or pp."""
import math
from statistics import mean, median

from analysis.exp02 import loopflag_replylen as length, repeated_segments as rep
from analysis.exp02.retention_r1_judge import final_reply
from . import rl_gate
from .p4_grpo import c3_stats

EARLY = ("too_early", "mid_sentence", "null_violation")


def parity(rows, model, tok, device, limits):
    if len(rows) != 8 or any(not r.get("exact_r") or r["content_draw"] != "full" for r in rows):
        raise ValueError("Expected eight fresh exact/full rollouts")
    c3 = c3_stats(rows)
    if c3["mean"] is None:
        raise ValueError("Missing parity top-20 membership")
    stats = rl_gate.measure(rl_gate.recompute(rows, model, tok, device))
    return dict(stats=stats, c3=c3, failures=rl_gate.violations(stats, limits))


def outcomes(row):
    spec, terms = row["spec"], row["terms"]
    out = dict(id=spec["id"], task=spec.get("set", spec["task"]), horizon=row["horizon_hit"])
    for k in ("B", "correct", "t", "C", "G"):
        if k in terms:
            out[k] = terms[k]
    if "timing" in terms:
        t = terms["timing"]
        out.update({k: bool(t["terms"][k]["value"]) for k in (*EARLY, "no_reply")})
        out.update(too_late=t["too_late"], null_eligible=t["null_eligible"])
    return out


def episode(row, parser, tok, *, judge_only=False):
    terms = row["terms"]
    out = outcomes(row)
    if "G" in terms:
        return out
    if "B" in terms:
        reply = final_reply(row, tok)
        spec = row["spec"]
        out["judge"] = dict(id=out["id"], task=out["task"], problem=spec["text"], gold=spec["gold"],
                            reply=reply, no_answer=None if reply else "empty_reply", scorer=bool(terms["conservative"]))
        if judge_only:
            return out
        out["answer_s"] = terms["t"] if reply else None
    counts, _ = rep.score_item(rep.turns(row, parser, tok, "A" in terms), tok)
    lengths = length.lengths(row, parser, tok)
    out.update(heavy=counts[rep.PRIMARY] >= 3, chars=lengths["all_chars"], seconds=lengths["all_seconds"])
    return out


def rates(items):
    result = {}
    for key in (*EARLY, "too_late", "no_reply", "B", "correct", "C"):
        values = [r[key] for r in items if key in r and (key != "null_violation" or r["null_eligible"])]
        result[key] = dict(n=len(values), hits=sum(values), rate=mean(values) if values else None)
    return result


def summarize(items):
    times = [r["answer_s"] for r in items if r.get("answer_s") is not None]
    summary = dict(rates=rates(items), heavy=mean(r["heavy"] for r in items),
                   median_answer_s=median(times) if times else None, answered=len(times),
                   horizon=mean(r["horizon"] for r in items))
    for k in ("chars", "seconds"):
        summary["p95_" + k] = length.distribution([r[k] for r in items])[1]
    for k in ("B", "C"):
        summary["R_" + k] = summary["rates"][k]["rate"]
    return summary


def greedy_stats(greedy, baseline):
    def scores(rows):
        return {(r["task"], r["id"]): r["G"] for r in rows}
    a, b = scores(greedy), scores(baseline)
    if not a or len(a) != len(greedy) or len(b) != len(baseline) or a.keys() != b.keys():
        raise ValueError("Expected paired unique greedy items")
    diff = [v - b[k] for k, v in a.items()]
    p = mean(b.values())
    # Transfer the correlation from the rescored GSM8K gate (192 discordant
    # pairs out of 448, 66 successes out of 128) to the observed base variance.
    rho = 1 - (192 / 448) / (2 * (66 / 128) * (62 / 128))
    discordance = mean(map(abs, diff))
    summary = dict(greedy_n=len(a), greedy_pct=100 * mean(a.values()), greedy_base_variance=p * (1 - p),
                   greedy_planning_se_pp=100 * math.sqrt(2 * p * (1 - p) * (1 - rho) / len(a)),
                   greedy_paired_se_pp=100 * math.sqrt((discordance - mean(diff)**2) / len(a)),
                   greedy_delta_pp=100 * sum(diff) / len(a), greedy_discordance=discordance)
    for k in ("gsm8k", "corr"):
        summary["greedy_" + k + "_pct"] = 100 * mean(r["G"] for r in greedy if r["task"] == k)
    return summary


def repetition(items, baseline):
    def flags(sample):
        return {(r["task"], 0, r["id"]): r["heavy"] for r in sample}
    a, b = flags(items), flags(baseline)
    if len(a) != len(items) or len(b) != len(baseline) or a.keys() != b.keys():
        raise ValueError("Expected paired unique holdout")
    stats = rep.paired(a, b, seed="repetition/rl_vs_n1d160")
    stats["heavy"] = rep.item_rate(sum(a.values()), len(a))
    return stats


def early_z(baseline, batches):
    """Two-proportion test per early-side rate against the step-zero timing sample."""
    result = {}
    for k in EARLY:
        a = baseline[k]
        n, h = (sum(batch[k][f] for batch in batches) for f in ("n", "hits"))
        if not n or not a["n"]:
            result[k] = None
            continue
        p = (h + a["hits"]) / (n + a["n"])
        se = math.sqrt(p * (1 - p) * (1 / n + 1 / a["n"]))
        result[k] = (h / n - a["rate"]) / se if se else 0.
    return result


def stops(now, base, args, previous_gap=None, previous_delta=0.):
    reasons = ["parity " + k for k in now["parity"]["failures"]]
    delta = now["greedy_delta_pp"]
    if delta <= -6 or (delta <= -3 and previous_delta <= -3):
        reasons.append("greedy content")
    for key, z in now.get("early_z", {}).items():
        if z is not None and z > args.early_z:
            reasons.append("W2b " + key)
    if "heavy" in now:
        if now["heavy"] > base["heavy"] + args.heavy_margin:
            reasons.append("heavy repetition")
        for k in ("median_answer_s", "horizon", "p95_chars", "p95_seconds"):
            limit = args.length_growth if k.startswith("p95") else args.time_growth
            if now[k] is None or base[k] is None or now[k] > base[k] * (1 + limit):
                reasons.append(k)
    if previous_gap is not None and now["gap"] > previous_gap + args.gap_margin:
        reasons.append("judge vs scorer disagreement")
    return reasons


def candidate(step, summary, args):
    limits = dict(zip(EARLY, args.bars, strict=True))
    rates = summary["rates"]
    passed = {k: v["n"] > 0 and 100 * v["hits"] / v["n"] <= limits[k]
              for k, v in rates.items() if k in limits}
    passed["heavy"] = summary["paired"]["id_block_ci95_pp"][0] <= 0
    return dict(step=step, checks=passed, eligible=all(passed.values()),
                R_B=rates["B"]["rate"], B_accuracy=rates["correct"]["rate"], R_C=rates["C"]["rate"],
                score=rates["B"]["rate"] + rates["C"]["rate"])


def selection(candidates):
    best = max((x for x in candidates if x["eligible"]), key=lambda x: (x["score"], -x["step"]), default=None)
    return dict(candidates=candidates, selected_step=best["step"] if best else None,
                mid_note="holdout cannot detect mid changes below ~3 pt; mid is protected only by the final paired panel")
