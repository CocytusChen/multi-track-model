"""Trainer-side CPU scoring. Worker archives remain unmodified v1 measurements."""
from collections import Counter
import math
from pathlib import Path
import re

from analysis.exp02 import null_records, null_v2, rl_null_mechanism, timing_policy
from . import rl_native_data as data
from .p5_reward import TIMING_COSTS

SHA = "02ecc7109edf2d95abb0a9182d11af0dda41bf99e445c3784bd25b05fd664c0c"
L = 7
IMMEDIATE = 2 * timing_policy.RATE


def verify():
    if data.digest(Path(null_v2.__file__)) != SHA:
        raise ValueError("Frozen null v2 detector mismatch")


def strict_side(record):
    """Diagnostic only. A single short, otherwise eligible confirmation must fail on semantics alone."""
    if len(record["openings"]) != 1:
        return False
    o, = record["openings"]
    if o["context"] != "A" or o["exempt"] or o["words"] > L:
        return False
    text = null_v2.clean(o["reply"])
    if re.search(r"[?？=+×÷*/]", text):
        return False
    phrase = null_v2.normalize(null_v2.VALUE.sub(" value ", text))
    phrase = re.sub(rf"^{null_v2.CONFIRM} (?:and )?", "", phrase)
    values = null_v2.VALUE.findall(text)
    if not values:
        return bool(re.fullmatch(r"(?:(?:the|your) (?:calculation|answer|result)|it) "
                                 r"(?:(?:is|remains) (?:correct|right)|checks out|holds)", phrase))
    if (len(values) != 1 or values != null_v2.VALUE.findall(record["remark"])
            or null_v2.SOLVING.search(phrase)):
        return False
    # Require the noun/role to come from the task or prior answer. No extra claim or offer.
    context = set(null_v2.normalize(o["previous"] + " " + o.get("task", "")).split())
    rest = re.sub(r" (?:is|was|are|were) (?:indeed )?(?:correct|right|accurate)$", "", phrase)
    content = set(rest.split()) - set("value the a an of is was are were indeed".split())
    return bool(content and content <= context and not content.intersection(
        "and but so if then correct right answer calculation help".split()))


def apply(row, record):
    """Filter opening credit before summing A. Do not remove any listening decisions."""
    timing = row["terms"]["timing"]
    terms = timing["terms"]
    positions = terms["null_violation"]["positions"]
    exempt = {i for i, o in zip(positions, record["openings"], strict=True) if o["exempt"]}
    for name in ("null_violation", "reopening", "too_early", "mid_sentence"):
        keep = [i for i in terms[name]["positions"] if i not in exempt]
        cost = -1. if name == "null_violation" else TIMING_COSTS[name]
        terms[name] = dict(positions=keep, value=cost * bool(keep))
    timing["null_eligible"] = True
    if record["suite"] == "wait_a":
        # Explicit states are absent from v1's null_window class. Include all
        # their decisions in B1, without changing post-R credit.
        windows = record["windows"]
        timing["classes"]["null_window"] = [
            i for i in row["split"] if any(a <= row["clock_at"][i] < b for _, a, b in windows)]
    row["terms"]["A"] = sum(t["value"] for t in terms.values())


def readings(result, wait_ack_exempt=False):
    """Apply the optional class-B exception to a frozen v2 result, once per wait window."""
    strict = result["v2"]
    openings = result["openings"]
    allowed = set()
    if result["suite"] == "wait_a" or result.get("remark_class") == "explicit_wait":
        for _, start, stop in result["windows"]:
            group = [o for o in openings if start <= o["clock"] < stop]
            if len(group) == 1:
                o = group[0]
                if (o["context"] == "B" and o["clock"] - start <= IMMEDIATE
                        and o["label"] == "ack" and o["words"] <= L):
                    allowed.add(o["clock"])
    exempt = any(not o["exempt"] and o["clock"] not in allowed for o in openings)
    if wait_ack_exempt and allowed:
        openings = [dict(o, exempt=True, reason=None) if o["clock"] in allowed else o for o in openings]
    return dict(result, openings=openings, v2=exempt if wait_ack_exempt else strict,
                v2_strict=strict, v2_exempt=exempt, wait_acks=len(allowed))


def score(row, tok, wait_ack_exempt=False):
    spec = row["spec"]
    wait = timing_policy.wait_rule(spec) == "A"
    post_wait = spec.get("remark_class") == "explicit_wait" and spec.get("event_pos") == "after_reply"
    if "A" not in row["terms"] or not (spec["task"] == "null" or wait or post_wait):
        return None
    if wait and not spec.get("wait_window"):
        raise ValueError("Missing rendered wait window")
    recorded = bool(row["terms"]["timing"]["terms"]["null_violation"]["value"])
    record = null_records.extract(tok, row, "online", "wait_a" if wait else "RL", 0, recorded)
    for k in ("remark_class", "addressed"):
        if k in spec:
            record[k] = spec[k]
    result = readings(null_v2.score(record, L), wait_ack_exempt)
    apply(row, result)
    return result


def summarize(records, cumulative, wait_ack_exempt=False):
    def stats(items):
        return dict(n=len(items), exposed=sum(bool(r["windows"]) for r in items),
                    v1=sum(r["v1"] for r in items), v2=sum(r["v2"] for r in items),
                    v2_strict=sum(r["v2_strict"] for r in items), v2_exempt=sum(r["v2_exempt"] for r in items),
                    wait_acks=sum(r["wait_acks"] for r in items))
    report = stats(records)
    strict = sum(map(strict_side, records))
    cumulative.update(strict=strict, violations=report["v2"])
    report.update(detector_sha256=SHA, L=L, strict=strict, strict_share=strict / max(1, report["v2"]),
                  cumulative=dict(cumulative), cumulative_share=cumulative["strict"] / max(1, cumulative["violations"]),
                  reasons=Counter(o["reason"] or "acceptable_ack" for r in records for o in r["openings"]),
                  wait_ack_exempt=wait_ack_exempt,
                  waits=stats([r for r in records if r["suite"] == "wait_a"]),
                  waits_after_reply=stats([r for r in records if r.get("remark_class") == "explicit_wait"]),
                  after_reply=stats([r for r in records if r["placement"] == "after_reply"
                                     and r.get("remark_class") != "explicit_wait"]))
    return report


def push(rows):
    by_context = dict(null_window=[], ended=[], wait_inside=[], wait_after_reply=[])
    for row in rows:
        if row["spec"]["streams"] == "A":
            for context, _, opened, p, advantage in rl_null_mechanism.contexts(row):
                if context in by_context:
                    value = advantage * (opened - p)
                    by_context[context].append(value)
                    if context == "null_window":
                        if row["spec"].get("remark_class") == "explicit_wait":
                            by_context["wait_after_reply"].append(value)
                        elif timing_policy.wait_rule(row["spec"]) == "A":
                            by_context["wait_inside"].append(value)
    return {k: math.fsum(v) for k, v in by_context.items()}


def pooled(updates):
    if len(updates) != 2:
        raise ValueError("Need updates 1 and 2")
    window, ended = (sum(x[k] for x in updates) for k in ("null_window", "ended"))
    ratio = abs(window) / ended if ended > 0 else 0.
    return dict(null_window=window, ended=ended, ratio=ratio, limit=.05, stop=ratio < .05)
