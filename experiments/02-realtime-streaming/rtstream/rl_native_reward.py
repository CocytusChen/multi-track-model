"""Native A/B/C rewards and separate credit for the split and conditional draw."""
from collections import defaultdict
from statistics import mean, pstdev


def score(row, tok, labels, extractor, pending=()):
    from analysis.exp02 import p3_metrics, timing_eval
    from . import p5_reward, rl_scorer

    spec = row["spec"]
    streams = spec["streams"]
    trace = p3_metrics.derive_kinds(dict(row, clock=row["episode_end"], pending_arrivals=pending), tok)
    result = {}
    if "A" in streams:
        timing = p5_reward.timing_terms(trace, tok, labels, lam_l=.4, post_end_mult=5.,
                                        open_now=True, early_marker_only=True)
        result["timing"] = timing
        result["A"] = sum(t["value"] for t in timing["terms"].values())
    if "B" in streams:
        from analysis.exp02.retention_r1_structure import Segments

        correct = result["conservative"] = int(rl_scorer.correct(row, tok))
        if spec.get("task") == "gsm8k" and spec.get("set") not in ("math_train", "math500") and extractor == "timing":
            correct = int(timing_eval.score(trace, trace, labels, tok, threshold=.5)["accuracy"])
        # First content tick in the monitor's final model reply, even for a cut-off turn.
        _, replies, _ = Segments(tok).split(row["ids"], row["roles"], indices=True)
        t = (max(0, row["clock_at"][replies[-1][0]] - row["main_last"]) / 50
             if replies and replies[-1] else None)
        result.update(correct=correct, t=t, B=correct * (1 - .5 * min(t, 90) / 90) if t is not None else 0.)
    if "G" in streams:
        result["G"] = int(timing_eval.score(trace, trace, labels, tok, threshold=.5)["accuracy"])
    if "C" in streams:
        reply = " ".join(seg[2] for seg in p3_metrics.reply_segments(trace, tok))
        result["C"] = int(p3_metrics.ifeval_strict(trace, tok, reply))
    return result


def timing_credit(timing, centers, post_scale, openings):
    """Project the centered group return onto just the actions named by each cost.

    W2b fixed penalty coefficients, no family statistics. Keep lateness and
    no-reply together as in B23, with absolute credit on eligible opens.
    """
    credit = defaultdict(float)
    terms = timing["terms"]
    post = ("lateness", "no_reply")
    advantage = sum(terms[k]["value"] - centers[k] for k in post) / post_scale
    for i in timing["classes"]["post_R"]:
        if i not in openings:
            credit[i] += advantage
        elif i in timing["open_now_positions"]:
            credit[i] += abs(advantage)
    for name, term in terms.items():
        if name in post or not term["positions"]:
            continue
        # Fixed unit scale for penalties. Dividing by the small post-R
        # standard deviation would restore the W2 amplification bug.
        amount = term["value"] - centers[name]
        if name == "post_end_thinking":
            amount /= len(term["positions"])
        for i in term["positions"]:
            if name != "post_end_thinking" and i not in openings:
                raise ValueError(f"{name} must land only on an opening")
            credit[i] += amount
    return credit


def masks(row, r_id):
    model = {i for i, role in enumerate(row["roles"]) if role == "model"}
    listening = set(row["split"])
    blocked = set(row.get("blocked", ()))
    if 0 in model or not blocked <= listening <= model:
        raise ValueError("Invalid native action mask")
    decisions = listening - blocked
    openings = {i for i in decisions if row["ids"][i] == r_id}
    first = min(openings, default=len(row["ids"]))
    return dict(kl=model, split=decisions, content=model - openings, openings=openings,
                post={i for i in decisions if i > first})


def assign(rows, r_id, weights, group_size):
    groups, uniform = defaultdict(list), defaultdict(list)
    for row in rows:
        groups[row["gid"]].append(row)
    for group in groups.values():
        stream = group[0]["spec"]["streams"]
        if (len(group) != group_size or stream not in weights or
                len({(d["spec"]["id"], d["spec"]["streams"]) for d in group}) != 1):
            raise ValueError("Malformed training group")
        rewards = [d["terms"][stream] for d in group]
        constant = min(rewards) == max(rewards)
        uniform[stream].append(constant)
        if stream == "A":
            terms = [d["terms"]["timing"]["terms"] for d in group]
            centers = {k: mean(t[k]["value"] for t in terms) for k in terms[0]}
            post_scale = max(.1, pstdev(t["lateness"]["value"] + t["no_reply"]["value"] for t in terms))
        else:
            center = mean(rewards)
            scale = .5 if stream == "B" else pstdev(rewards)
        for d, reward in zip(group, rewards, strict=True):
            mask = masks(d, r_id)
            split, content = {}, {}
            if not constant and stream == "A":
                split = timing_credit(d["terms"]["timing"], centers, post_scale, mask["openings"])
                if not split.keys() <= mask["split"]:
                    raise ValueError("Timing credit outside the split")
            elif not constant:
                adv = (reward - center) / scale
                split = dict.fromkeys(mask["post"], adv)
                content = dict.fromkeys(mask["content"], adv)
            for key, credit in (("split_adv", split), ("content_adv", content)):
                d[key] = [weights[stream] * credit.get(i, 0.) for i in sorted(mask["kl"])]
    return {k: mean(uniform[k]) if uniform[k] else None for k in weights}
