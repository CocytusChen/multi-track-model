"""Turn-state GRPO grammar, judgement loss and rollout monitoring."""

from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from .format import TS_IDS

UNMASKED, REPLY, AFTER_THOUGHT_JUDGEMENT, AFTER_OTHER_JUDGEMENT = range(4)


def grammar_at_tokens(ids, gen, markers):
    """Reconstruct the request grammar at each model token, ignoring intervening environment tokens."""
    grammar = [UNMASKED] * len(ids)
    mode, after = None, False
    stops = set(markers.stop)
    for pos, (token, generated) in enumerate(zip(ids, gen, strict=True)):
        if not generated:
            continue
        if after:
            grammar[pos] = AFTER_THOUGHT_JUDGEMENT if mode == markers.t else AFTER_OTHER_JUDGEMENT
        elif mode == markers.r:
            grammar[pos] = REPLY
        after = token in markers.judgements
        if token in (markers.t, markers.r):
            mode = token
        elif token in stops:
            mode = None
    return grammar


def judgement_ce(pair_logprobs, batch, n_tok, end_id):
    """Weighted pair CE in the same flat generated-token order and denominator as PG."""
    import torch

    positions, labels, weights = [], [], []
    offset = 0
    for row in batch:
        judgements = {j["pos"]: j for j in row["judgements"]}
        for i, generated in enumerate(row["gen"][1:], 1):
            if not generated:
                continue
            if i in judgements:
                j = judgements[i]
                positions.append(offset)
                labels.append(int(j["label"] == end_id))
                weights.append(j["weight"])
            offset += 1
    indices = torch.tensor(positions, dtype=torch.long, device=pair_logprobs.device)
    targets = torch.tensor(labels, dtype=torch.long, device=pair_logprobs.device)
    return -(pair_logprobs[indices, targets] * pair_logprobs.new_tensor(weights)).sum() / max(1, n_tok)


def calibrate_ce_weight(ratio, pg_norm, ce_norm, out):
    """Return the fixed weight and any step-0 bounds failure."""
    weight = ratio * pg_norm / ce_norm if ce_norm > 0 else None
    valid = weight is not None and math.isfinite(weight) and 0.01 <= weight <= 1.0
    result = dict(step=0, ts_ce_ratio=ratio, w_ts=weight, grad_norm_pg=pg_norm, grad_norm_ts_ce=ce_norm,
                  bounds=[0.01, 1.0])
    result = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in result.items()}
    if not valid:
        with (Path(out) / "ts_ce_bounds_stop.json").open("w") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    return result, not valid


def cap_hit_by_task(rows):
    """Cap-hit rate per pool task (stop rule 4 is per task, not per family)."""
    hits = defaultdict(list)
    for row in rows:
        task = row["task"] if "task" in row else row["spec"]["task"]
        hits[task].append(bool(row.get("model_token_cap_hit", False)))
    return {task: dict(n=len(values), hits=sum(values), rate=mean(values)) for task, values in hits.items()}


CAP_STOP_RATE = 0.15   # stop if any task's 5-step mean cap-hit rate exceeds this at 2 consecutive checks


def cap_hit_by_family(rows):
    from .p5_grpo import TASK_FAMILY

    hits = defaultdict(list)
    for row in rows:
        task = row["task"] if "task" in row else row["spec"]["task"]
        hits[TASK_FAMILY.get(task, task)].append(bool(row.get("model_token_cap_hit", False)))
    return {family: dict(n=len(values), hits=sum(values), rate=mean(values)) for family, values in hits.items()}


def judgement_stats(rows, markers=TS_IDS):
    cont, end = markers
    pre, post_after_cont, first_post, counts = [], [], [], []
    thinking = {"dolly": [], "gsm8k": []}
    for row in rows:
        judgements = row["judgements"]
        counts.append(len(judgements))
        prev, first = None, True
        for j in judgements:
            if j["label"] == cont:
                pre.append(j["token"] == end)
            else:
                if prev == cont:
                    post_after_cont.append(j["token"] == end)
                if first:
                    first_post.append(j["token"] == end)
                    first = False
            prev = j["token"]
        task = row["task"] if "task" in row else row["spec"]["task"]
        if task in thinking:
            thinking[task].append(row["post_end_think_tokens"])
    return dict(pre_end_end_rate=mean(pre) if pre else None, pre_end_judgements=len(pre),
                post_end_end_given_prev_cont=mean(post_after_cont) if post_after_cont else None,
                post_end_prev_cont=len(post_after_cont),
                first_post_end_is_end=mean(first_post) if first_post else None, rollouts_with_post_end=len(first_post),
                judgements_per_rollout=mean(counts) if counts else None,
                post_end_thinking_median={k: median(v) if v else None for k, v in thinking.items()},
                token_cap_by_family=cap_hit_by_family(rows), token_cap_by_task=cap_hit_by_task(rows))


def stop_check(history, step):
    """Check two consecutive non-overlapping five-step means against steps 0–4 (rules 1-2, from step 14), and the
    absolute per-task cap-hit rule (rule 4, > 15% at 2 consecutive checks, from step 9)."""
    if step < 9 or (step + 1) % 5:
        return None
    means = {}
    why = []
    prior_w, current_w = history[-10:-5], history[-5:]
    tasks = {t for row in prior_w + current_w for t in (row["ts"].get("token_cap_by_task") or {})}
    for task in sorted(tasks):
        rates = [[row["ts"]["token_cap_by_task"][task]["rate"] for row in w
                  if task in (row["ts"].get("token_cap_by_task") or {})] for w in (prior_w, current_w)]
        if not all(rates):
            continue
        prior, current = (mean(v) for v in rates)
        means[f"cap_hit_{task}"] = dict(previous=prior, current=current, limit=CAP_STOP_RATE)
        if prior > CAP_STOP_RATE and current > CAP_STOP_RATE:
            why.append(f"cap_hit_{task}")
    if step < 14:
        return dict(step=step, why=why, means=means) if why else None
    windows = (history[:5], prior_w, current_w)
    for metric, margin, factor in (("dolly_content_early", 0.10, 1), ("pre_end_end_rate", 0, 2)):
        values = [[row["ts"][metric] for row in window if row["ts"][metric] is not None] for window in windows]
        if not all(values):
            continue
        base, prior, current = (mean(v) for v in values)
        limit = base * factor + margin
        means[metric] = dict(baseline=base, previous=prior, current=current, limit=limit)
        if prior > limit and current > limit:
            why.append(metric)
    return dict(step=step, why=why, means=means) if why else None
