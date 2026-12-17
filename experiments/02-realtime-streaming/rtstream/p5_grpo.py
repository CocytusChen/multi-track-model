"""Sampling, reporting and drift checks for streaming GRPO reward v6."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from statistics import mean, median, pstdev

from .p5_pool import CELL_SHARES, REMARK_CELLS
from .p5_reward import NO_ANSWER, NO_REPLY_TYPES, RESPONSE_TYPES, TIMING_CLASSES, TIMING_TERMS

TERM_KEYS = ("s_task", "s_event", "E_content", "E_stub", "L", "retract", "talkover")
REMARK_TYPES = tuple(remark for types in REMARK_CELLS.values() for remark in types)
REMARK_LENGTHS = ("1-2", "3-6", "7+")
REMARK_SIGNS = {"response": RESPONSE_TYPES, "no_reply": NO_REPLY_TYPES}
TASK_FAMILY = dict(dolly="dolly", gsm8k="math", corr="math", null="math", lmath="math")
MIN_ECONTENT_BATCH = 16
MIN_POST_END_BATCH = 16
FAMILY_STAT_KEYS = ("econtent_baseline", "adv_by_class", "silence_rate")
PRE_END_CLASSES = ("early_r", "pre_end_wait")
POST_END_CLASSES = ("post_end_wait", "post_end_r")
DECISION_CLASSES = (*PRE_END_CLASSES, *POST_END_CLASSES, "later")


class Sampler:
    def __init__(self, pool, rng, shares=None):
        self.rng = rng
        shares = CELL_SHARES if shares is None else shares
        cells = {k: [] for k in shares}
        for spec in pool:
            cell = spec.get("pool_cell")
            if cell not in cells:
                raise ValueError(f"Unknown v6 pool cell: {cell!r}")
            cells[cell].append(spec)
        self.cells = {cell: specs for cell, specs in cells.items() if specs}
        if not self.cells:
            raise ValueError("No non-empty v6 pool cells")
        self.weights = {cell: shares[cell] for cell in self.cells}
        self.total_weight = sum(self.weights.values())
        self.order = {k: [] for k in self.cells}
        print(json.dumps(dict(v6_cell_shares_percent={
            cell: 100 * weight / self.total_weight for cell, weight in self.weights.items()
        })), flush=True)

    def step(self, n):
        # Systematic sampling gives every cell floor(n * share) or ceil(n * share) draws
        # and preserves the exact shares in expectation over steps.
        point, end = self.rng.random(), 0.0
        specs = []
        for cell, weight in self.weights.items():
            end += n * weight / self.total_weight
            while point < end and len(specs) < n:
                if not self.order[cell]:
                    self.order[cell] = list(range(len(self.cells[cell])))
                    self.rng.shuffle(self.order[cell])
                specs.append(self.cells[cell][self.order[cell].pop()])
                point += 1
        self.rng.shuffle(specs)
        return specs


def rates(results):
    by_task = defaultdict(list)
    for d in results:
        by_task[d["spec"]["task"]].append(d)
    return {k: dict(n=len(ds), accuracy=mean(d["terms"]["s_task"] == 1 for d in ds),
                    no_reply=mean(d["terms"]["no_reply"] for d in ds),
                    early_open=mean(d["terms"]["early_open"] for d in ds),
                    E_content=mean(d["terms"]["E_content"] for d in ds),
                    E_stub=mean(d["terms"]["E_stub"] for d in ds),
                    null_ok=avg([d["terms"]["null_ok"] for d in ds if d["terms"]["null_ok"] is not None]),
                    no_reply_remark_ok=avg([d["terms"]["s_event"] == 0 for d in ds
                                            if d["spec"].get("remark_type") in NO_REPLY_TYPES]))
            for k, ds in by_task.items()}


def avg(values):
    return mean(values) if values else None


def term_means(groups):
    return {k: dict(n=len(ds), r=mean(d["r"] for d in ds),
                    **{key: mean(d["terms"][key] for d in ds) for key in TERM_KEYS})
            for k, ds in groups.items()}


def score_stats(rows, term):
    return dict(n=len(rows), mean=avg([d["terms"][term] for d in rows]))


def thinking_medians(terms):
    return {label: median(t[key] for t in terms) if terms else None
            for label, key in (("total", "think_tokens"), ("mid_input", "mid_input_think_tokens"))}


def input_noise(spec):
    # The P5 pool also carries pre-rendered ASR noise as noise_applied.
    level = (spec.get("asr_noise") or {}).get("level") or spec.get("noise_applied") or spec.get("noise_level")
    return "noisy" if spec.get("kind") == "speech" and level not in (None, "clean") else "clean"


def dolly_group_early_content(groups, group_size):
    dolly = [rows for rows in groups.values() if rows[0]["spec"]["task"] == "dolly"]
    stats = {}
    for metric in ("E_content", "early_open"):
        histogram = [0] * (group_size + 1)
        for rows in dolly:
            histogram[sum(bool(d["terms"][metric]) for d in rows)] += 1
        counts = dict(zero=histogram[0], all=histogram[-1], mixed=sum(histogram[1:-1]))
        stats[metric] = dict(histogram=histogram, share={k: count / len(dolly) if dolly else None
                                                         for k, count in counts.items()})
    return dict(n_groups=len(dolly), group_size=group_size, **stats)


def econtent_baselines(results, use_batch):
    families = defaultdict(list)
    for d in results:
        families[TASK_FAMILY[d["spec"]["task"]]].append(d)
    baselines = {}
    for family, rows in families.items():
        values = [d["terms"]["E_content"] for d in rows]
        baselines[family] = dict(mean_E=mean(values), std_E=pstdev(values), n=len(values),
                                 fallback=use_batch and len(values) < MIN_ECONTENT_BATCH)
    return families, baselines


def advantage_class(terms):
    # Classify openings by timing and silence, independently of the task score.
    if terms["no_reply"]:
        return "no_reply"
    if terms["E_content"]:
        return "early_content"
    if terms["E_stub"]:
        return "early_stub"
    return "on_time"


def family_advantage_stats(families, baselines, post_baselines=None):
    adv_by_class, silence_rate = {}, {}
    for family, rows in families.items():
        classes = {name: [] for name in ("early_content", "on_time", "early_stub", "no_reply")}
        for d in rows:
            classes[advantage_class(d["terms"])].append(d["adv"])
        adv_by_class[family] = {name: dict(mean=avg(values), n=len(values)) for name, values in classes.items()}
        silence_rate[family] = len(classes["no_reply"]) / len(rows)
    stats = dict(econtent_baseline=baselines, adv_by_class=adv_by_class, silence_rate=silence_rate)
    if post_baselines is not None:
        stats.update(post_end_baseline=post_baselines, rollout_advantage="content")
    return stats


def token_classes(d, r_id, end_id, reply_markers):
    """Flat generated-token order, matching the trainer's gen[:, 1:] mask."""
    split = set(d.get("split", ()))
    judgements = {j["pos"] for j in d.get("judgements", ())}
    end = d["terms"].get("main_last", d.get("main_last"))
    if end is None:
        end = max((a[0] for a in d.get("arrivals", ()) if a[1] == 0), default=d.get("input_end"))
    opened, early_reply = False, False
    for i, (tid, role, clock) in enumerate(zip(d["ids"], d["roles"], d["clock_at"])):
        if i == 0 or role != "model":
            continue
        if i in judgements:
            yield "pre_end_judgement" if end is not None and clock < end else "post_end_judgement"
            continue
        if tid == r_id and not opened:
            opened = True
            early_reply = end is not None and clock < end
            yield "early_r" if early_reply else ("post_end_r" if end is not None else "content")
            continue
        if early_reply and tid in reply_markers:
            early_reply = False
            if tid == end_id:
                yield "early_reply"
                continue
        if i in split and opened:
            yield "later"
        elif i in split and end is not None:
            yield "pre_end_wait" if clock < end else "post_end_wait"
        else:
            yield "early_reply" if early_reply else "content"


def assign_token_advantages(groups, families, econtent, *, r_id, end_id, reply_markers,
                            lam_e, lam_s, lam_l, c_open, batch_econtent, expected_early, timing_scale="shared"):
    def reached_end_unopened(d):
        t = d["terms"]
        end, opening = t["main_last"], t["first_open"]
        if end is None or (opening is not None and opening < end):
            return False
        last = d["episode_end"] if "episode_end" in d else max(d["clock_at"], default=-1)
        return last >= end

    def baseline(rows):
        values = [d["post_return"] for d in rows if reached_end_unopened(d)]
        return dict(n=len(values), mean=avg(values), std=pstdev(values) if values else None)

    post_baselines, early_rates = {}, {}
    for family, rows in families.items():
        early = []
        for d in rows:
            t = d["terms"]
            d["post_return"] = lam_l * t["L"] + NO_ANSWER * t["no_reply"]
            opening, end = t["first_open"], t["main_last"]
            if expected_early and opening is not None and end is not None and opening < end:
                early.append(t["E_content"])
        early_rates[family] = avg(early) or 0.0
        stats = baseline(rows)
        post_baselines[family] = dict(stats, fallback=stats["n"] < MIN_POST_END_BATCH)

    for ds in groups.values():
        family = TASK_FAMILY[ds[0]["spec"]["task"]]
        post = post_baselines[family]
        if post["fallback"]:
            post = baseline(ds)
        e = econtent[family]
        for d in ds:
            t = d["terms"]
            early_cost = lam_e * t["E_content"]
            reply_penalty = -early_cost
            if batch_econtent and not e["fallback"]:
                # The batch correction belongs to this segment only. The opening still uses the sampled cost.
                reply_penalty = -lam_e * (t["E_content"] - e["mean_E"]) / max(e["std_E"], 0.1)
            a_post = (d["post_return"] - post["mean"]) / max(post["std"], 0.1) if post["n"] else 0.0
            sampled_early = 0.0 if expected_early else -(early_cost + lam_s * t["E_stub"] + c_open)
            if timing_scale == "shared" and post["n"]:
                # Smoke review (3 Dec): one scale for both timing terms. The post-end advantage is divided by the family's
                # post-end std; a raw early cost next to it was 5-10x weaker than the no-reply charge it mirrors.
                sampled_early /= max(post["std"], 0.1)
            by_class = dict(early_r=sampled_early, pre_end_wait=0.0, post_end_r=a_post, post_end_wait=a_post,
                            later=d["adv"], content=d["adv"], early_reply=d["adv"] + reply_penalty,
                            pre_end_judgement=d["adv"], post_end_judgement=a_post)
            d["token_classes"] = list(token_classes(d, r_id, end_id, reply_markers))
            d["token_adv"] = [by_class[label] for label in d["token_classes"]]
            if expected_early:
                d["expected_early_cost"] = lam_s + c_open + lam_e * early_rates[family]
    return post_baselines


def assign_policy_advantages(groups, *, open_now=False, timing_scale="shared"):
    from .timing_rl_pool import family

    def baseline(rows):
        values = [d["post_return"] for d in rows if d["terms"]["timing"]["reached_post_R"]]
        return dict(n=len(values), mean=avg(values), std=max(.1, pstdev(values)) if values else .1)

    families = defaultdict(list)
    for rows in groups.values():
        for d in rows:
            terms = d["terms"]["timing"]["terms"]
            d["post_return"] = terms["lateness"]["value"] + terms["no_reply"]["value"]
            families[family(d["spec"])].append(d)
    post = {key: baseline(rows) for key, rows in families.items()}
    for stats in post.values():
        stats["fallback"] = stats["n"] < MIN_POST_END_BATCH
    for rows in groups.values():
        stats = post[family(rows[0]["spec"])]
        if stats["fallback"]:
            stats = baseline(rows)
        scale = stats["std"] if timing_scale == "shared" else 1.0
        for d in rows:
            timing = d["terms"]["timing"]
            credits = defaultdict(float)
            a_post = (d["post_return"] - stats["mean"]) / stats["std"] if stats["n"] else 0.0
            open_now_positions = timing.get("open_now_positions", ()) if open_now else ()
            for i in timing["classes"]["post_R"]:
                credits[i] = abs(a_post) if i in open_now_positions else a_post
            for name, term in timing["terms"].items():
                if name in ("lateness", "no_reply") or not term["positions"]:
                    continue
                divisor = len(term["positions"]) if name == "post_end_thinking" else 1
                for i in term["positions"]:
                    credits[i] += term["value"] / (scale * divisor)
            labels = {i: name for name in TIMING_CLASSES for i in timing["classes"][name]}
            split = set(d["split"])
            d["token_classes"], d["token_adv"] = [], []
            for i, role in enumerate(d["roles"]):
                if i == 0 or role != "model":
                    continue
                d["token_classes"].append(labels.get(i, "content"))
                d["token_adv"].append((d["adv"] if i not in split else 0.0) + credits[i])
    return {key: {"post_R": stats, **{name: {"mean": 0.0, "std": stats["std"] if timing_scale == "shared" else 1.0}
                                     for name in TIMING_CLASSES if name != "post_R"}}
            for key, stats in post.items()}


def timing_stats(results):
    from .timing_rl_pool import family

    timing = [d["terms"]["timing"] for d in results]
    metrics = {}
    for name in TIMING_TERMS:
        eligible = [t for t in timing if name != "null_violation" or t["null_eligible"]]
        values = [t["terms"][name]["value"] for t in eligible]
        hits = sum(t["too_late"] for t in eligible) if name == "lateness" else sum(v != 0 for v in values)
        metrics[name] = dict(n=len(values), hits=hits, rate=hits / len(values) if values else None,
                             mean=avg(values))
    lengths = [t["post_end_think_tokens"] for t in timing]
    caps, counts = Counter(), Counter()
    for d in results:
        key = family(d["spec"])
        counts[key] += 1
        caps[key] += bool(d.get("model_token_cap_hit"))
    return dict(terms=metrics, post_end_thinking=thinking_percentiles(lengths),
                thinking_lengths=lengths, token_cap_by_family={
                    key: dict(n=n, hits=caps[key], rate=caps[key] / n) for key, n in counts.items()},
                eligible_intermediate=sum(t["eligible_intermediate"] for t in timing),
                unlabelled_intermediate=sum(t["unlabelled_intermediate"] for t in timing))


def thinking_percentiles(lengths):
    if not lengths:
        return dict(p50=None, p90=None)
    values = sorted(lengths)
    return dict(p50=median(values), p90=values[(9 * len(values) - 1) // 10])


def timing_stop(history, baseline, window=10):
    if len(history) < window:
        return None
    rows = [r["timing"] for r in history[-window:]]
    rates, why = {}, []
    for name, margin in (("too_early", .05), ("mid_sentence", .02), ("null_violation", .02), ("reopening", .01)):
        n = sum(r["terms"][name]["n"] for r in rows)
        rate = sum(r["terms"][name]["hits"] for r in rows) / n if n else None
        initial = baseline["terms"][name]["rate"]
        limit = margin if name == "reopening" else initial + margin if initial is not None else None
        rates[name] = rate
        if rate is not None and limit is not None and round(rate - limit, 12) > 0:
            why.append(f"{name} rolling-{window} rate {rate:.3%} > {limit:.3%}")
    p90 = thinking_percentiles([n for row in rows for n in row["thinking_lengths"]])["p90"]
    limit = 2 * baseline["post_end_thinking"]["p90"]
    if p90 is not None and p90 > limit:
        why.append(f"post-end thinking rolling-{window} p90 {p90} > {limit} (2x init)")
    return dict(stop=bool(why), why=why, rates=rates, post_end_thinking_p90=p90, window=window)


def timing_baseline(summary):
    rates = {name: {"rate": summary["terms"][name]["rate"]}
             for name in ("too_early", "mid_sentence", "null_violation", "reopening")}
    if any(type(m["rate"]) not in (int, float) or not 0 <= m["rate"] <= 1 for m in rates.values()):
        raise ValueError("timing audit requires non-empty samples for all gated timing rates")
    p90 = summary["post_end_thinking"]["p90"]
    if type(p90) is not int or p90 < 0:
        raise ValueError("timing audit requires a non-negative post-end thinking p90")
    return dict(terms=rates, post_end_thinking={"p90": p90})


def load_timing_baseline(path):
    with open(path) as stream:
        try:
            return timing_baseline(json.load(stream)["timing"])
        except (KeyError, TypeError) as exc:
            raise ValueError("expected timing stats from a timing_policy audit") from exc


def step_stats(results, zero_var_groups_by_cell):
    by_cell, by_task, by_type, by_length, by_type_noise = (defaultdict(list) for _ in range(5))
    for d in results:
        t = d["terms"]
        spec = d["spec"]
        by_cell[t["cell"]].append(d)
        by_task[spec["task"]].append(t)
        remark = spec.get("remark_type", spec.get("event_sem"))
        if remark is not None:
            by_type[remark].append(d)
            by_type_noise[remark, input_noise(spec)].append(d)
        if t["remark_len_bin"] is not None:
            by_length[t["remark_len_bin"]].append(d)
    length_terms = term_means(by_length)
    type_terms = term_means(by_type)
    thinking = {k: thinking_medians(ts) for k, ts in by_task.items()}
    thinking_by_cell = {k: thinking_medians([d["terms"] for d in by_cell.get(k, [])])
                        for k in dict.fromkeys((*CELL_SHARES, *by_cell))}
    by_task_rates = rates(results)
    by_task_rates.setdefault("dolly", dict(n=0, accuracy=None, no_reply=None, early_open=None,
                                          E_content=None, E_stub=None, null_ok=None, no_reply_remark_ok=None))
    event_by_sign = {
        sign: {length: score_stats([d for d in by_length.get(length, [])
                                    if d["spec"].get("remark_type", d["spec"].get("event_sem")) in types],
                                   "s_event")
               for length in REMARK_LENGTHS}
        for sign, types in REMARK_SIGNS.items()
    }
    reward_by_type = {remark: {key: type_terms.get(remark, {}).get(key, default)
                              for key, default in (("n", 0), ("r", None), ("s_event", None))}
                      for remark in dict.fromkeys((*REMARK_TYPES, *by_type))}
    task_by_type_noise = {
        remark: {noise: score_stats(by_type_noise.get((remark, noise), []), "s_task")
                 for noise in ("clean", "noisy")}
        for remark in reward_by_type
    }
    undelivered = defaultdict(int)
    for d in results:
        for event in d.get("undelivered_events", []):
            undelivered[event["reason"]] += 1
    return dict(terms_by_cell=term_means(by_cell), by_task=by_task_rates,
                terms_by_remark_type=type_terms, terms_by_remark_len_bin=length_terms,
                s_event_by_remark_len_bin={k: dict(n=v["n"], mean=v["s_event"]) for k, v in length_terms.items()},
                s_event_by_sign_and_length=event_by_sign, reward_by_remark_type=reward_by_type,
                s_task_by_remark_type_and_noise=task_by_type_noise,
                zero_var_groups_by_cell=zero_var_groups_by_cell,
                thinking_median_by_task=thinking, thinking_median_by_cell=thinking_by_cell,
                gsm8k_accuracy=by_task_rates.get("gsm8k", {}).get("accuracy"),
                undelivered_events=dict(undelivered), model_token_cap_hits=sum(d.get("model_token_cap_hit", False)
                                                                               for d in results))


def audit(results, native, by, zv, zero_var_groups_by_cell):
    rep = step_stats(results, zero_var_groups_by_cell)
    mixed_share = mean(len({d["terms"]["s_task"] for d in ds}) > 1 for ds in by.values())
    rep.update(zero_var_groups=zv, mixed_group_share=mixed_share,
               decoding=dict(sampled=rep["by_task"], native=rates(native)))
    return rep


def compact_step(row):
    v6 = row["v6"]
    dolly = v6["by_task"]["dolly"]
    return dict(step=row["step"], p_hat=row["p_hat"], gsm8k_accuracy=v6["gsm8k_accuracy"],
                zv=row["zero_var_groups"], kl=round(row["kl"], 5), t_step=round(row["t_step"], 1),
                dolly={k: dolly[k] for k in ("E_content", "early_open")},
                dolly_group_early_content=v6["dolly_group_early_content"],
                **{k: v6[k] for k in FAMILY_STAT_KEYS},
                **{k: row[k] for k in ("token_credit", "situ") if k in row},
                **({"timing": {k: v for k, v in v6["timing"].items() if k != "thinking_lengths"},
                    "timing_baselines": v6["timing_baselines"]} if "timing" in v6 else {}),
                **{k: v6[k] for k in ("post_end_baseline", "rollout_advantage") if k in v6},
                s_event_by_sign_and_length={
                    sign: {length: stat for length, stat in bins.items() if stat["n"]}
                    for sign, bins in v6["s_event_by_sign_and_length"].items()},
                reward_by_remark_type={k: v for k, v in v6["reward_by_remark_type"].items() if v["n"]},
                thinking_median_by_task=v6["thinking_median_by_task"],
                thinking_median_by_cell={k: v for k, v in v6["thinking_median_by_cell"].items()
                                         if v["total"] is not None},
                s_task_by_remark_type_and_noise={
                    remark: {noise: stat for noise, stat in bins.items() if stat["n"]}
                    for remark, bins in v6["s_task_by_remark_type_and_noise"].items()
                    if v6["reward_by_remark_type"][remark]["n"]})


def load_stop_baseline(path, *, thinking_tasks, require_gsm8k):
    with open(path) as f:
        audit = json.load(f)
    if not isinstance(audit, dict):
        raise ValueError(f"{path}: expected a B0 audit JSON object")
    thinking = audit.get("thinking_median_by_task")
    totals = {}
    if isinstance(thinking, dict):
        for task, terms in thinking.items():
            total = terms.get("total") if isinstance(terms, dict) else None
            if type(total) in (int, float) and 0 <= total < float("inf"):
                totals[task] = total
    missing = sorted(set(thinking_tasks) - totals.keys())
    if missing:
        keys = ", ".join(f"thinking_median_by_task.{task}.total" for task in missing)
        raise ValueError(f"{path}: missing or invalid {keys} (expected non-negative numbers)")
    accuracy = audit.get("gsm8k_accuracy")
    if type(accuracy) not in (int, float) or not 0 <= accuracy <= 1:
        if require_gsm8k:
            raise ValueError(f"{path}: missing or invalid gsm8k_accuracy (expected a number in [0, 1])")
        accuracy = None
    return dict(baseline_source=str(path), think_step0=totals, gsm8k_step0=accuracy)


def step0_stop_baseline(summary):
    return dict(baseline_source="step 0",
                think_step0={task: terms["total"] for task, terms in summary["thinking_median_by_task"].items()},
                gsm8k_step0=summary["gsm8k_accuracy"])


def gate_history_step(summary, results):
    lengths = defaultdict(list)
    for d in results:
        lengths[d["spec"]["task"]].append(d["terms"]["think_tokens"])
    return dict(summary, think_lengths_by_task=dict(lengths))


def stop_check(history, stop_think, stop_gsm8k, stop_gsm8k_window=5, *, stop_think_window=5, baseline=None):
    if len(history) < min(stop_think_window, stop_gsm8k_window):
        return None
    if baseline is None:
        baseline = step0_stop_baseline(history[0])
    source = baseline["baseline_source"]
    why, pooled = [], defaultdict(list)
    last = history[-stop_think_window:]
    if len(last) == stop_think_window:
        if all("think_lengths_by_task" in row for row in last):
            for row in last:
                for task, lengths in row["think_lengths_by_task"].items():
                    pooled[task].extend(lengths)
        elif stop_think is not None:
            raise ValueError("The v6 thinking gate requires raw thinking lengths in the rolling history")
    thinking = {task: median(lengths) for task, lengths in pooled.items() if lengths}
    for task, start in baseline["think_step0"].items():
        now = thinking.get(task)
        if stop_think is not None and start is not None and now is not None and abs(now - start) > stop_think * start:
            why.append(f"{task} rolling-{stop_think_window} thinking median {now:g} vs {source} {start:g}")

    acc0, acc, correct, n = baseline["gsm8k_step0"], None, 0, 0
    if len(history) >= stop_gsm8k_window:
        for row in history[-stop_gsm8k_window:]:
            count = row["by_task"].get("gsm8k", {}).get("n", 0)
            if count:
                # Per-step accuracy is the fraction of rollouts with s_task == 1.
                correct += round(row["gsm8k_accuracy"] * count)
                n += count
        if n:
            acc = correct / n
    if stop_gsm8k is not None and acc0 is not None and acc is not None and round(100 * (acc0 - acc), 10) > stop_gsm8k:
        why.append(f"GSM8K rolling-{stop_gsm8k_window} accuracy dropped {100 * (acc0 - acc):.3f} points from {source}")
    return dict(**baseline, think_now=thinking, think_n={task: len(lengths) for task, lengths in pooled.items()},
                gsm8k_now=acc, gsm8k_n=n, stop_think=stop_think, stop_think_window=stop_think_window,
                stop_gsm8k=stop_gsm8k, stop_gsm8k_window=stop_gsm8k_window, stop=bool(why), why=why)
