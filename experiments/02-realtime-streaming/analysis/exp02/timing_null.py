"""Shorten reply-free trailing null silence at a legal machine horizon."""

from bisect import bisect_left
import random

from analysis.exp02 import mix_export as mix, timing_policy as policy
from analysis.exp02.turnstate_export import align_source
from rtstream.format import Timeline
from rtstream.machine import EpisodeMachine


def inline_window(spec, arrivals):
    if spec.get("event_pos") != "inside" or "event_char" not in spec:
        return None
    boundary = len(spec["text"][:spec["event_char"]].split()) + len(spec["event_text"].split())
    main = policy.main_arrivals(arrivals)
    last, seen = None, 0
    for i, a in enumerate(main):
        _, text, filler = spec["units"][a[2]]
        if filler or (text.startswith(" ") and seen >= boundary):
            if seen >= boundary:
                break
            continue
        if seen >= boundary and text.strip(".,!?;:"):
            break
        seen += len(text.split()) if last is None or text.startswith(" ") else 0
        last = i
    if last is None or seen < boundary:
        return None
    return main[last][0], main[last + 1][0] if last + 1 < len(main) else None


def trim_target(ep, *, seed):
    spec, arrivals, end = ep["spec"], ep["arrivals"], ep["clock"]
    if spec["task"] != "null":
        return None
    windows = list(policy.null_windows(spec, arrivals, end, post_reply_only=False))
    inline = spec.get("inline_remark_window") or inline_window(spec, arrivals)
    if inline:
        start, stop = inline
        windows.append((0, start, stop if stop is not None else end + 1))
    if spec.get("null_remark") and (main := policy.main_arrivals(arrivals)):
        windows.append((0, main[-1][0], end + 1))
    if not windows:
        return None
    index, start, stop = max(windows, key=lambda w: w[1])
    if (stop != end + 1 or end - start < 8 * policy.RATE or any(a[0] > start for a in arrivals)
            or any(t >= start for t in policy.opening_clocks(ep))
            or any(t >= start and k == "reply" for t, k in zip(ep["clock_at"], ep["kinds"], strict=True))):
        return None
    rng = random.Random(f"timing/null-trim/{seed}/{spec['id']}/{index}")
    return dict(remark=start, old_end=end, end=start + rng.randint(300, 395))


def trim_plan(example, receipt, ep, target, ids):
    cut = target["end"]
    at = bisect_left(ep["clock_at"], cut)
    last = ep["ids"][at - 1]
    is_model = ep["roles"][at - 1] == "model"
    sleeping = is_model and ids.sleep_ticks(last) is not None
    clock = ep["clock_at"][at - 1] + (is_model and not sleeping)
    machine = EpisodeMachine(ids, [], cut, tl=Timeline(clock=clock), last_input=target["remark"])
    timers, _ = policy.sleep_timers(cut - clock) if sleeping else ((), 0)
    for timer in timers:
        machine.on_model(ids.sleep_k[timer])
        machine.pending_env(hard_horizon=True)
    if not timers:
        machine.pending_env(hard_horizon=True)
    suffix, _ = sleep_suffix(timers, ids)
    if machine.tl.ids != suffix or not machine.done or machine.tl.clock != cut:
        raise ValueError(f"{example['id']}: null trim does not land at a legal episode horizon")
    clocks, mapping = align_source(example, receipt, ep)
    keep = mapping[at - 1] if sleeping else bisect_left(clocks, cut)
    if keep <= example["prompt_len"] or any(stop > keep for _, stop in receipt["reply"]):
        raise ValueError(f"{example['id']}: null trim would remove prompt or reply tokens")
    return dict(target, keep=keep, timers=list(timers))


def sleep_suffix(timers, ids):
    """Render bounded sleeps up to the horizon, where the final wake is suppressed."""
    tokens = [token for timer in timers for token in (ids.sleep_k[timer], ids.wake_k[timer])]
    return tokens[:-1], ([1, 0] * len(timers))[:-1]


def trim_pair(example, receipt, trim, ids):
    keep = trim["keep"]
    timing = dict(example.get("timing_policy") or {"treatment": "null_trim"}, null_trim=trim)
    size = len(example["input_ids"])
    tokens, mask = sleep_suffix(trim["timers"], ids)
    model = example["model"][:keep] + mask
    updated = {key: mix.compact_mask(mix.expand_mask(receipt[key], size)[:keep] + [0] * len(tokens))
               for key in ("reply", "think")}
    return (dict(example, input_ids=example["input_ids"][:keep] + tokens, model=model, timing_policy=timing),
            dict(receipt, **updated, model=mix.compact_mask(model), timing_policy=timing))
