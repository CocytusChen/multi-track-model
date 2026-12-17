"""Causal opening and check-in targets on the 50-step/s episode clock."""

from rtstream import paths as rtpaths

from dataclasses import dataclass
from functools import cache
import math
import random

RATE = 50
SEED = 20261206
R_ID = 151670
MIN_OPEN = 30
OPEN_GRACE = 20


@dataclass(frozen=True)
class State:
    index: int
    start: int
    stop: int | None
    kind: str                   # R, N, or explicit
    labelled: bool


@dataclass(frozen=True)
class Action:
    kind: str
    step: int
    prefix: int


def prefixes(units):
    text = ""
    for unit in units:
        text += unit if isinstance(unit, str) else unit[1]
        yield text.strip()


def wait_window(spec):
    window = spec.get("wait_window")
    return tuple(math.ceil(s * RATE) for s in window) if window else None


def wait_rule(spec):
    return spec.get("wait_rule") or {"ask_wait": "A", "will_continue": "A",
                                    "implicit": "B"}.get(spec.get("wait_cat"))


def draw(episode_id, index, kind, seed=SEED):
    rng = random.Random(f"timing/{seed}/{episode_id}/{index}/{kind}")
    lo, hi = (0.6, 1.0) if kind == "open" else (8.0, 10.0)
    return round(RATE * rng.uniform(lo, hi))


def main_arrivals(arrivals):
    return sorted((a for a in arrivals if a[1] == 0), key=lambda a: (a[0], a[2]))


def eligible_prefixes(spec, arrivals):
    """Intermediate main-input states with enough perceived silence to open."""
    main = main_arrivals(arrivals)
    texts = list(prefixes(spec["units"]))
    for current, following in zip(main, main[1:]):
        if following[0] - current[0] >= MIN_OPEN:
            yield current[2], texts[current[2]]


def states(spec, arrivals, labels, *, end=None, threshold=None):
    """Use only the delivered prefix. A new arrival wins ties with a timer."""
    main = main_arrivals(arrivals)
    texts = list(prefixes(spec["units"]))
    window, rule = wait_window(spec), wait_rule(spec)
    for i, a in enumerate(main):
        step, _, index = a[:3]
        if end is not None and step > end:
            break
        final = i == len(main) - 1 and index == len(texts) - 1
        stop = main[i + 1][0] if i + 1 < len(main) else None
        eligible = final or (stop if stop is not None else (end if end is not None else step)) - step >= MIN_OPEN
        if end is not None and (stop is None or stop > end):
            stop = end + 1
        label = labels.get(texts[index]) if threshold is None or eligible else None
        respondable = label is True if threshold is None else label is not None and label >= threshold
        in_wait = window is not None and window[0] <= step < window[1]
        if in_wait and rule == "A":
            kind = "explicit"
        elif spec.get("null_remark") or (final and spec.get("incomplete_request")):
            kind = "N"
        else:
            kind = "R" if final or respondable else "N"
        yield State(index, step, stop, kind, label is not None)


def timeline(spec, arrivals, labels, *, end=None, seed=SEED, threshold=None):
    """Return one timer decision per observable state, plus post-reply null events.

    Event arrivals do not reset perceived main-input silence. A null event
    anchored after the answer has its own N silence.
    """
    actions = []
    for state in states(spec, arrivals, labels, end=end, threshold=threshold):
        action = {"R": "open", "N": "checkin", "explicit": "wait"}[state.kind]
        step = state.start + draw(spec["id"], state.index, action, seed) if action != "wait" else state.start
        if state.stop is not None and step >= state.stop:
            action, step = "wait", state.start
        actions.append(Action(action, step, state.index))
    if end is not None:
        for index, start, stop in null_windows(spec, arrivals, end):
            step = start + draw(spec["id"], -index, "checkin", seed)
            if step < stop:
                actions.append(Action("checkin", step, -index))
    return sorted(actions, key=lambda a: a.step)


def null_windows(spec, arrivals, end, *, post_reply_only=True):
    """Silence from the last arrived unit of an irrelevant remark."""
    events = spec.get("events", ())
    for index, event in enumerate(events, 1):
        if event.get("response_needed") or event.get("label") not in {"irrelevant", "backchannel", "filler",
                                                                      "like_correction"}:
            continue
        if post_reply_only and event.get("anchor") not in {"after_reply", "reply_end"}:
            continue
        clocks = [a[0] for a in arrivals if a[1] == index and a[0] <= end]
        if not clocks:
            continue
        start = max(clocks)
        stop = min((a[0] for a in arrivals if a[1] != index and start < a[0] <= end), default=end + 1)
        yield index, start, stop


def blind_window(arrivals, step):
    return any(len(a) > 4 and a[4] is not None and a[4] <= step < a[0]
               for a in main_arrivals(arrivals))


def crosses_input(arrivals, old, new):
    # Input at the old marker is already part of its context.
    return any(old < a[0] <= new for a in arrivals)


def treatment(opening, actual, arrivals, *, later_step=None, continued=False, tolerance=20):
    if opening is None:
        return "no_policy_opening"
    if continued:
        return "absorb"
    if actual is None:
        return "retime_earlier"
    if actual < opening:
        return ("retime_earlier" if crosses_input(arrivals, actual, later_step or opening)
                else "retime_later")
    if actual <= opening + tolerance and not crosses_input(arrivals, opening, actual):
        return "consistent"
    return "retime_earlier"


def opening_clocks(record, marker=R_ID):
    return [step for token, role, step in zip(record["ids"], record["roles"], record["clock_at"], strict=True)
            if token == marker and role == "model"]


@cache
def sleep_timers(delay):
    """Shortest legal sleep splice at or after the target, in decode steps."""
    from rtstream.format import STEPS_PER_TICK, TIMERS

    costs = [(ticks, ticks * STEPS_PER_TICK + 1) for ticks in reversed(TIMERS)]
    options = {0: ()}
    for stop in range(1, delay + min(cost for _, cost in costs)):
        choices = [options[stop - cost] + (ticks,) for ticks, cost in costs if stop - cost in options]
        if choices:
            options[stop] = min(choices, key=len)
            if stop >= delay:
                return options[stop], stop
    raise AssertionError("a one-tick timer always fits")


def parse_splice(value):
    if value in ("earliest", "single"):
        return value, None
    mode, _, fraction = value.partition(":")
    if mode == "sleep5_mix":
        try:
            share = float(fraction)
        except ValueError:
            pass
        else:
            if 0 <= share <= 1:
                return mode, share
    raise ValueError("timing splice must be earliest, single, or sleep5_mix:P with 0 <= P <= 1")


def single_timer(plan, arrivals, timers=None):
    """Earliest legal single-timer wake in the policy window."""
    from rtstream.format import STEPS_PER_TICK, TIMERS

    old, cut = plan["old"], plan["cut"]
    for timer in TIMERS if timers is None else timers:
        delay = 1 + timer * STEPS_PER_TICK
        if cut <= old + delay <= cut + OPEN_GRACE and not crosses_input(arrivals, old, old + delay):
            return (timer,), delay
    return None


def splice_draw(episode_id, seed=SEED):
    return random.Random(f"timing/sleep5-mix/{seed}/{episode_id}").random()


def main():
    import argparse
    from dataclasses import asdict
    import json
    import os
    from pathlib import Path

    from analysis.exp02.timing_prepare import label_cache

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="a rendered episode or eval context JSON object")
    parser.add_argument("--labels", type=Path, action="append", default=[])
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    threshold = .5 if args.labels and args.threshold is None else args.threshold
    storage = Path(rtpaths.root()) if not args.labels else None
    labels, _ = label_cache(storage, args.labels, threshold=threshold)
    episode = json.loads(args.episode.read_bytes())
    actions = timeline(episode["spec"], episode["arrivals"], labels, end=episode.get("clock"),
                       seed=args.seed, threshold=threshold)
    print(json.dumps([asdict(action) for action in actions], indent=2))


if __name__ == "__main__":
    main()
