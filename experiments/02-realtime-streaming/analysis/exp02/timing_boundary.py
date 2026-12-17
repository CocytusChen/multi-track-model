"""Move W2 openings to thought boundaries or replace unfinished text with trained sleeps."""

from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path
import random
import re

from analysis.exp02 import mix_export as mix, rl_eot_calibration as cal, timing_policy as policy
from analysis.exp02.mixfix_export import write_overlay
from analysis.exp02.timing_dagger import (
    Token, arrival_blocks, delivered_units, export_tokens, opening_anchored, shift_suffix, wait_reply_normalizer,
)
from analysis.exp02.timing_prepare import raw_candidate
from analysis.exp02.turnstate_export import ordering_index, read_at
from rtstream.format import BASE_VOCAB, Ids, STEPS_PER_TICK
from rtstream.jsonl_io import open_jsonl
from rtstream.timing_rl_pool import family

OUTCOMES = ("moved", "capped", "no_continuation", "crossing", "already_at_boundary")
TRIM_OUTCOMES = ("forward_move", "trim", "fragment_drop", "capped", "trim_too_long", "crossing",
                 "math_guard", "no_option", "already_at_boundary")
MATH_FAMILIES = {"gsm8k", "corr", "lmath"}
MATH_OPERATOR = re.compile(r"[+\-*/=×÷−±^%<>√]+|\\(?:times|div|cdot|pm|leq|geq|neq|sqrt)")


def thought_openings(row, ids):
    """Return all trained openings immediately after the model's thought text."""
    seq, mask = row["input_ids"], row["model"]
    thinking = False
    for i in range(row["prompt_len"], len(seq)):
        token = seq[i]
        if token == ids.r and mask[i] and thinking and mask[i - 1] and seq[i - 1] < BASE_VOCAB:
            yield i
        if token == ids.t:
            thinking = True
        elif token in (ids.r, ids.end):
            thinking = False


def boundary_test(tok):
    @lru_cache(maxsize=16384)
    def is_boundary(token):
        text = tok.decode([token], clean_up_tokenization_spaces=False)
        return "\n" in text or text.rstrip().endswith((".", "?", "!", "。", "？", "！"))

    return is_boundary


def continuation(render, raw, point, ids, is_boundary):
    """Require the same uninterrupted thought up to the source opening's clock."""
    step = render["clock_at"][point]
    start = bisect_left(raw["clock_at"], step)
    prefix = point
    while prefix and render["kinds"][prefix - 1] == "think" and render["ids"][prefix - 1] < BASE_VOCAB:
        prefix -= 1
    n = point - prefix
    if not n or start < n:
        return []
    if (render["ids"][prefix:point] != raw["ids"][start - n:start]
            or render["clock_at"][prefix:point] != raw["clock_at"][start - n:start]
            or raw["kinds"][start - n:start] != ["think"] * n
            or raw["spec"]["id"] != render["spec"]["id"]):
        return []
    # Arm B status/progress replies can pause a thought without closing it.
    # Its next [t] resumes the same teacher buffer when no user turn intervened.
    start_step = step
    if start < len(raw["ids"]) and raw["ids"][start] == ids.r:
        stop = next((end for kind, first, end in raw.get("says", ())
                     if kind in ("ack", "progress") and first == start + 1), None)
        if stop is not None and stop < len(raw["ids"]) and raw["ids"][stop] == ids.t:
            start = stop + 1
            start_step = raw["clock_at"][stop] + 1
    if start == len(raw["ids"]):
        return []
    tokens = []
    for i in range(start, len(raw["ids"])):
        if raw["roles"][i] == "env":
            continue
        token = raw["ids"][i]
        if (raw["roles"][i] != "model" or raw["kinds"][i] != "think" or token >= BASE_VOCAB
                or raw["clock_at"][i] != start_step + len(tokens)):
            break
        tokens.append(token)
        if is_boundary(token):
            return tokens
    return []


def shift_reply(tokens, arrivals, spec, fired, start, point, replacement, delay, ids):
    """Replace the prefix span and re-interleave the shifted reply with fixed deliveries."""
    old = tokens[point].clock
    blocks = list(arrival_blocks(tokens, 0, ids))
    units = list(delivered_units(tokens, blocks, arrivals))
    triggers = {i + 1: clock for i, _, clock in fired}
    earlier_open = any(t.id == ids.r for t in tokens[:point])

    def shifted(arrival):
        if not opening_anchored(spec, arrival):
            return False
        # Older dumps can omit fired records. A delivered anchor without a
        # trigger can only be attributed unambiguously to the first reply.
        return triggers.get(arrival[1], old if not earlier_open else -1) >= old

    window_start = tokens[start].clock
    if policy.crosses_input((a for a in arrivals if not shifted(a)), window_start, old + delay):
        return None
    if any((start <= marker < point or window_start < tokens[marker].clock <= old + delay)
           and not shifted(a) for a, marker, _, _ in units):
        return None

    suffix = shift_suffix(tokens, point, units, spec, delay, moves_with_reply=shifted) if delay else tokens[point:]
    out = tokens[:start] + replacement + suffix
    schedule = sorted(((step + delay, utt, index, size, None if onset is None else onset + delay)
                       if shifted(a) else tuple(a) for a in arrivals
                       for step, utt, index, size, onset in (a,)), key=lambda a: a[0])
    new_fired = [(i, start + delay, clock + delay) if clock >= old and shifted((0, i + 1))
                 else (i, start, clock) for i, start, clock in fired]
    return out, schedule, new_fired


def shift_opening(tokens, arrivals, spec, fired, point, added, cap, ids):
    old = tokens[point].clock
    if old + len(added) > cap:
        return None, "capped"
    inserted = [Token(t, old + i, 1, think=1) for i, t in enumerate(added)]
    shifted = shift_reply(tokens, arrivals, spec, fired, point, point, inserted, len(added), ids)
    return (shifted, "moved") if shifted is not None else (None, "crossing")


def final_r_start(spec, arrivals):
    last = next(reversed(policy.main_arrivals(arrivals)), None)
    if (last is not None and last[2] == len(spec["units"]) - 1
            and not (spec.get("null_remark") or spec.get("incomplete_request"))):
        return last[0]
    return None


def first_post_r_opening(tokens, opens, r_start):
    if r_start is None:
        return None
    return next((i for i in opens if tokens[i].model and tokens[i].clock >= r_start), None)


def opening_caps(tokens, opens, r_start, final_open, cap_steps, *, late_tick=False, ordinal_cap=False):
    final_r = None
    if ordinal_cap:
        final_r = first_post_r_opening(tokens, opens, r_start)
    elif r_start is not None:
        final_r = next((i for i in opens if tokens[i].clock >= r_start and
                        (final_open is None or tokens[i].clock == final_open["opening"])), None)
    caps, already_late = [], set()
    for ordinal, index in enumerate(opens):
        clock = tokens[index].clock
        if (late_tick and r_start is not None and clock > r_start + cap_steps
                and (not ordinal_cap or index == final_r)):
            caps.append(clock + STEPS_PER_TICK)
            already_late.add(ordinal)
        else:
            caps.append(r_start + cap_steps if index == final_r else clock + policy.RATE // 2)
    return caps, already_late


def math_token_test(tok):
    @lru_cache(maxsize=16384)
    def is_math_token(token):
        text = tok.decode([token], clean_up_tokenization_spaces=False).strip()
        return any(char.isdecimal() for char in text) or bool(MATH_OPERATOR.fullmatch(text))

    return is_math_token


def trim_opening(tokens, arrivals, spec, fired, point, original_clock, cap, ids, is_boundary, is_math,
                 *, ordinal_cap=False):
    """Replace an unfinished thought suffix with the earliest legal trained sleep fill."""
    start = point - 1
    while start >= 0 and tokens[start].id not in (ids.t, ids.r, ids.end):
        t = tokens[start]
        if t.think and t.model and t.id < BASE_VOCAB and is_boundary(t.id):
            break
        start -= 1
    if start < 0 or tokens[start].id in (ids.r, ids.end):
        return None, "no_option", None
    fragment = tokens[start].id == ids.t
    if not fragment:
        start += 1
    span = tokens[start:point]
    dropped = [t.id for t in span if t.think and t.model and t.id < BASE_VOCAB]
    if len(dropped) > 25:
        return None, "trim_too_long", None
    if set(ids.in_d.values()).intersection(t.id for t in span):
        return None, "crossing", None
    now = set(ids.now_s.values())
    if not dropped or any(t.id not in now and not (t.model and (
        (t.think and t.id < BASE_VOCAB) or (fragment and i == 0 and t.id == ids.t)))
        for i, t in enumerate(span)):
        return None, "no_option", None
    end = tokens[point].clock
    clock = tokens[start].clock
    timers, duration = policy.sleep_timers(end - clock)
    new_clock = clock + duration
    # The fill rounds up the current opening locally. The per-ordinal cap
    # bounds the total delay from W2, including earlier edits in this row.
    fill_reference = end if ordinal_cap else original_clock
    if new_clock > min(cap, fill_reference + STEPS_PER_TICK):
        return None, "capped", None
    fill = []
    for timer in timers:
        wake = clock + 1 + STEPS_PER_TICK * timer
        fill.extend((Token(ids.sleep_k[timer], clock, 1), Token(ids.wake_k[timer], wake, 0)))
        clock = wake
    shifted = shift_reply(tokens, arrivals, spec, fired, start, point, fill, new_clock - end, ids)
    if shifted is None:
        return None, "crossing", None
    if spec["task"] in MATH_FAMILIES:
        kept_thought = {t.id for t in shifted[0] if t.think and t.model}
        reply = {t.id for t in shifted[0] if t.reply}
        if any(is_math(t) for t in (set(dropped) & reply) - kept_thought):
            return None, "math_guard", None
    detail = dict(start=start, dropped_tokens=len(dropped), timers=timers, delay_steps=new_clock - original_clock)
    return shifted, "fragment_drop" if fragment else "trim", detail


def opening_positions(tokens, ids, prompt=0):
    return [i for i in range(prompt, len(tokens)) if tokens[i].id == ids.r]


def fill_precedes_opening(tokens, point, timers, ids):
    """Validate the written sleep and wake labels, pair clocks, and immediate opening."""
    start = point - 2 * len(timers)
    if not timers or start < 0 or tokens[point].clock != tokens[point - 1].clock:
        return False
    clock = tokens[start].clock
    for i, timer in enumerate(timers):
        wake = clock + 1 + STEPS_PER_TICK * timer
        if tokens[start + 2 * i:start + 2 * i + 2] != [
            Token(ids.sleep_k[timer], clock, 1), Token(ids.wake_k[timer], wake, 0)
        ]:
            return False
        clock = wake
    return True


def input_signature(tokens, arrivals, spec, fired, ids):
    """Compare payload and delivery clocks, relative to the trigger for reply events."""
    triggers = {i + 1: clock for i, _, clock in fired}
    first = next((t.clock for t in tokens if t.id == ids.r), None)

    def anchor(a):
        return triggers.get(a[1], first) if opening_anchored(spec, a) else 0

    schedule = sorted((utt, index, step - anchor(a), size, None if onset is None else onset - anchor(a))
                      for a in arrivals for step, utt, index, size, onset in (a,))
    payload = sorted((a[1], a[2], tokens[marker].clock - anchor(a),
                      tuple(t.id for t in tokens[start:stop]))
                     for a, marker, start, stop in delivered_units(tokens, arrival_blocks(tokens, 0, ids), arrivals))
    return schedule, payload


def move_openings(pair, tokens, arrivals, fired, render, raw, source, cap_steps, ids, is_boundary, max_len,
                  *, is_math=None, row_stats=None, continuation_guard=None, decisions=None, b30=False):
    """Transform every eligible opening and check it against the original clocked row."""
    ex, receipt = pair
    positions = set(thought_openings(ex, ids))
    rendered_points = [i for i, (t, role) in enumerate(zip(render["ids"], render["roles"], strict=True))
                       if t == ids.r and role == "model"]
    prompt = ex["prompt_len"]
    opens = opening_positions(tokens, ids, prompt)
    spec = render["spec"]
    resume = render.get("resume", {})
    forced = "open_at_cut" in resume.get("overrides", ())
    r_start = final_r_start(spec, arrivals)
    original = tokens, arrivals, fired
    final_open = ex.get("timing_policy", {}).get("final_opening")
    caps, late = opening_caps(tokens, opens, r_start, final_open, cap_steps,
                             late_tick=continuation_guard is not None, ordinal_cap=b30)
    outcomes, delays, moved_forced, expected_model = Counter(), [], False, [
        (t.id, t.reply, t.think) for t in tokens if t.model]
    changes, fallback = {}, {}
    guard_stats = Counter()
    guard_candidates = {}
    for ordinal, index in enumerate(opens):
        if index not in positions:
            continue
        if is_boundary(original[0][index - 1].id):
            outcomes["already_at_boundary"] += 1
            if b30 and decisions is not None:
                decisions[ordinal] = "already_at_boundary"
            continue
        source_point = rendered_points[ordinal]
        added = continuation(render, raw, source_point, ids, is_boundary)
        if not added:
            fallback[ordinal] = "no_continuation"
            continue
        current = opening_positions(tokens, ids, prompt)[ordinal]
        old = tokens[current].clock
        # A fixed arrival already consumed in the prefix at the old clock stays before the thought.
        shift, outcome = shift_opening(tokens[prompt:], arrivals, spec, fired, current - prompt,
                                       added, caps[ordinal], ids)
        if shift is not None and len(shift[0]) + prompt > max_len:
            shift, outcome = None, "capped"
            if is_math is None:
                outcomes["max_len_capped"] += 1
        if shift is None:
            fallback[ordinal] = outcome
            continue
        model_at = sum(t.model for t in tokens[:current])
        expected_model[model_at:model_at] = [(token, 0, 1) for token in added]
        if row_stats is not None:
            sample = coherence_tokens(tokens, prompt, current, current, ids, "forward_move")
            sample["original_kept"] = sample["kept_thought"][:]
            sample["kept_thought"].extend(added)
            row_stats["samples"].append(sample)
        suffix, arrivals, fired = shift
        tokens = tokens[:prompt] + suffix
        current = opening_positions(tokens, ids, prompt)[ordinal]
        if tokens[current - 1].id != added[-1] or tokens[current].clock != old + len(added):
            raise ValueError(f"{ex['id']}: shifted opening does not follow its boundary")
        changes[ordinal] = dict(type="forward_move", added_tokens=len(added))
        if decisions is not None:
            decisions[ordinal] = "forward_move"
        outcomes["moved" if is_math is None else "forward_move"] += 1
        delays.append(len(added))
        moved_forced |= forced and render["clock_at"][source_point] == resume["cut"]

    if is_math is None:
        outcomes.update(fallback.values())
    else:
        for ordinal in fallback:
            current = opening_positions(tokens, ids, prompt)[ordinal]
            old_clock = original[0][opens[ordinal]].clock
            shifted, outcome, detail = trim_opening(tokens[prompt:], arrivals, spec, fired, current - prompt,
                                                    old_clock, caps[ordinal], ids, is_boundary, is_math,
                                                    ordinal_cap=b30)
            if shifted is not None:
                suffix, new_arrivals, new_fired = shifted
                updated = tokens[:prompt] + suffix
                new_opens = opening_positions(updated, ids, prompt)
                if len(updated) > max_len or any(updated[new_opens[k]].clock > caps[k] for k in changes):
                    shifted, outcome = None, "capped"
                elif any(not opening_gate(updated, new_opens[k], change, ids, is_boundary)
                         for k, change in changes.items()):
                    shifted, outcome = None, "crossing"
            if shifted is not None and continuation_guard is not None:
                start = prompt + detail["start"]
                dropped = [t.id for t in tokens[start:current] if t.think]
                guard_stats["candidates"] += 1
                reply = reply_ids(tokens, current, ids)
                if b30:
                    guard_candidates[ordinal] = dropped, reply
                else:
                    reason = continuation_guard(dropped, reply)
                    if reason:
                        shifted, outcome = None, "continuation_guard"
                        guard_stats[reason] += 1
            if decisions is not None:
                decisions[ordinal] = outcome
            outcomes[outcome] += 1
            if shifted is None:
                continue
            start = prompt + detail.pop("start")
            model_at = sum(t.model for t in tokens[:start])
            old_targets = sum(t.model for t in tokens[start:current])
            expected_model[model_at:model_at + old_targets] = [(ids.sleep_k[k], 0, 0) for k in detail["timers"]]
            if row_stats is not None:
                row_stats["samples"].append(coherence_tokens(tokens, prompt, start, current, ids, outcome))
            changes[ordinal] = dict(detail, type=outcome)
            tokens, arrivals, fired = updated, new_arrivals, new_fired

        if guard_candidates:
            retained = retained_text_spans(tokens, prompt, arrivals, ids)
            for ordinal, (dropped, reply) in guard_candidates.items():
                reason = continuation_guard(dropped, reply, retained=retained)
                if reason:
                    guard_stats[reason] += 1
                    cancel_edit(ordinal, changes, outcomes, decisions, "continuation_guard")
        if row_stats is not None:
            row_stats["guard"] = guard_stats
        if outcomes["continuation_guard"]:
            # A guard hit retains the W2 row, including any other openings it contains.
            if row_stats is not None:
                row_stats["row_hold_edits"] = len(changes)
                row_stats["samples"].clear()
                row_stats["wake"] = wake_context(original[0], original[0], r_start, ids, prompt)
            for ordinal in tuple(changes):
                cancel_edit(ordinal, changes, outcomes, decisions, "no_option")
            return pair, outcomes, [], False

        updated_opens = opening_positions(tokens, ids, prompt)
        for ordinal, change in changes.items():
            point = updated_opens[ordinal]
            if not opening_gate(tokens, point, change, ids, is_boundary):
                raise ValueError(f"{ex['id']}: per-opening gate failed for {ordinal}")
            change["ordinal"] = ordinal
            change["delay_steps"] = tokens[point].clock - original[0][opens[ordinal]].clock
            if ordinal in late:
                change["late_original_tick"] = True
        if row_stats is not None:
            row_stats["wake"] = wake_context(original[0], tokens, r_start, ids, prompt)

    if not changes:
        return pair, outcomes, delays, moved_forced
    before, old_arrivals, old_fired = original
    checks = {
        "arrival_identity": input_signature(before[prompt:], old_arrivals, spec, old_fired, ids)
        == input_signature(tokens[prompt:], arrivals, spec, fired, ids),
        "mask_identity": expected_model == [(t.id, t.reply, t.think) for t in tokens if t.model]
        and before[:prompt] == tokens[:prompt],
        "reply_identity": [t.id for t in before if t.reply] == [t.id for t in tokens if t.reply],
        "monotone_clocks": all(a.clock <= b.clock for a, b in zip(tokens, tokens[1:])),
        "max_len": len(tokens) <= max_len,
    }
    if not all(checks.values()):
        raise ValueError(f"{ex['id']}: boundary gates failed {checks}")
    model = [t.model for t in tokens]
    provenance = dict(delay_steps=sum(delays), added_tokens=sum(delays), source=str(source))
    updated = dict(ex, input_ids=[t.id for t in tokens], model=model, boundary_open=provenance,
                   clock_at=[t.clock for t in tokens], arrivals=arrivals, fired=fired)
    selected = dict(receipt, model=mix.compact_mask(model), reply=mix.compact_mask([t.reply for t in tokens]),
                    think=mix.compact_mask([t.think for t in tokens]), boundary_open=provenance)
    if is_math is not None:
        updated["boundary_edits"] = selected["boundary_edits"] = list(changes.values())
    return (updated, selected), outcomes, delays, moved_forced


def cancel_edit(ordinal, changes, outcomes, decisions, reason):
    kind = changes.pop(ordinal)["type"]
    outcomes[kind] -= 1
    if not outcomes[kind]:
        del outcomes[kind]
    outcomes[reason] += 1
    if decisions is not None:
        decisions[ordinal] = reason


def retained_text_spans(tokens, prompt, arrivals, ids):
    """Keep distinct user utterances and thought segments separate for number matching."""
    user = defaultdict(list)
    for arrival, _, start, stop in delivered_units(tokens, arrival_blocks(tokens, prompt, ids), arrivals):
        user[arrival[1]].extend(t.id for t in tokens[start:stop])
    thought, current = [], []
    for token in tokens[prompt:]:
        if token.id in (ids.r, ids.t, ids.end) and current:
            thought.append(current)
            current = []
        if token.think:
            current.append(token.id)
    if current:
        thought.append(current)
    return (*user.values(), *thought)


def opening_gate(tokens, point, change, ids, is_boundary):
    if point < 1 or tokens[point].id != ids.r or not tokens[point].model:
        return False
    if change["type"] == "forward_move":
        previous = tokens[point - 1]
        return bool(previous.model and previous.think and is_boundary(previous.id))
    return fill_precedes_opening(tokens, point, change["timers"], ids)


def wake_context(before, after, r_start, ids, prompt):
    result = Counter()
    if r_start is None:
        return result
    for label, tokens in (("w2", before), ("boundary", after)):
        point = next((i for i in opening_positions(tokens, ids, prompt) if tokens[i].model), None)
        if point is not None and tokens[point].clock >= r_start:
            result[label, "post_r"] += 1
            result[label, "wake"] += tokens[point - 1].id in ids.wake_k.values()
    return result


def coherence_tokens(tokens, prompt, start, point, ids, outcome):
    marker = next(i for i in range(point - 1, prompt - 1, -1) if tokens[i].id == ids.t)
    return dict(type=outcome,
                input=[t.id for a, b in arrival_blocks(tokens, prompt, ids) for t in tokens[a + 1:b]],
                kept_thought=[t.id for t in tokens[marker + 1:start] if t.think],
                dropped=[t.id for t in tokens[start:point] if t.think],
                reply=reply_ids(tokens, point, ids))


def reply_ids(tokens, point, ids):
    stop = next((i for i in range(point + 1, len(tokens)) if tokens[i].id in (ids.r, ids.t, ids.end)), len(tokens))
    return [t.id for t in tokens[point + 1:stop] if t.reply]


def branch_tokens(pair, parent_tokens):
    """Recover a branch's masked prefix and delayed teacher suffix clocks."""
    ex, receipt = pair
    branch = ex["branch"]
    point, delay = branch["o"], branch["delay_s"]
    late = point + 2 * delay
    clock = parent_tokens[point].clock
    clocks = [t.clock for t in parent_tokens[:point]]
    for _ in range(delay):
        clocks.extend((clock, clock + 1 + 5 * STEPS_PER_TICK))
        clock = clocks[-1]
    delta = clock - parent_tokens[point].clock
    clocks.extend(t.clock + delta for t in parent_tokens[point:point + len(ex["input_ids"]) - late])
    reply = mix.expand_mask(receipt["reply"], len(clocks))
    think = [0] * late + [t.think for t in parent_tokens[point:point + len(clocks) - late]]
    return [Token(*fields) for fields in zip(ex["input_ids"], clocks, ex["model"], reply, think, strict=True)]


def read_raw(wanted):
    for path, refs in wanted.items():
        with open_jsonl(str(path)) as stream:
            for line in stream:
                episode = json.loads(line)
                spec = episode["spec"]
                key = spec["id"], spec.get("round", 0), spec.get("cand", 0)
                if key in refs:
                    yield path, key, episode


def check_written(source, out, kind, edits, ids, is_boundary):
    """Check the written rows against the W2 projection and count actual opening contexts."""
    name = mix.KINDS[kind]
    checks = Counter()
    with (source / name).open("rb") as before, (out / name).open("rb") as after:
        for old_line, line in zip(before, after, strict=True):
            ex = json.loads(line)
            key = kind, ex["id"]
            if old_line != line and (key not in edits or ex != json.loads(json.dumps(edits[key][0]))):
                raise ValueError(f"{key}: boundary overlay changed an unexpected row")
            seq = ex["input_ids"]
            for i in thought_openings(ex, ids):
                checks["after_thinking"] += 1
                checks["mid_sentence"] += not is_boundary(seq[i - 1])
            if key in edits:
                first = next(i for i, (t, train) in enumerate(zip(seq, ex["model"])) if t == ids.r and train)
                checks["first_trained_r_at_boundary"] += first in thought_openings(ex, ids) and is_boundary(seq[first - 1])
    return checks


def apply(source, out, fixed, tok, cap_seconds, max_len, *, trim=False, b29=False, b30=False):
    """Write the boundary overlay and return the original pairs for the p3 provenance gates."""
    guarded = b29 or b30
    if guarded and not trim:
        raise ValueError("Guarded boundary opening requires boundary trimming")
    if b29 and b30:
        raise ValueError("Choose either B29 or B30 boundary rules")
    ids = Ids.of(tok)
    is_boundary = boundary_test(tok)
    is_math = math_token_test(tok) if trim else None
    receipts = {(r["kind"], r["id"]): r for r in mix.rows(source / "selection_ids.jsonl")}
    pending = defaultdict(dict)
    candidates = set()
    for kind in ("streaming", "branch"):
        for ex in mix.rows(source / mix.KINDS[kind]):
            sid = ex["id"]
            parent_id = sid.rsplit("#", 1)[0] if kind == "branch" else sid
            eligible = any(thought_openings(ex, ids))
            if eligible:
                candidates.add((kind, sid))
            if eligible or trim:
                pending[parent_id][kind, sid] = ex
    fixed_receipts = {r["id"]: r for r in mix.rows(fixed / "selection_ids.jsonl")
                      if r["kind"] == "streaming" and r["id"] in pending}
    wanted, *_ = cal.episode_sources(source / "train.jsonl", only_ids=pending.keys())
    fixed_wanted, *_ = cal.episode_sources(fixed / "train.jsonl", only_ids={
        sid for sid, rows in pending.items() if any(kind == "branch" and not ex["branch"].get("sleeping_listener")
                                                   for (kind, _), ex in rows.items())})
    baseline = json.loads((source / "manifest.json").read_bytes())
    plan_path = Path(baseline["timing_policy"]["plan"])
    plan = {row["id"]: row for row in mix.rows(plan_path) if row["id"] in pending}
    cap_steps = int(cap_seconds * policy.RATE)
    guard = None
    diagnostic_inputs = set()
    if guarded:
        from analysis.exp02 import timing_boundary_diag, timing_boundary_guard
        from analysis.exp02.timing_prepare import label_cache

        guard = timing_boundary_guard.continuation_test(tok, reply_limit=30 if b30 else 20)
        plan_report_path = plan_path.with_name("train_report.json")
        plan_report = json.loads(plan_report_path.read_bytes())
        label_paths = [Path(p) for p in plan_report["updates"]]
        threshold = plan_report["threshold"]
        labels, _ = label_cache(None, label_paths, threshold=threshold)
        diagnostic_inputs.update([plan_report_path, *label_paths])
    raw_wanted, addresses = defaultdict(set), {}
    raw_parents = {sid for sid, rows in pending.items() if candidates.intersection(rows)}
    raw_refs = {sid: (Path(path), receipts["streaming", sid])
                for path, refs in wanted.items() for sid, _ in refs.values() if sid in raw_parents}
    for path, refs in fixed_wanted.items():
        raw_refs.update((sid, (Path(path), fixed_receipts[sid])) for sid, _ in refs.values()
                        if any(key in candidates and key[0] == "branch" and not ex["branch"].get("sleeping_listener")
                               for key, ex in pending[sid].items()))
    for sid, (path, receipt) in raw_refs.items():
        if receipt.get("treatment") == "timing_policy":
            receipt = fixed_receipts[sid]
            path = Path(plan[sid]["input"])
        p = receipt["provenance"]
        key = p["spec_id"], p["round"], p["cand"]
        alternate = raw_candidate(path, receipt)
        if alternate != path:
            raw_wanted[alternate].add(key)
            addresses[sid] = alternate, key
    raw = {(path, key): episode for path, key, episode in read_raw(raw_wanted)}
    counts, edits, originals = defaultdict(Counter), {}, {}
    delays, moved_forced, checked = [], 0, set()
    wake_stats, samples = defaultdict(Counter), []
    guard_stats, diagnostic_rows, row_hold_edits = defaultdict(Counter), [], 0
    cap_by_ordinal, cap_by_reference = defaultdict(Counter), defaultdict(Counter)
    with ExitStack() as stack:
        for directory, matches in ((source, wanted), (fixed, fixed_wanted)):
            if not matches:
                continue
            stream = stack.enter_context((directory / mix.KINDS["streaming"]).open("rb"))
            index = ordering_index(stream)
            normalizer = wait_reply_normalizer({sid: receipts["streaming", sid] for sid in pending
                                                if ("streaming", sid) in receipts}, tok) if directory == source else None
            for sid, episode, _ in cal.selected_episodes(matches, normalize_reply=normalizer):
                parent = read_at(stream, index[sid])
                parent_receipt = receipts["streaming", sid] if directory == source else fixed_receipts[sid]
                parent_tokens, arrivals, _ = export_tokens(parent, parent_receipt, episode, ids)
                timing = parent.get("timing_policy", {})
                timing = timing.get("final_opening", timing)
                fired = [(i, start + delta, clock + delta)
                         for i, start, clock in episode.get("fired", ())
                         for delta in (timing["opening"] - timing["old"]
                                       if timing.get("timers") and clock >= timing["old"] else 0,)]
                for key, ex in pending[sid].items():
                    kind, _ = key
                    fixed_branch = kind == "branch" and not ex["branch"].get("sleeping_listener")
                    if fixed_branch != (directory == fixed):
                        continue
                    checked.add(key)
                    pair = ex, receipts[key]
                    tokens = branch_tokens(pair, parent_tokens) if kind == "branch" else parent_tokens
                    category = "wait" if ex["provenance"]["source"] == "p3_wait" else kind
                    fam = family(episode["spec"])
                    if key not in candidates:
                        wake_stats[category].update(wake_context(
                            tokens, tokens, final_r_start(episode["spec"], arrivals), ids, ex["prompt_len"]))
                        continue
                    path, _ = raw_refs[sid]
                    address = addresses.get(sid)
                    raw_episode = raw.get(address, episode)
                    continuation_path = address[0] if address in raw else path
                    row_stats = {"samples": []} if trim else None
                    if guarded:
                        decisions = {}
                        move_openings(pair, tokens, arrivals, fired, episode, raw_episode, continuation_path,
                                      cap_steps, ids, is_boundary, max_len, is_math=is_math, decisions=decisions)
                        diagnostic_rows.extend(timing_boundary_diag.late_openings(
                            ex, pair[1], tokens, opening_positions(tokens, ids, ex["prompt_len"]), episode, arrivals,
                            decisions, final_r_start(episode["spec"], arrivals), cap_steps, labels, threshold,
                            category, fam))
                    current_decisions = {} if b30 else None
                    moved, outcomes, row_delays, forced = move_openings(
                        pair, tokens, arrivals, fired, episode, raw_episode, continuation_path,
                        cap_steps, ids, is_boundary, max_len, is_math=is_math, row_stats=row_stats,
                        continuation_guard=guard, decisions=current_decisions, b30=b30)
                    if current_decisions is not None:
                        opens = opening_positions(tokens, ids, ex["prompt_len"])
                        first = next((i for i in opens if tokens[i].model), None)
                        first_post_r = first_post_r_opening(tokens, opens, final_r_start(episode["spec"], arrivals))
                        for ordinal, outcome in current_decisions.items():
                            point = opens[ordinal]
                            order = "first_trained" if point == first else "later_trained"
                            reference = "first_post_r" if point == first_post_r else "original_opening"
                            cap_by_ordinal[order][outcome] += 1
                            cap_by_reference[reference][outcome] += 1
                    counts[category, fam].update(outcomes)
                    if row_stats is not None:
                        wake_stats[category].update(row_stats["wake"])
                        guard_stats[fam].update(row_stats["guard"])
                        row_hold_edits += row_stats.get("row_hold_edits", 0)
                        samples.extend(dict(sample, id=ex["id"], family=fam) for sample in row_stats["samples"])
                    if moved != pair:
                        edits[key], originals[key] = moved, pair
                        delays.extend(row_delays)
                        moved_forced += forced
    if checked != {key for group in pending.values() for key in group}:
        raise ValueError("Some boundary-opening rows have no aligned teacher episode")
    raw_inputs = {path if path.is_file() else path.with_suffix(path.suffix + ".gz") for path in raw_wanted}
    metadata = dict(cap_s=cap_seconds, baseline_outputs=baseline["outputs"])
    if trim:
        metadata["trim"] = True
    if b29:
        metadata["b29"] = True
    if b30:
        metadata["b30"] = True
    manifest = write_overlay(out, source, edits, [], raw_inputs | diagnostic_inputs, baseline.get("mixfix"),
                             boundary_metadata=metadata)
    contexts = sum((check_written(source, out, kind, edits, ids, is_boundary)
                    for kind in ("streaming", "branch")), Counter())
    total = sum(counts.values(), Counter())
    outcome_keys = TRIM_OUTCOMES if trim else OUTCOMES
    if guarded:
        outcome_keys += ("continuation_guard",)
    n = sum(total[k] for k in outcome_keys)
    delays.sort()
    percentiles = {label: delays[round(p * (len(delays) - 1))] / policy.RATE if delays else None
                   for label, p in (("p50", .5), ("p90", .9), ("max", 1))}
    remaining = contexts["mid_sentence"]
    after_thinking = contexts["after_thinking"]
    first_boundary = contexts["first_trained_r_at_boundary"]
    report = dict(totals={k: total[k] for k in outcome_keys}, rows_moved=len(edits),
                  moved_open_at_cut_rows=moved_forced, max_len_capped=total["max_len_capped"], delay_s=percentiles,
                  added_tokens=sum(delays), baseline_trained_openings_after_thinking=n,
                  trained_openings_after_thinking=after_thinking, remaining_mid_sentence=remaining,
                  remaining_mid_sentence_share=remaining / after_thinking if after_thinking else 0,
                  moved_rows_first_trained_r_at_boundary=first_boundary,
                  moved_rows_first_trained_r_elsewhere=len(edits) - first_boundary,
                  by_row_type={kind: {fam: {k: group[k] for k in outcome_keys}
                                      for (typ, fam), group in sorted(counts.items()) if typ == kind}
                               for kind in ("streaming", "branch", "wait")})
    if trim:
        changes = [change for ex, _ in edits.values() for change in ex["boundary_edits"]]
        dropped = sorted(c["dropped_tokens"] for c in changes if "dropped_tokens" in c)
        fill_ticks = Counter(sum(c["timers"]) for c in changes if "timers" in c)
        timer_ticks = Counter(timer for c in changes for timer in c.get("timers", ()))
        opening_delays = sorted(c["delay_steps"] for c in changes)
        report.update(trim=True, per_opening_gate=dict(ok=True, checked=len(changes)),
                      dropped_thought_tokens=dict(total=sum(dropped), **quantiles(dropped, ("p50", "p90"))),
                      sleep_fill_ticks=dict(sorted(fill_ticks.items())), sleep_timer_ticks=dict(sorted(timer_ticks.items())),
                      opening_delay_change_s=quantiles(opening_delays, ("p50", "p90", "max"), policy.RATE),
                      post_r_first_opening_wake=wake_report(wake_stats))
        sample = coherence_sample(samples, tok, seed=2 if b30 else 1 if b29 else 0)
        if sample:
            sample_file = ("coherence_sample_b30.jsonl" if b30 else
                           "coherence_sample_b29.jsonl" if b29 else "coherence_sample.jsonl")
            mix.write_rows(out.parent / sample_file, sample)
        report["coherence_sample_rows"] = len(sample)
        if guarded:
            diagnostic_path = out.parent / "w2_opening_diagnosis.jsonl"
            mix.write_rows(diagnostic_path, sorted(diagnostic_rows, key=lambda row: (row["id"], row["opening_ordinal"])))
            by_family = {fam: guard_report(count) for fam, count in sorted(guard_stats.items())}
            report.update(remaining_mid_sentence_share_original=remaining / n if n else 0,
                          continuation_guard_by_family=by_family,
                          dolly_k0_guard_over_30_percent=by_family.get("dolly_k0", {}).get("share", 0) > .3,
                          other_edits_held_by_guard=row_hold_edits,
                          late_original_tick=sum(c.get("late_original_tick", False) for c in changes),
                          late_original_tick_by_type=dict(Counter(
                              c["type"] for c in changes if c.get("late_original_tick"))),
                          opening_diagnosis=timing_boundary_diag.summarize(diagnostic_rows))
            report["b30" if b30 else "b29"] = True
            if b30:
                report.update(cap_by_opening_ordinal=cap_by_ordinal, cap_by_reference=cap_by_reference,
                              guard_reply_tokens=30, coherence_sample_seed=2)
    return manifest, report, originals


def quantiles(values, labels, scale=1):
    percentiles = {"p50": .5, "p90": .9, "max": 1}
    return {k: values[round(percentiles[k] * (len(values) - 1))] / scale if values else None for k in labels}


def wake_report(groups):
    def fractions(counts):
        return {key: dict(post_r=count, after_wake=counts[key, "wake"],
                          share=counts[key, "wake"] / count if count else 0)
                for key in ("w2", "boundary") for count in (counts[key, "post_r"],)}

    return dict(all=fractions(sum(groups.values(), Counter())),
                by_row_type={kind: fractions(counts) for kind, counts in sorted(groups.items())})


def guard_report(counts):
    candidates = counts["candidates"]
    reasons = {k: v for k, v in counts.items() if k != "candidates"}
    hits = sum(reasons.values())
    return dict(hits=hits, candidates=candidates, share=hits / candidates if candidates else 0, reasons=reasons)


def coherence_sample(candidates, tok, *, seed=0):
    rng = random.Random(seed)
    pool = sorted(candidates, key=lambda row: (row["id"], row["type"]))
    rng.shuffle(pool)
    selected, used = [], set()
    quotas = [
        (8, lambda row: row["type"] == "trim" and row["family"] in MATH_FAMILIES),
        (4, lambda row: row["type"] == "fragment_drop"),
    ]
    if seed:
        quotas.append((4, lambda row: row["type"] == "trim" and row["family"] == "dolly_k0"))
    quotas.append((4 if seed else 8, lambda row: True))
    for quota, eligible in quotas:
        for row in pool:
            if row["id"] in used or not eligible(row):
                continue
            selected.append(row)
            used.add(row["id"])
            quota -= 1
            if not quota:
                break

    def decode(tokens):
        return tok.decode(tokens, clean_up_tokenization_spaces=False)

    return [dict(id=row["id"], family=row["family"], type=row["type"], input=decode(row["input"]),
                 original_thought=(decode(row.get("original_kept", row["kept_thought"]))
                                   + (f"[[DROP]]{decode(row['dropped'])}[[/DROP]]" if row["dropped"] else "")),
                 kept_thought=decode(row["kept_thought"]), reply=decode(row["reply"])) for row in selected]
