"""Phase-2 native check-in labels, matched episode edits and atomic pair sampling."""
from collections import Counter
import math
import random

from analysis.exp02 import decision_head_h1 as h1, timing_policy as policy
from rtstream.format import STEPS_PER_TICK, bucket
from smodel import joint_head_data as data, joint_head_native as native

RATE = policy.RATE


def checkin_exception(points, converted, start, stop):
    """Override N1d's within-turn and causal masks only for an outstanding rule-B check-in.

    The opening consumes the event. In particular a probe or wake after that
    opening cannot re-arm it, even in the original window or overdue tail.
    """
    window = 1 + max((p[3] for p in converted), default=-1)
    pending = True
    result = []
    for p, pos in zip(points, converted, strict=True):
        clock = p["clock"]
        if start <= clock < stop:
            target = h1.SURVIVE
            elapsed = clock - start
            if pending and 8 * RATE <= elapsed <= 10 * RATE:
                target = h1.WINDOW
            elif pending and 10 * RATE < elapsed <= 12 * RATE:
                target = h1.OVERDUE
            if p["is_opening"]:
                if target == h1.SURVIVE:
                    raise ValueError("Invalid or repeated rule-B opening")
                pending = False
            pos = (*pos[:2], target, window if target == h1.WINDOW else -1, -1)
        result.append(pos)
    return result


def convert(trace, markers, points, *, checkin=None):
    lookup = h1.contexts(trace, markers, points)
    converted, counts, _ = native.native_targets(points, within_turn="teacher_event", lookup=lookup,
                                                 kind="streaming")
    if checkin is not None:
        start, stop = policy.wait_window(trace["spec"])
        i, = (i for i, p in enumerate(points) if p["is_opening"] and start <= p["clock"] < stop)
        p = points[i]
        if policy.wait_rule(trace["spec"]) != "B" or p["clock"] != checkin:
            raise ValueError("Expected the BT4 rule-B opening")
        counts["within"] = int(lookup[p["index"]][0] == "within")
        counts["before_survive"] = int(converted[i][2] == h1.SURVIVE)
        converted = checkin_exception(points, converted, start, stop)
        if converted[i][2] != h1.WINDOW:
            raise ValueError("Missing check-in WINDOW")
        counts["open_window"] = 1
        for p, pos in zip(points, converted, strict=True):
            if start <= p["clock"] < stop:
                counts["wait_" + h1.TARGETS[pos[2]]] += 1
                if p["clock"] - start < 8 * RATE:
                    counts["pre_survive"] += int(pos[2] == h1.SURVIVE)
                if p["clock"] > checkin:
                    counts["post_survive"] += int(pos[2] == h1.SURVIVE)
    return converted, counts


def twin(trace, cue, tok, markers):
    """Append a cue to the onset delivery, then close up the removed reply's clock interval."""
    spec, ids, clocks = trace["spec"], trace["ids"], trace["clock_at"]
    start, stop = policy.wait_window(spec)
    payload = tok.encode(" " + cue, add_special_tokens=False)
    arrivals = [list(a) for a in trace["arrivals"]]
    onset, = (a for a in arrivals if a[0] == start and a[1] == 0)
    marker, = (i for i, t in enumerate(clocks) if t == start and ids[i] in markers.in_d.values())
    insert = marker + 1 + onset[3]
    onset[3] += len(payload)
    opening = ids.index(markers.r, trace["prompt_len"])
    close = ids.index(markers.end, opening)
    # [/] queues a <now> observation. Some exported traces flush this
    # immediately after the following sleep, just before its wake.
    now, = (i for i in (close + 1, close + 2) if ids[i] in markers.now_s.values())
    delta = close + 1 - opening
    if not insert < opening or clocks[close] - clocks[opening] + 1 != delta:
        raise ValueError("Unexpected check-in span")
    keep = [i for i in range(insert, len(ids)) if not opening <= i <= close and i != now]
    edited = dict(trace, clock=trace["clock"] - delta, arrivals=arrivals)
    for k, extra in (("ids", payload), ("roles", ["env"] * len(payload)), ("clock_at", [start] * len(payload))):
        edited[k] = trace[k][:insert] + extra + [trace[k][i] - (delta if i > close else 0)
                                                  if k == "clock_at" else trace[k][i] for i in keep]
    for a in arrivals:
        if a[0] >= stop:
            a[0] -= delta
            if len(a) > 4 and a[4] is not None:
                a[4] -= delta
    units = [list(u) for u in spec["units"]]
    units[onset[2]][1] += " " + cue
    for u in units[onset[2] + 1:]:
        u[0] -= delta / RATE
    # Store times slightly inside their ceil-to-step buckets to avoid float roundoff.
    edited["spec"] = dict(spec, units=units, wait_rule="A", wait_cue=cue, checkin_text=None, checkin=None,
                          wait_window=[(start - .01) / RATE, (stop - delta - .01) / RATE])
    verify_twin(trace, edited, payload, markers)
    return edited


def verify_twin(original, edited, payload, markers):
    """Independent inverse diff over IDs, roles, absolute clocks and arrival schedule."""
    start, stop = policy.wait_window(original["spec"])
    old = list(zip(original["ids"], original["roles"], original["clock_at"], strict=True))
    new = list(zip(edited["ids"], edited["roles"], edited["clock_at"], strict=True))
    at = next(i for i, (_, role, t) in enumerate(old) if t >= start and role == "model")
    if not payload or new[at:at + len(payload)] != [(token, "env", start) for token in payload]:
        raise ValueError("Cue is not in the pause-onset user payload")
    del new[at:at + len(payload)]
    first, final = [i for i, (token, role, _) in enumerate(old) if token == markers.r and role == "model"]
    close = next(i for i in range(first, final) if old[i][0] == markers.end)
    duration = old[close][2] + 1 - old[first][2]
    suffix = old[close + 1:]
    now = next(i for i, (token, _, _) in enumerate(suffix) if token in markers.now_s.values())
    if now > 1 or suffix.pop(now)[:2] != (markers.now_s[40], "env"):
        raise ValueError("Missing check-in close observation")
    expected = old[:first] + [(token, role, t - duration) for token, role, t in suffix]
    if (expected != new or edited["clock"] != original["clock"] - duration
            or policy.wait_window(edited["spec"]) != (start, stop - duration)
            or not start <= old[first][2] < stop <= old[final][2]
            or stop - duration - start < 8 * RATE):
        raise ValueError("Twin token, role or clock drift")
    for a, b in zip(original["arrivals"], edited["arrivals"], strict=True):
        expected = list(a)
        if a[0] == start:
            expected[3] += len(payload)
        if a[0] >= stop:
            expected[0] -= duration
            if len(a) > 4 and a[4] is not None:
                expected[4] -= duration
        if expected != list(b):
            raise ValueError("Twin arrival drift")


def silence_tail(trace, start, duration, markers, *, after_answer):
    """Extend to a hard horizon with 1 s sleeps and real wake observations. No target at the horizon."""
    if not 8 * RATE <= duration <= 30 * RATE:
        raise ValueError("Invalid silence length")
    result = dict(trace, clock=start + duration)
    for key in ("ids", "roles", "clock_at"):
        result[key] = trace[key].copy()

    def emit(token, role, clock):
        result["ids"].append(token)
        result["roles"].append(role)
        result["clock_at"].append(clock)

    if after_answer:
        elapsed = start - trace["arrivals"][-1][0]
        emit(markers.now_s[bucket(elapsed / STEPS_PER_TICK)], "env", start)
    for t in range(start, start + duration, 1 + 5 * STEPS_PER_TICK):
        if t > start:
            emit(markers.wake_k[5], "env", t)
        emit(markers.sleep_k[5], "model", t)
    return result


def batches_for(pairs, negatives, replay, *, seed=0, share=.08):
    """Draw replay in shuffled cycles. Each pair occupies one indivisible two-row slot."""
    rng = random.Random(seed)
    paired = [[dict(r, pair=f"{r['item']}/{draw}") for r in pair] for draw in range(2) for pair in pairs]
    extra = 2 * len(paired) + len(negatives)
    size = 64 * math.ceil(extra / (64 * share))
    # Each batch gets four CE-bearing teachers. Replace rollout slots with
    # complete pairs or individual S-only rows. Match by length within each pool.
    n = size // 8

    def draw(pool, count):
        if count < 0 or (count and not pool):
            raise ValueError("Invalid replay draw")
        result = []
        while len(result) < count:
            result.extend(rng.sample(pool, min(len(pool), count - len(result))))
        return sorted(result, key=lambda r: len(r["input_ids"]))

    teachers = draw([r for r in replay if r["kind"] != "rollout"], 4 * n)
    rollouts = draw([r for r in replay if r["kind"] == "rollout"], 4 * n - extra)
    slots = paired + [[r] for r in negatives]
    if len(slots) > n:
        raise ValueError("Too many contrast groups")
    slots += [[] for _ in range(n - len(slots))]
    rng.shuffle(slots)
    groups = sorted((s for s in slots if s), key=lambda s: len(s[0]["input_ids"]))
    result, offset, j = [], 0, 0
    for i, slot in enumerate(slots):
        if slot:
            slot = groups[j]
            j += 1
        need = 4 - len(slot)
        batch = teachers[i * 4:i * 4 + 4] + rollouts[offset:offset + need] + slot
        offset += need
        rng.shuffle(batch)
        data.check_pairs(batch)
        result.append(batch)
    rng.shuffle(result)
    return result


def load_batches(timing, *, option_b=False, splice=False):
    """Load frozen micro-batches in order and the original disjoint CE guard."""
    from analysis.exp02 import decision_head as h0
    from analysis.exp02.rl_eot_calibration import rows

    if splice and not option_b:
        raise ValueError("Silence splice requires option B")
    root = timing / "checkin_p2" / ("build_b2" if splice else "build_b" if option_b else "build")
    stats = h0.read_json(root / "manifest.json")
    path = root / "mix.jsonl.gz"
    if h0.sha256(path) != stats["data_sha256"] or stats["checkin_tail"] != 12:
        raise ValueError("Phase-2 frozen mix differs from its manifest")
    batches = list(rows(path))
    if splice and (not stats.get("splice") or native.position_digest(batches) != stats["positions_sha256"]):
        raise ValueError("Missing splice or invalid positions")
    pairs = Counter()
    for batch in batches:
        if len(batch) != 8:
            raise ValueError("Invalid phase-2 micro-batch")
        data.check_pairs(batch)
        pairs.update(r["item"] for r in batch if r.get("part") == "checkin")
    if len(pairs) != 451 or set(pairs.values()) != {2} or len(batches) != stats["steps"] * 8:
        raise ValueError("Incomplete phase-2 epoch")
    if option_b:
        if stats["steps"] != 204 or sum(len(r["kl_indices"]) for b in batches for r in b
                                        if "part" not in r) != stats["kl_tokens"]:
            raise ValueError("Invalid option B epoch or KL masks")
    guard_path = timing / "b36/mix/guard.jsonl.gz"
    if h0.sha256(guard_path) != stats["files"]["b36/mix/guard.jsonl.gz"]:
        raise ValueError("Phase-2 CE guard changed")
    guard = list(rows(guard_path))
    held = h0.read_json(timing / "b35/data.json")
    data.validate_rows(guard, set(held["heldout_items"]), guard=True)
    if len(guard) != 256 or {r["item"] for r in guard} != set(held["guard_items"]):
        raise ValueError("Invalid CE guard membership")
    return batches, guard, stats


KL_BETA = .02


def replay_kl(model, reference, block, pad, device):
    """Add the token-mean k3 gradient after the CE/S cap, before global clipping."""
    import torch

    from smodel.masks import single_collate
    from smodel.model import chunked_ce, hidden_states

    replay = [[r for r in batch if "part" not in r] for batch in block]
    count = sum(len(r["kl_indices"]) for batch in replay for r in batch)
    if not count:
        raise ValueError("Empty replay KL mask")
    total = 0.
    for batch in replay:
        if not batch:
            continue
        tokens = single_collate(batch, pad)
        mask = torch.zeros_like(tokens["input_ids"], dtype=torch.bool)
        for i, row in enumerate(batch):
            mask[i, row["kl_indices"]] = True
        mask = mask[:, :-1].to(device)
        tokens = {k: v.to(device) for k, v in tokens.items()}
        targets = tokens["input_ids"][:, 1:][mask]

        def nll(net):
            h = hidden_states(net, tokens, ms=False)[:, :-1][mask]
            return chunked_ce(net.lm_head, h, targets, chunk=1024)

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            with torch.no_grad():
                ref = nll(reference)
            log_ratio = nll(model) - ref
            kl = (log_ratio.expm1() - log_ratio).sum() / count
        (KL_BETA * kl).backward()
        total += kl.item()
    return dict(replay_kl=total, kl_tokens=count)
