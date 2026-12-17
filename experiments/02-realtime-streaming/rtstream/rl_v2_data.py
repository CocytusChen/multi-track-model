"""Fixed training schedule and approved wait panel for main_v2."""
from collections import Counter, defaultdict
import hashlib
import json
import random

from analysis.exp02.null_definitions import template
from analysis.exp02.timing_policy import wait_rule
from . import rl_native_data as data, rl_native_paired as paired

WAIT_SHA = "f55eda0438e39499857d4681cae6a3b703e0b3bdb488d5443ed5202639fb8141"
CUES_SHA = "1e608e763d647c478d6065d3d6316f5375d3910f6e370ad5862380a1e627be06"
WORDING_SHA = "403e4f678822bdece75508aa7b4a73d689cf02c2c66dd5949433955aa5366c9c"
FAMILIES = {"dolly": "ask_wait", "gsm8k": "will_continue"}
QUOTAS = {f"{family}/{mode}": n for family, counts in {
    "A/corr": (4, 1, 1), "A/dolly": (9, 1, 1), "A/gsm8k": (3, 1, 1),
    "A/dolly/ask_wait": (1, 0, 0), "A/gsm8k/will_continue": (1, 0, 0),
    "A/explicit_wait/after_reply": (2, 0, 0),
    "A/null/inside": (1, 0, 0), "A/null/after_input": (1, 0, 0),
    "A/null/in_reply": (1, 0, 0), "A/null/after_reply": (4, 1, 1),
    "B/math_train": (13, 0, 0), "C/dolly": (16, 0, 0),
}.items() for mode, n in zip(("speech", "paste", "typing"), counts, strict=True) if n}


def stratum(s):
    family = s.get("set") if s["streams"] == "B" else s["task"]
    if s.get("remark_class") == "explicit_wait":
        family = "explicit_wait"
    if family in ("null", "explicit_wait"):
        family += "/" + s["event_pos"]
    elif s.get("wait_cat"):
        family += "/" + s["wait_cat"]
    return f"{s['streams']}/{family}/{s['kind']}"


def counts(groups):
    actual = Counter(map(stratum, groups))
    if actual != QUOTAS or len(groups) != 64:
        raise ValueError(f"Unexpected v2 strata {actual}")
    return actual


def schedule(buckets, seed):
    """Materialize 20 steps so the step number also determines refill state."""
    grouped = defaultdict(list)
    for pool in buckets.values():
        for s in pool:
            grouped[stratum(s)].append(s)
    if grouped.keys() != QUOTAS.keys():
        raise ValueError("Missing or unexpected v2 strata")
    rng = random.Random(f"{seed}/main_v2")
    remaining = defaultdict(list)
    result = []
    for _ in range(20):
        groups = []
        for key, n in QUOTAS.items():
            for _ in range(n):
                if not remaining[key]:
                    remaining[key] = sorted(grouped[key], key=lambda s: s["id"])
                    rng.shuffle(remaining[key])
                groups.append(remaining[key].pop())
        counts(groups)
        rng.shuffle(groups)
        result.append(groups)
    return result


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def wording(folder):
    manifest = folder / "manifest.json"
    specs = folder / "specs_null_v2.jsonl"
    meta = json.loads(manifest.read_bytes())
    if data.digest(manifest) != WORDING_SHA or data.digest(specs) != meta["sha256"]:
        raise ValueError("Held-out wording changed")
    items = list(data.rows(specs))
    reserved = {template(s["event_text"]) for s in items}
    if len(items) != 480 or len(reserved) != meta["templates"] or len(reserved) != 48:
        raise ValueError("Incomplete wording bank")
    return reserved, items


def leaks(s, reserved, strings=()):
    texts = [s.get("event_text"), s.get("wait_cue"), s.get("text")]
    texts.extend(e.get("text") for e in s.get("events", []))
    for t in filter(None, texts):
        folded = t.casefold()
        if template(t) in reserved or any(x in folded for x in strings):
            return True
    return False


def after_wait(s):
    """Move the approved training cue out of main input into a live P2 event."""
    cue = s["wait_cue"]
    if s["text"].count(cue) != 1 or s["events"]:
        raise ValueError("Ambiguous wait cue")
    base = {k: v for k, v in s.items() if not k.startswith("wait_") and k not in ("long_wait", "heard")}
    event = dict(kind="interject", label="irrelevant", text=cue, anchor="reply_end", offset_s=1.,
                 response_needed=False)
    result = dict(base, id=s["id"] + "/after_reply", text=" ".join(s["text"].replace(cue, " ").split()),
                  filler_until_word=0, events=[event], remark_class="explicit_wait",
                  event_sem=event["label"], event_pos="after_reply", event_text=cue)
    if data.keys(result) - {result["id"]} != data.keys(s) - {s["id"]}:
        raise ValueError("Wait question or source changed")
    return result


def propose(waits, index, blocked, reserved):
    """Reproduce the approved panel, preferring existing hash holdouts."""
    candidates, rejected = defaultdict(list), {}
    for s in waits:
        if s.get("wait_cat") != FAMILIES.get(s["task"]) or wait_rule(s) != "A":
            continue
        if not s.get("long_wait") or not s.get("wait_cue") or s["kind"] != "speech":
            raise ValueError("Malformed wait source")
        why = data.overlap(index, s)
        if not data.keys(s).isdisjoint(blocked):
            why.add("locked")
        if leaks(s, reserved):
            why.add("wording")
        if why:
            rejected[s["id"]] = sorted(why)
        else:
            candidates[s["task"]].append(dict(s, streams="A"))
    selected = []
    seen = set()
    for task in FAMILIES:
        ordered = sorted(candidates[task], key=lambda s: (not data.held(s["id"]), fingerprint(s["id"])))
        n = 0
        for s in ordered:
            if n < 50 and data.keys(s).isdisjoint(seen):
                selected.append(s)
                seen.update(data.keys(s))
                n += 1
        if n != 50:
            raise ValueError("Wait proposal needs review")
    return selected, [s for group in candidates.values() for s in group], rejected


def build(storage, args):
    root = storage / "runs/timing/rl_n1d160"
    lock = root / "train_code4/lock"
    source = storage / "runs/rt_p3/wait_scale2/specs_all.json"
    if (data.digest(source) != WAIT_SHA or data.digest(lock / "heldout.jsonl") != paired.HELDOUT
            or data.digest(lock / "holdout_subsample.json") != paired.LOCK):
        raise ValueError("Unexpected wait source or panel")
    buckets, hold, excluded, info = data.pools(storage, args.timing_pool, args.math_pool)
    panel = data.monitor_sample(hold, args.seed)
    if (hold != list(data.rows(lock / "heldout.jsonl"))
            or [s["id"] for s in panel] != json.loads((lock / "holdout_subsample.json").read_bytes())
            or any(wait_rule(s) == "A" for s in panel)):
        raise ValueError("Changed locked panel. Review wait proposal")
    reserved, wording_items = wording(root / "diag_null/v2/heldout_wording")
    strings = {s["event_text"].casefold() for s in wording_items}
    cue_file = source.with_name("train_cues.json")
    if data.digest(cue_file) != CUES_SHA:
        raise ValueError("Changed training wordings")
    cues = json.loads(cue_file.read_bytes())
    blocked = set().union(*(data.keys(s) for s in hold + wording_items))
    waits, eligible, rejected = propose(json.loads(source.read_bytes()), data.exclusions(storage), blocked, reserved)
    if any(s["wait_cue"] not in cues[s["wait_cat"]] for s in eligible):
        raise ValueError("Non-training wait wording")
    after_panel = list(map(after_wait, waits))
    if any(leaks(s, reserved, strings) for s in waits + after_panel):
        raise ValueError("Held-out wording in wait panel")
    blocked.update(*(data.keys(s) for s in after_panel + waits + [s for s in eligible if data.held(s["id"])]))
    excluded.update(blocked)
    excluded.update("chat/" + k for k in blocked if k.startswith("gsm8k_train/"))
    # Carry every matching timing ID into survival_batches, including aliases.
    for s in data.rows(args.timing_pool):
        if not data.keys(s).isdisjoint(blocked) or leaks(s, reserved, strings):
            excluded.add(s["id"])
    buckets["timing"].extend(eligible)
    removed = set()
    for key, pool in buckets.items():
        keep = []
        for s in pool:
            if (s["id"] in excluded or data.held(s["id"]) or not data.keys(s).isdisjoint(blocked)
                    or leaks(s, reserved, strings)):
                removed.add(s["id"])
            elif stratum(s) in QUOTAS:
                keep.append(s)
        buckets[key] = keep
    # Derive only from surviving inside waits. Apply the hash split to the new IDs as well.
    after = [after_wait(s) for s in buckets["timing"] if s.get("wait_cat")]
    buckets["timing"].extend(s for s in after if not data.held(s["id"]) and s["id"] not in excluded)
    excluded.update(removed)
    train = [s for pool in buckets.values() for s in pool]
    if any(leaks(s, reserved, strings) or not data.keys(s).isdisjoint(blocked) for s in train):
        raise ValueError("Evaluation overlap in training")
    manifest = dict(panel_sha=paired.LOCK, heldout_sha=paired.HELDOUT, wait_sha=WAIT_SHA,
                    wording_sha=WORDING_SHA, templates=sorted(reserved), template_overlap=0,
                    wording_strings=len(strings), string_overlap=0, cues_sha=CUES_SHA,
                    after_wait_panel_sha=fingerprint(after_panel),
                    wait_ids=[s["id"] for s in waits], wait_panel_sha=fingerprint(waits),
                    wait_rejections=rejected, excluded_keys=sorted(excluded), pool_sha=fingerprint(train),
                    strata=Counter(map(stratum, train)), quotas=QUOTAS, seed=args.seed,
                    inputs={k: v for k, v in info.items() if k != "heldout_ids"})
    return (buckets, hold, excluded, info), waits, manifest
