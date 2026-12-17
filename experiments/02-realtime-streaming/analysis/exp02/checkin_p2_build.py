"""CPU-only phase-2 build. Run checkin_p2_sources first to reconstruct the two frozen epochs."""
from rtstream import paths as rtpaths

from collections import Counter, defaultdict
from itertools import product
import os
from pathlib import Path
import random
import re

from analysis.exp02 import decision_head as h0, decision_head_h1 as h1, timing_policy as policy
from analysis.exp02.checkin_p2_baseline import long_silences
from analysis.exp02.mix_export_eval import grams, load_para_whitelist, normalize, question, residual_grams
from analysis.exp02.rl_eot_calibration import rows
from analysis.exp02.timing_prepare import eval_paths
from rtstream.format import bucket, STEPS_PER_TICK
from smodel import joint_head_checkin as b36, joint_head_checkin_p2 as p2
from smodel import joint_head_data as data, joint_head_native as native, joint_head_restricted as rq

SEED = 0
PANEL = "64aca7e594a2985d0d9faa7d604f2e5a6fc3b7da0ca4ee5cbc7dc4c5662facfa"


def cue_templates():
    # Recombine clauses from B19's rule-A pool. No generative model calls.
    for prefix, obj in product(("Hold on while I check", "Wait while I find"),
                               ("the correct source.", "the right section in the report.", "the latest version.")):
        yield "ask_wait", f"{prefix} {obj}"
    for first, last in product(("Keep listening", "Wait", "Hold on"),
                               ("I have more to say.", "I'm still speaking.", "I'm not done yet.")):
        yield "will_continue", f"{first}, {last}"


def split_cues(specs, seed=SEED, *, reserved=()):
    """Stratify global wording keys by their full set of task/category memberships."""
    families, variants, counts = defaultdict(set), defaultdict(set), defaultdict(Counter)
    for s in specs:
        if policy.wait_rule(s) == "A":
            text = s["wait_cue"]
            key = normalize(text)
            family = s["task"] + "/" + s["wait_cat"]
            families[key].add(family)
            variants[key].add(text)
            counts[key][family] += 1
    for cat, text in cue_templates():
        key = normalize(text)
        variants[key].add(text)
        families[key].update(task + "/" + cat for task in ("gsm8k", "dolly"))
    strata = defaultdict(list)
    for key in sorted(families):
        strata[tuple(sorted(families[key])), bool(counts[key])].append(key)
    rng = random.Random(seed)
    held = set()
    for _, words in sorted(strata.items()):
        available = [k for k in words if k not in reserved]
        held.update(rng.sample(available, min(len(available), round(len(words) / 5))))
    result = {}
    for split in ("train", "heldout"):
        result[split] = {k: dict(texts=sorted(variants[k]), families=sorted(families[k]), rows=counts[k])
                         for k in sorted(families) if (k in held) == (split == "heldout")}
    return result


def wording_pattern(held):
    return re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(held))) + r")\b")


def prompt_grams(spec):
    """G1: remove the rendered shared PARA instructions, never an arbitrary matching span."""
    raw = question(spec)
    content = raw
    for constraint in spec.get("constraints") or ():
        text = constraint.get("text")
        if text:
            content = content.replace(text, " ")
    return grams(normalize(raw)), grams(normalize(content))


class Exclusions:
    def __init__(self, timing):
        panel = timing / "dolly_panel/panel_specs.jsonl"
        if h0.sha256(panel) != PANEL:
            raise ValueError("Unexpected Dolly panel")
        self.ids, self.raw, self.content, self.null = set(), defaultdict(set), defaultdict(set), set()
        self.sizes = Counter()
        self.whitelist = load_para_whitelist()
        self.forbidden = set()
        for suite, path in (eval_paths(timing.parents[1]) | {"panel": panel}).items():
            for spec in rows(path):
                self.sizes[suite] += 1
                self.ids.add(spec["id"])
                self.forbidden.update(residual_grams(question(spec), self.whitelist))
                raw, content = prompt_grams(spec)
                self.raw[suite].update(raw)
                self.content[suite].update(content)
                if spec["task"] == "null":
                    self.null.update(normalize(t) for t in [spec.get("event_text"), spec.get("remark"),
                                     *(e.get("text") for e in spec.get("events", []))] if t)
                    if spec.get("null_remark"):
                        self.null.add(normalize(spec["text"]))

    def hits(self, spec):
        raw, content = prompt_grams(spec)
        return ([k for k, v in self.raw.items() if not raw.isdisjoint(v)],
                [k for k, v in self.content.items() if not content.isdisjoint(v)])


def mask_d2(row, points, wait=(0, 0)):
    hits = list(b36.no_open_targets(points, row["labels"], wait))
    for p in hits:
        row["labels"][p["index"] - 1] = -100
    if any(b36.no_open_targets(points, row["labels"], wait)):
        raise ValueError("D2 target survived masking")
    return len(hits)


def label_row(trace, row, part, markers, positions, audit, *, checkin=None, silence=None):
    points = positions(trace)
    targets, counts = p2.convert(trace, markers, points, checkin=checkin)
    row = dict(row, positions=targets, part=part, kind=part, labels=row["labels"].copy())
    if part in ("rule_A", "null"):
        row.update(s_only=True, labels=[-100] * len(row["input_ids"]))
    if part in ("twin", "after"):
        # CE only on the complete, post-request reply, including its opening.
        ids = row["input_ids"]
        first = ids.index(markers.r)
        last = ids.index(markers.end, first)
        row["labels"] = [-100] * (first - 1) + ids[first:last + 1] + [-100] * (len(ids) - last)
    wait = policy.wait_window(trace["spec"]) or (0, 0)
    audit["d2_masked"][part] += mask_d2(row, points, wait)
    if silence:
        start, stop = silence
        indices = [p["index"] for p in points if start <= p["clock"] < stop]
        if (not indices or any(pos[2] != h1.SURVIVE or p["is_opening"]
                               for p, pos in zip(points, targets, strict=True) if start <= p["clock"] < stop)
                or any(label != -100 for label, t in zip([-100] + row["labels"][:-1], trace["clock_at"], strict=True)
                       if start <= t < stop)):
            raise ValueError(f"{row['id']}: contrast not S-only throughout silence")
        row.update(silence=list(silence), silence_indices=indices)
    if checkin is not None:
        spec = trace["spec"]
        group = audit["families"][spec["task"] + "/" + spec["wait_cat"]]
        group.update(counts)
        group["rows"] += 1
        if row["labels"].count(markers.r) != 2:
            raise ValueError("Missing check-in or answer CE")
        row["checkin_index"] = row["input_ids"].index(markers.r)
        row["silence"] = list(wait)
    if part != "checkin" and any(row["labels"][i - 1] not in (-100, markers.r) for i, *_ in targets):
        raise ValueError("Contrast contains listening-mode no-open CE")
    if len(row["input_ids"]) != len(row["labels"]) or trace["ids"] != row["input_ids"]:
        raise ValueError("Label alignment failure")
    return row


def build_waits(timing, examples, cues, exclusion, tok, markers, positions, labels, audit, *, output=None):
    rng = random.Random(SEED)
    by_family = defaultdict(list)
    for key, entry in cues["train"].items():
        for family in entry["families"]:
            by_family[family].append(key)
    draws = defaultdict(list)
    root = timing / "b36/mix"
    if h0.sha256(root / "mix.jsonl.gz") != "0750e018f3acff441e4d7d2cc4cfa4554339dc0390dac9dd86cabbbcd4538ae0":
        raise ValueError("B36 mix changed")
    frozen = {r["item"]: r for b in rows(root / "mix.jsonl.gz") for r in b if r["kind"] == "wait_B"}
    pairs, explicit, diffs = [], [], []
    for tr, row, clock in sorted(examples, key=lambda x: x[1]["id"]):
        spec = tr["spec"]
        start, stop = policy.wait_window(spec)
        if clock is None and normalize(spec["wait_cue"]) not in cues["train"]:
            continue
        raw, hits = exclusion.hits(spec)
        if (hits or row["item"] in exclusion.ids
                or exclusion.forbidden & residual_grams(question(spec), exclusion.whitelist)):
            raise ValueError(f"Contaminated wait {row['item']} {hits}")
        if clock is None:
            a = label_row(tr, row, "rule_A", markers, positions, audit, silence=(start, stop))
            explicit.append(dict(a, cue=spec["wait_cue"], family=spec["task"] + "/" + spec["wait_cat"]))
            audit["raw_hits"]["rule_A"].update(raw)
            continue
        if b36.checkin_alignment(tr, labels, clock)[0] != 0:
            raise ValueError("Label and eval onset differ")
        positive = label_row(tr, row, "checkin", markers, positions, audit, checkin=clock)
        saved = frozen.pop(row["item"])
        if any(positive[k] != saved[k] for k in ("input_ids", "labels")):
            raise ValueError("B36 check-in or D2 mask changed")
        cat = "ask_wait" if spec["wait_cat"] == "implicit" else "will_continue"
        family = spec["task"] + "/" + cat
        if not draws[family]:
            draws[family] = sorted(by_family[family])
            rng.shuffle(draws[family])
        cue = cues["train"][draws[family].pop()]["texts"][0]
        edited = p2.twin(tr, cue, tok, markers)
        twin = dict(row, id=row["id"] + "#twin", input_ids=edited["ids"], labels=[], cue=cue, family=family)
        twin = label_row(edited, twin, "twin", markers, positions, audit, silence=policy.wait_window(edited["spec"]))
        answer = edited["ids"].index(markers.r)
        source_answer = tr["ids"].index(markers.r, positive["checkin_index"] + 1)
        if tr["ids"][source_answer:] != edited["ids"][answer:]:
            raise ValueError("Answer text changed")
        diffs.append(dict(item=row["item"], cue=cue, cue_family=family,
                          cue_tokens=tok.encode(" " + cue, add_special_tokens=False),
                          checkin_index=positive["checkin_index"], checkin_clock=clock, onset=start,
                          next_arrival=stop, clock_shift=edited["clock"] - tr["clock"],
                          answer_indices=[source_answer, answer],
                          answer_clocks=[tr["clock_at"][source_answer], edited["clock_at"][answer]]))
        pairs.append((positive, twin))
        audit["raw_hits"]["checkin"].update(raw)
        audit["raw_hits"]["twin"].update(raw)
    if frozen or len(pairs) != 451:
        raise ValueError("Incomplete B36 check-in reconstruction")
    h0.save_json((output or timing / "checkin_p2/build") / "twin_diffs.json", diffs)
    return pairs, explicit


def replay_audit(timing, markers, positions, labels, exclusion):
    """Audit each distinct replay trace once, including branches and the original chat prompts."""
    root = timing / "b38/N1d"
    stats = h0.read_json(root / "labels_report.json")["training"]
    path = root / "mix.jsonl.gz"
    if stats["within_turn"] != "teacher_event" or h0.sha256(path) != stats["data_sha256"]:
        raise ValueError("Unexpected N1d mix")
    pending = {(r["kind"], r["id"]): r for b in rows(path) for r in b}
    for key, tr in rows(timing / "checkin_p2/build/scratch/sources.jsonl.gz"):
        kind, sid = key
        row = pending.pop((kind, sid))
        spec = tr["spec"]
        if row["input_ids"] != tr["ids"]:
            raise ValueError(f"Different source tokens for {sid}")
        raw, content = exclusion.hits(spec)
        blocked = bool({sid, row["item"], spec["id"]} & exclusion.ids)
        d2, shares = [], {}
        if kind != "chat":
            if kind != "rollout":
                d2 = [p["index"] for p in b36.no_open_targets(positions(tr), row["labels"], (0, 0))]
            after, null = long_silences(tr, markers)
            eligible = any(a.kind == "checkin" for a in policy.timeline(
                spec, tr["arrivals"], labels, end=tr["clock"], threshold=.5))
            shares = dict(after=after, null=null, explicit=policy.wait_rule(spec) == "A",
                          eligible=eligible and spec["task"] == "null", all_due=eligible)
        yield dict(key=key, raw=raw, content=content, blocked=blocked, d2=d2, shares=shares)
    if pending:
        raise ValueError("Missing N1d sources")


def audit_sources(timing):
    _, markers, labels, positions, _ = rq.position_inputs(timing)
    h0.save_positions_manifest(timing / "checkin_p2/build/scratch/replay_audit.jsonl.gz",
                               replay_audit(timing, markers, positions, labels, Exclusions(timing)))


def null_trace(source, text, tok, markers):
    """Render a training remark as one input unit after the original listening prompt."""
    n = source["prompt_len"]
    payload = tok.encode(text, add_special_tokens=False)
    start = max(1, round(len(text.split()) * policy.RATE / 2.5))
    ids = source["ids"][:n] + [markers.sleep, markers.in_d[bucket(start / STEPS_PER_TICK)]] + payload
    spec = dict(task="null", null_remark=True, text=text, events=[], id=source["spec"]["id"],
                units=[[start / policy.RATE, text, False]])
    return dict(ids=ids, roles=["env"] * n + ["model"] + ["env"] * (1 + len(payload)),
                clock_at=[0] * (n + 1) + [start] * (1 + len(payload)), clock=start,
                prompt_len=n, spec=spec, arrivals=[[start, 0, 0, len(payload), 0]])


def build_replay(timing, tok, markers, positions, exclusion, audit):
    forbidden, whitelist = exclusion.forbidden, exclusion.whitelist
    root = timing / "checkin_p2/build/scratch"
    receipts = {tuple(r["key"]): r for r in rows(root / "replay_audit.jsonl.gz")}
    pool, remarks = defaultdict(list), {}
    for key, tr in rows(root / "sources.jsonl.gz"):
        rec = receipts[tuple(key)]
        spec = tr["spec"]
        sid, task = spec["id"], spec["task"]
        if rec["content"] or rec["blocked"] or forbidden & residual_grams(question(spec), whitelist):
            raise ValueError(f"Replay contamination {sid}")
        if key[0] != "streaming":
            continue
        if task == "null":
            text = spec.get("event_text")
            if text and normalize(text) not in exclusion.null and not forbidden & grams(normalize(text)):
                remarks.setdefault(normalize(text), (tr, text))
        elif task in ("dolly", "gsm8k") and not spec.get("events") and not spec.get("incomplete_request"):
            opens = policy.opening_clocks(tr)
            if (len(opens) == 1 and tr["ids"][-1] == markers.end and tr["arrivals"]
                    and tr["arrivals"][-1][2] == len(spec["units"]) - 1
                    and 25 <= opens[0] - tr["arrivals"][-1][0] <= 70):
                pool[task].append(tr)
    rng = random.Random(SEED)
    contrasts = []
    for task, count in (("dolly", 203), ("gsm8k", 248), ("null", 451)):
        if task == "null":
            if not remarks:
                raise ValueError("No disjoint training remarks")
            audit["distinct_null"] = len(remarks)
            keys = sorted(remarks)
            sources = []
            while len(sources) < count:
                rng.shuffle(keys)
                sources.extend(null_trace(*remarks[k], tok, markers) for k in keys[:count - len(sources)])
        else:
            sources = rng.sample(sorted(pool[task], key=lambda tr: tr["spec"]["id"]), count)
        for i, tr in enumerate(sources):
            part = "null" if task == "null" else "after"
            sid = tr["spec"]["id"]
            start = tr["clock"] if part == "null" else tr["clock_at"][-1] + 1
            duration = rng.randint(8 * policy.RATE, 30 * policy.RATE)
            extended = p2.silence_tail(tr, start, duration, markers, after_answer=part == "after")
            row = dict(id=f"{sid}#{part}/{i}", item=sid, input_ids=extended["ids"], labels=[], family=task)
            if part == "null":
                row["remark"] = tr["spec"]["text"]
            raw, content = exclusion.hits(tr["spec"])
            if content or sid in exclusion.ids:
                raise ValueError(f"Contaminated {part} {sid}")
            audit["raw_hits"][part].update(raw)
            contrasts.append(label_row(extended, row, part, markers, positions, audit,
                                       silence=(start, start + duration)))
    replay = []
    mix = timing / "b38/N1d/mix.jsonl.gz"
    if h0.sha256(mix) != h0.read_json(mix.with_name("labels_report.json"))["training"]["data_sha256"]:
        raise ValueError("N1d mix drift")
    for batch in rows(mix):
        for row in batch:
            rec = receipts[row["kind"], row["id"]]
            if rec["d2"]:
                audit["excluded_replay"].update(rows=1, d2=len(rec["d2"]))
                continue
            replay.append(row)
    return contrasts, replay, receipts


def wording_gate(examples, tok, held, markers):
    """Check decoded text too, including distinct replay draws and words separated by timing markers."""
    pattern = wording_pattern(held)
    for row in examples:
        ids = row["input_ids"]
        decoded = tok.decode(ids, skip_special_tokens=True)
        if pattern.search(normalize(decoded)):
            raise ValueError(f"Held-out cue in {row['id']}")
        # A user's phrase can span deliveries separated by the teacher's thoughts.
        user, reading = [], False
        for token in ids:
            if token in markers.in_d.values():
                reading = True
            elif token >= markers.t:
                reading = False
            elif reading:
                user.append(token)
        if pattern.search(normalize(tok.decode(user))):
            raise ValueError(f"Held-out phrase in user stream {row['id']}")


def freeze(timing, batches, cues, audit, receipts, *, option_b=False, splice=None):
    source = timing / "checkin_p2/build"
    root = source if not option_b else source.with_name("build_b")
    if splice is not None:
        root = source.with_name("build_b2")
    parts, shares = defaultdict(Counter), Counter()
    held = set(h0.read_json(timing / "b35/data.json")["heldout_items"])
    wording_counts = {}
    for split, entries in cues.items():
        wording_counts[split] = dict(wordings=len(entries), families=Counter(
            f for e in entries.values() for f in e["families"]),
            rule_A_rows=sum((Counter(e["rows"]) for e in entries.values()), Counter()))
    for batch in batches:
        data.validate_rows(batch, held)
        for r in batch:
            part = r.get("part", "replay")
            parts[part].update(rows=1, tokens=len(r["input_ids"]), ce=sum(t != -100 for t in r["labels"]),
                               decisions=len(r["positions"]))
            if part == "replay":
                rec = receipts[r["kind"], r["id"]]
                shares.update(rec["shares"])
                audit["raw_hits"]["replay"].update(rec["raw"])
            else:
                shares[dict(checkin="eligible", rule_A="explicit", twin="explicit",
                            after="after", null="null")[part]] += 1
    stats = b36.accounting(batches)
    count = sum(stats["rows"].values())
    share = 1 - parts["replay"]["rows"] / count
    valid = .05 <= share <= .08 if not option_b else .269 <= share <= .271
    if not valid or shares["eligible"] > sum(shares[k] for k in ("explicit", "after", "null")):
        raise ValueError("Invalid contrast share")
    path = root / "mix.jsonl.gz"
    h0.save_positions_manifest(path, batches)
    digest = h0.sha256(path)
    (root / "mix.sha256").write_text(f"{digest}  {path.name}\n")
    h0.save_json(root / "case6_cues.json", cues)
    h0.save_json(root / "heldout_cues.json", cues["heldout"])
    log = list(rows(timing / "b38/N1d160/train_log.jsonl"))
    tokens = sum(r.get("input_tokens", 0) for r in log)
    measured = log[-1]["wall"] - log[0]["wall"]
    inputs = sum(stats["tokens"].values())
    step_time = sum(r.get("step_wall", 0) for r in log)
    if log[-1]["step"] != 160 or len(log) != 161:
        raise ValueError("Expected complete N1d160 training log")
    stats.update(parts=parts, shares=shares, extra_share=share, seed=SEED, within_turn="teacher_event",
                 wording_counts=wording_counts, replay_part_default="replay",
                 query="unrestricted", checkin_tail=12, micro_batch=8, accumulation=rq.ACCUMULATION,
                 batches=len(batches), data_sha256=digest, audit=audit,
                 positions_sha256=native.position_digest(batches),
                 cost=dict(seconds=measured, step_seconds=step_time,
                           step_only_gpu_h=inputs * step_time / tokens / 3600, measured_steps=log[-1]["step"], measured_tokens=tokens,
                           gpu_h_by_tokens=inputs * measured / tokens / 3600,
                           gpu_h_by_steps=stats["steps"] * measured / log[-1]["step"] / 3600),
                 files={str(p.relative_to(timing)): h0.sha256(p) for p in (
                     timing / "b36/export_bt4w/arm_S/manifest.json", timing / "b36/mix/mix.jsonl.gz",
                     timing / "b38/N1d/mix.jsonl.gz", timing / "b38/N1d/labels_report.json",
                     timing / "dolly_panel/panel_specs.jsonl", root / "case6_cues.json", root / "heldout_cues.json",
                     source / "baseline.json", root / "twin_diffs.json", timing / "b38/N1d160/train_log.jsonl",
                     timing / "b36/mix/guard.jsonl.gz", source / "scratch/replay_audit.jsonl.gz",
                     source / "scratch/wait.jsonl.gz", source / "scratch/sources.jsonl.gz")})
    if option_b:
        from analysis.exp02.checkin_p2_option_b import account

        account(stats, batches, root, source)
    if splice is not None:
        stats.update(splice=splice)
    h0.save_json(root / "manifest.json", stats)
    print(digest, parts, shares, stats["cost"], flush=True)
    return stats


def build(timing, *, option_b=False):
    root = timing / "checkin_p2/build"
    tok, markers, labels, positions, _ = rq.position_inputs(timing, checkin_tail=12)
    exclusion = Exclusions(timing)
    audit = dict(families=defaultdict(Counter), d2_masked=Counter(), raw_hits=defaultdict(Counter),
                 excluded_replay=Counter(), eval_counts=exclusion.sizes)
    examples = list(rows(root / "scratch/wait.jsonl.gz"))
    specs = [tr["spec"] for tr, _, _ in examples]
    initial = split_cues(specs)
    # Mandatory positives contain some cue strings incidentally in teacher text.
    candidate = wording_pattern(initial["train"] | initial["heldout"])
    reserved = {phrase for tr, _, t in examples if t is not None
                for phrase in candidate.findall(normalize(tok.decode(tr["ids"], skip_special_tokens=True)))}
    audit["reserved"] = sorted(reserved)
    cues = split_cues(specs, reserved=reserved)
    output = root if not option_b else root.with_name("build_b")
    pairs, explicit = build_waits(timing, examples, cues, exclusion, tok, markers, positions, labels, audit,
                                  output=output)
    print("Paired", len(pairs), "kept A", len(explicit), flush=True)
    contrasts, replay, receipts = build_replay(timing, tok, markers, positions, exclusion, audit)
    print("Contrasts", len(contrasts), "replay pool", len(replay), flush=True)
    unique = [r for pair in pairs for r in pair] + explicit + contrasts + replay
    wording_gate(unique, tok, cues["heldout"], markers)
    audit.update(d2_remaining=0, residual_13grams=0, spec_id_hits=0, heldout_wording_hits=0, twin_diffs=len(pairs))
    if not option_b:
        batches = p2.batches_for(pairs, explicit + contrasts, replay)
    else:
        from analysis.exp02.checkin_p2_option_b import assemble

        batches = assemble(output, pairs, explicit + contrasts, replay, receipts, audit)
    freeze(timing, batches, cues, audit, receipts, option_b=option_b)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-sources", action="store_true", help="Recompute per-source D2 and exposure audit")
    timing = Path(rtpaths.root()) / "runs/timing"
    parser.add_argument("--option-b", action="store_true", help="Use prepared build_b families and first-build joins")
    args = parser.parse_args()
    if args.audit_sources:
        if args.option_b:
            parser.error("Option B reads the first build audit unchanged")
        audit_sources(timing)
    build(timing, option_b=args.option_b)


if __name__ == "__main__":
    main()
