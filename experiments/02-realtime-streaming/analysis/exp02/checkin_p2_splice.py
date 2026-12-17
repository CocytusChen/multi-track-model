"""Repair null-v2 CE openings in place in the frozen option B draw, on CPU."""
from rtstream import paths as rtpaths

from collections import Counter, defaultdict
from pathlib import Path
import os
import shutil

from analysis.exp02 import checkin_p2_build as build, decision_head as h0, decision_head_h1 as h1
from analysis.exp02 import null_records, null_v2, timing_null, timing_policy as policy
from analysis.exp02.checkin_p2_baseline import long_silences
from analysis.exp02.null_definitions import template
from analysis.exp02.rl_eot_calibration import rows
from rtstream.format import Timeline
from rtstream.machine import Arrival, EpisodeMachine
from rtstream.p3_data import labels
from smodel import joint_head_checkin as b36, joint_head_checkin_p2 as p2, joint_head_data as data
from smodel import joint_head_restricted as rq

PARENT = "3d287c99cf62af304a010ef833807bc256d2ad7e201be26320cf6e4c8b71f4f1"
DETECTOR = "02ecc7109edf2d95abb0a9182d11af0dda41bf99e445c3784bd25b05fd664c0c"
LIMIT = 7
HORIZON = 8 * policy.RATE


def traces(timing, batches, tok, markers, edits):
    """Join every slot, reconstructing even the protected contrasts from their source data."""
    wanted = defaultdict(list)
    for b, batch in enumerate(batches):
        for i, row in enumerate(batch):
            kind = row["kind"]
            if kind in ("after", "null"):
                key = "streaming", row["item"]
            elif kind in ("rule_A", "checkin", "twin"):
                key = "wait", row["item"]
            else:
                key = kind, row["id"]
            wanted[key].append((b, i))

    def slots(key, source):
        for b, i in wanted.pop(key, []):
            row = batches[b][i]
            tr = source
            if row["kind"] == "twin":
                tr = p2.twin(source, row["cue"], tok, markers)
            elif row["kind"] in ("after", "null"):
                after = row["kind"] == "after"
                if not after:
                    tr = build.null_trace(source, row["remark"], tok, markers)
                start, stop = row["silence"]
                tr = p2.silence_tail(tr, start, stop - start, markers, after_answer=after)
            tr = edits.get((b, i), tr)
            if tr["ids"] != row["input_ids"]:
                raise ValueError(f"Source token mismatch at {b}/{i}")
            yield b, i, row, tr

    root = timing / "checkin_p2/build/scratch"
    for tr, row, _ in rows(root / "wait.jsonl.gz"):
        yield from slots(("wait", row["item"]), tr)
    for key, tr in rows(root / "sources.jsonl.gz"):
        yield from slots(tuple(key), tr)
    if wanted:
        raise ValueError(f"Missing sources for {list(wanted)[:5]}")


def detect(row, tr, tok, markers):
    """Use the teacher audit's placement, including events scheduled relative to reply_start."""
    spec = tr["spec"]
    after = spec.get("event_pos") == "after_reply" or any(
        e.get("anchor") in ("after_reply", "reply_end") for e in spec.get("events", []))
    if after:
        record = null_records.extract(tok, tr, "option_b", "teacher", 0, None, any_anchor=True)
        for k in ("remark_class", "addressed"):
            if k in spec:
                record[k] = spec[k]
    else:
        record = dict(windows=[], openings=[])
        # These designed intervals are strict. Rule B is an intended check-in, not a null.
        if row.get("part") in ("twin", "rule_A", "after", "null"):
            start, end = row["silence"]
            record.update(placement="inside", category=spec.get("wait_cat"),
                          remark=row.get("cue", row.get("remark", "")), windows=[(0, start, end)])
            for clock in policy.opening_clocks(tr, markers.r):
                if start <= clock < end:
                    record["openings"].append(dict(clock=clock, closed=False, previous="", reply=""))
    result = null_v2.score(record, LIMIT)
    for opening in result["openings"]:
        j, = (i for i, t in enumerate(tr["clock_at"]) if t == opening["clock"]
              and tr["roles"][i] == "model" and tr["ids"][i] == markers.r)
        opening.update(index=j, ce=row["labels"][j - 1] == markers.r)
    return after, result


def scan(timing, batches, tok, markers, *, edits=None, gate=None):
    counts, hits, protected, non_ce = defaultdict(Counter), {}, [], []
    for b, i, row, tr in traces(timing, batches, tok, markers, edits or {}):
        if gate:
            gate(row, tr)
        after, result = detect(row, tr, tok, markers)
        counts[row.get("replay_family", row["kind"])].update(
            rows=1, after_reply=int(after), delivered=int(after and bool(result["windows"])),
            opened=int(result["v1"]), v2=int(result["v2"]))
        if result["v2"]:
            if "part" in row:
                protected.append((b, i, row["id"]))
                continue
            bad = [o for o in result["openings"] if not o["exempt"] and o["ce"]]
            if bad:
                hits[b, i] = tr, result, bad[0]
                counts[row["replay_family"]]["ce_violations"] += 1
            else:
                non_ce.append((b, i, row["id"]))
    if protected:
        raise ValueError(f"Protected v2 violations, stop for review: {protected}")
    return hits, counts, non_ce


def replay(tr, markers):
    """Replay the model actions against the frozen, already triggered delivery schedule."""
    sizes = Counter()
    for clock, _, _, size, *_ in tr["arrivals"]:
        sizes[clock] += size
    main = policy.main_arrivals(tr["arrivals"])[-1][0]
    seq, clocks = tr["ids"], tr["clock_at"]
    inputs, now = set(markers.in_d.values()), set(markers.now_s.values())
    # Same-clock units are merged. Only the main input marks the request complete.
    arrivals = [Arrival(clocks[i], seq[i + 1:i + 1 + sizes.pop(clocks[i])], clocks[i] == main)
                for i, token in enumerate(seq) if token in inputs]
    if any(sizes.values()):
        raise ValueError("Missing scheduled input")
    machine = EpisodeMachine(markers, arrivals, tr["clock"])
    n = tr["prompt_len"]
    for i in range(n, len(seq)):
        if tr["roles"][i] == "model":
            machine.pending_env(hard_horizon=True)
            machine.on_model(seq[i])
    machine.pending_env(hard_horizon=True)
    tl = machine.tl
    tl.check_timing()
    tl.check_causality()
    if not machine.done or tl.clock != tr["clock"] or machine.nxt != len(arrivals):
        raise ValueError("Incomplete episode replay")
    # B30 has its own thought observations and pre-retiming input buckets.
    # Compare every delivered payload, model token, wake, role and absolute clock.
    def actions(ids, roles, times):
        return ((x, r, c) for x, r, c in zip(ids, roles, times, strict=True) if x not in now)

    source = actions(seq[n:], tr["roles"][n:], clocks[n:])
    rendered = actions(tl.ids, tl.roles, tl.clock_at)
    buckets = []
    for (x, r, c), (y, role, time) in zip(source, rendered, strict=True):
        if (r, c) != (role, time) or (x != y and not (x in inputs and y in inputs)):
            raise ValueError(f"Illegal action or wake at {c} in {tr['spec']['id']}")
        if x != y:
            buckets.append([c, x, y])
    return buckets


def still_due(tr, opening):
    # A timer can close a segment syntactically in the middle of a number.
    # This audited A case splits "20P" between the two spoken segments.
    if tr["spec"]["id"] == "null/3588":
        if not (opening["previous"].endswith("So, 2") and opening["reply"].startswith("0P")):
            raise ValueError("Changed interrupted equation")
        return True
    return opening["context"] == "D" and not opening["closed"] and bool(opening["previous"])


def render(tr, opening, start, markers):
    """A removed early reply close no longer terminates the trace. Cover the full 8 seconds."""
    cut, clock = opening["index"], opening["clock"]
    if (tr["ids"][cut] != markers.r or tr["clock_at"][cut] != clock
            or max(a[0] for a in tr["arrivals"]) != start or not start <= clock < start + HORIZON):
        raise ValueError("Expected a trailing null window")
    due = still_due(tr, opening)
    timers, delay = policy.sleep_timers(start + HORIZON - clock)
    tail, mask = timing_null.sleep_suffix(timers, markers)
    resume = None
    if due:
        close = tr["ids"].index(markers.end, cut)
        reply = tr["ids"][cut:close + 1]
        if (not opening["reply"] or any(t >= markers.t for t in reply[1:-1])
                or clock + delay + len(reply) > tr["clock"] or tr["spec"].get("incomplete_request")):
            raise ValueError(f"No legal continuation for {tr['spec']['id']}")
        tail += [markers.wake_k[timers[-1]]]
        mask += [0]
        resume = cut + len(tail)
        tail += reply
        mask += [1] * len(reply)
    end = clock + delay + len(reply) if due else start + HORIZON
    machine = EpisodeMachine(markers, [], end, tl=Timeline(clock=clock), last_input=start,
                             input_end=policy.main_arrivals(tr["arrivals"])[-1][0], input_complete=True)
    for token, model in zip(tail, mask, strict=True):
        if model:
            machine.on_model(token)
            machine.pending_env(hard_horizon=True)
    tl = machine.tl
    if not machine.done or tl.clock != end or tl.ids != tail or tl.loss_mask() != mask:
        raise ValueError("Illegal silence splice")
    edited = dict(tr, clock=end)
    for name in ("ids", "roles", "clock_at"):
        edited[name] = tr[name][:cut] + getattr(tl, name)
    edited.pop("kinds", None)
    return edited, timers, resume


def repack(row, tr, markers, positions, resume):
    points = positions(tr)
    converted, _ = p2.convert(tr, markers, points)
    if resume is not None:
        # A null otherwise retires the task. The first legal wake is the only
        # event for the still-due continuation. Never train SURVIVE against it.
        j, = (j for j, p in enumerate(points) if p["index"] == resume and p["at_wake"] and p["is_opening"])
        window = 1 + max(p[3] for p in converted)
        converted[j] = (*converted[j][:2], h1.WINDOW, window, -1)
    model = [role == "model" and i >= tr["prompt_len"] for i, role in enumerate(tr["roles"])]
    packed = dict(row, input_ids=tr["ids"], labels=labels(tr["ids"], model),
                  kl_indices=[i - 1 for i, active in enumerate(model) if active],
                  positions=list(map(list, converted)))
    if any(b36.no_open_targets(points, packed["labels"], (0, 0))):
        raise ValueError("D2 introduced")
    contexts = h1.contexts(tr, markers, points)
    return packed, "+".join(sorted({v[0] for v in contexts.values()}))


def summary(row, tr, cut):
    return dict(end=tr["clock"], tokens=len(tr["ids"]), tail_ce=sum(x != -100 for x in row["labels"][cut-1:]),
                tail_kl=sum(i >= cut - 1 for i in row["kl_indices"]),
                targets=Counter(h1.TARGETS[p[2]] for p in row["positions"]),
                tail_openings=[tr["clock_at"][i] for i in range(cut, len(tr["ids"]))
                               if row["labels"][i - 1] == policy.R_ID])


def exclusions(timing, v2, positions):
    bank = v2 / "heldout_wording"
    info = h0.read_json(bank / "manifest.json")
    path = bank / "specs_null_v2.jsonl"
    specs = list(rows(path))
    reserved = {template(s["event_text"]) for s in specs}
    if (h0.sha256(path) != info["sha256"] or len(specs) != info["n"]
            or len(reserved) != info["templates"] or len(reserved) != 48):
        raise ValueError("Held-out wording bank changed")
    blocked = build.Exclusions(timing).ids | {s["id"] for s in specs}

    def gate(row, tr):
        spec = tr["spec"]
        if {spec["id"], row["item"], row["id"]} & blocked:
            raise ValueError(f"Eval ID {row['id']}")
        phrases = [row.get("remark"), row.get("cue"), spec.get("wait_cue"), spec.get("event_text"),
                   spec.get("remark"), *(e.get("text") for e in spec.get("events", []))]
        if spec.get("null_remark"):
            phrases.append(spec["text"])
        if any(template(text) in reserved for text in phrases if text):
            raise ValueError(f"Held-out template in {row['id']}")
        if row["kind"] not in ("chat", "rollout") and not row.get("s_only"):
            wait = policy.wait_window(spec) or (0, 0)
            if any(b36.no_open_targets(positions(tr), row["labels"], wait)):
                raise ValueError(f"D2 in {row['id']}")

    return gate


def repair(batches, hits, v2, tok, markers, positions, receipts):
    # Reconcile the independent scan by exact shifted label, not by sharing an item ID.
    audit = {r["id"]: r for r in rows(v2 / "teacher_audit.jsonl")}
    affected = {r["id"]: r for r in rows(v2 / "teacher_affected.jsonl")}
    cost = h0.read_json(v2 / "teacher_cost.json")
    if ({sid for sid, r in audit.items() if not r["acceptable"]} != affected.keys()
            or len(affected) != cost["N1d/streaming"]
            or sum(r["in_prefix"] for r in affected.values()) != cost["N1d160/streaming"]):
        raise ValueError("Inconsistent teacher audit")
    changes, edits, matched = [], {}, set()
    for (b, i), (tr, result, opening) in sorted(hits.items()):
        row = batches[b][i]
        sid, cut = row["id"], opening["index"]
        if row["kind"] != "streaming" or "part" in row or repack(row, tr, markers, positions, None)[0] != row:
            raise ValueError(f"Unexpected source supervision for {sid}")
        origin = affected.get(sid)
        if origin:
            if (origin["token"] != cut or audit[sid]["reason"] != opening["reason"]
                    or audit[sid]["reply"] != opening["reply"][:300]):
                raise ValueError(f"Teacher audit mismatch for {sid}")
            matched.add(sid)
        _, start, _ = result["windows"][0]
        edited, timers, resume = render(tr, opening, start, markers)
        buckets = replay(edited, markers)
        packed, contexts = repack(row, edited, markers, positions, resume)
        if (packed["labels"][:cut-1] != row["labels"][:cut-1]
                or any(edited[k][:cut] != tr[k][:cut] for k in ("ids", "roles", "clock_at"))
                or any(p[2] != h1.SURVIVE for p in packed["positions"] if cut <= p[0] < (resume or len(edited["ids"])))
                or detect(packed, edited, tok, markers)[1]["v2"]):
            raise ValueError(f"Invalid splice at {b}/{i}")
        rec = receipts[row["kind"], sid]
        after, null = long_silences(edited, markers)
        rec["shares"].update(after=after, null=null)
        changes.append(dict(batch=b, slot=i, id=sid, family=row["replay_family"], new_contexts=contexts,
                            n1d=origin, category=result["category"], reason=opening["reason"],
                            context=opening["context"], words=opening["words"], index=cut,
                            start=start, timers=timers, resume_index=resume, input_bucket_diffs=buckets,
                            old=summary(row, tr, cut), new=summary(packed, edited, cut)))
        batches[b][i] = packed
        edits[b, i] = edited
    missing = {sid: "D2" if receipts["streaming", sid]["d2"] else "not sampled"
               for sid in sorted(affected.keys() - matched)}
    return edits, dict(changes=changes, absent=missing, quarantined=[])


def main():
    timing = Path(rtpaths.root()) / "runs/timing"
    v2 = timing / "rl_n1d160/diag_null/v2"
    source = timing / "checkin_p2/build_b"
    out = source.with_name("build_b2")
    frozen = h0.read_json(v2 / "frozen.json")
    if (h0.sha256(Path(null_v2.__file__)) != DETECTOR or frozen["detector_sha256"] != DETECTOR
            or frozen["L"] != LIMIT or h0.sha256(source / "mix.jsonl.gz") != PARENT):
        raise ValueError("Frozen inputs changed")
    batches, _, parent = p2.load_batches(timing, option_b=True)
    for name, digest in parent["files"].items():
        if h0.sha256(timing / name) != digest:
            raise ValueError(f"Input changed at {name}")
    tok, markers, _, positions, _ = rq.position_inputs(timing, checkin_tail=12)
    hits, before, non_ce = scan(timing, batches, tok, markers)
    print("Violating CE rows", len(hits), "without CE", len(non_ce), flush=True)
    receipts = {tuple(r["key"]): r for r in rows(source.parent / "build/scratch/replay_audit.jsonl.gz")}
    edits, diff = repair(batches, hits, v2, tok, markers, positions, receipts)
    print("Replayed", len(edits), flush=True)
    remaining, after, unchanged = scan(timing, batches, tok, markers, edits=edits,
                                      gate=exclusions(timing, v2, positions))
    if remaining or unchanged != non_ce:
        raise ValueError("Outstanding CE violation or changed non-CE violations")
    cues = h0.read_json(source / "case6_cues.json")
    build.wording_gate((r for batch in batches for r in batch), tok, cues["heldout"], markers)
    print("Passed detector and exclusion gates", flush=True)
    families = Counter()
    for b, (original, batch) in enumerate(zip(rows(source / "mix.jsonl.gz"), batches, strict=True)):
        data.check_pairs(batch)
        for i, (old, new) in enumerate(zip(original, batch, strict=True)):
            if (old != new) != ((b, i) in edits) or old["id"] != new["id"]:
                raise ValueError(f"Unexpected diff at {b}/{i}")
            if "part" not in new:
                families[new["replay_family"]] += 1
    audit = parent["audit"]
    if families != {k: v["replay"] for k, v in audit["replay_families"].items()}:
        raise ValueError("Replay draw drift")
    audit["raw_hits"]["replay"] = Counter()
    audit.update(null_v2_template_hits=0, null_v2_ce_hits=0)
    out.mkdir(exist_ok=True)
    shutil.copyfile(source / "twin_diffs.json", out / "twin_diffs.json")
    diff.update(parent_sha256=PARENT, before=before, after=after, unchanged_non_ce=non_ce)
    h0.save_json(out / "manifest_diff.json", diff)
    h0.save_positions_manifest(out / "repairs.jsonl.gz",
                               (dict(batch=b, slot=i, trace=tr, receipt=receipts["streaming", tr["spec"]["id"]])
                                for (b, i), tr in edits.items()))
    files = [source / "manifest.json", out / "manifest_diff.json", out / "repairs.jsonl.gz",
             *(v2 / name for name in ("teacher_audit.jsonl", "teacher_affected.jsonl", "teacher_cost.json",
                                       "frozen.json", "heldout_wording/manifest.json",
                                       "heldout_wording/specs_null_v2.jsonl"))]
    splice = dict(parent_sha256=PARENT, detector_sha256=DETECTOR, limit=LIMIT, changed=len(edits),
                  non_ce_violations=len(non_ce), files={str(p.relative_to(timing)): h0.sha256(p) for p in files})
    stats = build.freeze(timing, batches, cues, audit, receipts, option_b=True, splice=splice)
    for k in ("rows", "steps", "extra_share", "teacher_order_sha256", "batches", "accumulation", "micro_batch"):
        if stats[k] != parent[k]:
            raise ValueError(f"Changed {k}")
    for batch, saved in zip(batches, rows(out / "mix.jsonl.gz"), strict=True):
        if saved != batch:
            raise ValueError("Frozen epoch differs from verified batches")


if __name__ == "__main__":
    main()
