"""Opt-in policy overlay for the mix-fixed arm S."""

from collections import Counter, defaultdict
from pathlib import Path
import random

from analysis.exp02 import mix_export as mix, p3v3_mix_export as v3, timing_policy as policy
from analysis.exp02 import rl_eot_calibration as cal, strip_think_box, timing_null
from analysis.exp02 import timing_diag as diag
from analysis.exp02.mix_export_eval import question, source_ids
from analysis.exp02.mixfix_export import write_overlay
from analysis.exp02.p3v3_mix_gate import REKEYS
from analysis.exp02.timing_prepare import label_cache, treatment_row
from analysis.exp02.timing_wait import valid_wait
from analysis.exp02.turnstate_export import align_source, ordering_index, read_at


def retime_pair(example, receipt, ep, plan, ids, *, splice_choice=None):
    """Insert trainable sleeps and environment wakes before the existing [r]."""
    old = plan["old"]
    timers, delay = policy.sleep_timers(plan["cut"] - old)
    if delay != plan["delay_steps"] or policy.crosses_input(ep["arrivals"], old, old + delay):
        raise ValueError(f"{example['id']}: input crosses the opening splice")
    if splice_choice is not None:
        timers, delay = splice_choice
        if (not plan["cut"] <= old + delay <= plan["cut"] + policy.OPEN_GRACE
                or policy.crosses_input(ep["arrivals"], old, old + delay)):
            raise ValueError(f"{example['id']}: invalid alternative opening splice")
    anchor = next(i for i, (token, role, clock) in enumerate(zip(ep["ids"], ep["roles"], ep["clock_at"], strict=True))
                  if token == ids.r and role == "model" and clock == old)
    _, mapping = align_source(example, receipt, ep)
    splice = mapping[anchor]
    tokens = [token for timer in timers for token in (ids.sleep_k[timer], ids.wake_k[timer])]
    before = len(example["input_ids"])
    model = example["model"][:splice] + [1, 0] * len(timers) + example["model"][splice:]
    updated = dict(receipt, model=mix.compact_mask(model))
    for key in ("reply", "think"):
        mask = mix.expand_mask(receipt[key], before)
        updated[key] = mix.compact_mask(mask[:splice] + [0] * len(tokens) + mask[splice:])
    timing = dict(treatment="retime_later", old=old, cut=plan["cut"], opening=old + delay,
                  splice=splice, timers=list(timers))
    return dict(example, input_ids=example["input_ids"][:splice] + tokens + example["input_ids"][splice:],
                model=model, timing_policy=timing), dict(updated, timing_policy=timing)


BRANCH_CHECKS = {
    "delay_masked": "unmasked_delay",
    "first_target_is_late_r": "first_target_is_not_late_r",
    "opens_at_least_one_second_after_input": "opening_too_early",
    "no_arrival_during_delay": "arrival_during_delay",
}


def check_recovery_branch(example, receipt, parent, parent_receipt, ep, ids):
    """Check the fixed arm's whole-second recovery splice on the source episode clock."""
    from rtstream.format import STEPS_PER_TICK

    branch = example["branch"]
    point, delay = branch["o"], branch["delay_s"]
    if type(point) is not int or type(delay) is not int or not mix.branch_delay_valid(branch):
        return {}, ["invalid_delay_span"]
    seq, model = example["input_ids"], example["model"]
    late = point + 2 * delay
    valid_delay = (0 < point < late < len(seq) and len(seq) == len(model)
                   and seq[point:late] == [ids.sleep_k[5], ids.wake_k[5]] * delay)
    if not valid_delay:
        return {}, ["invalid_delay_span"]
    try:
        receipt_model = mix.expand_mask(receipt["model"], len(seq))
    except ValueError:
        return {}, ["invalid_receipt_mask"]
    checks = dict(delay_masked=not any(model[point:late]) and not any(receipt_model[point:late]),
                  first_target_is_late_r=seq[late] == ids.r and model[late] == receipt_model[late] == 1
                  and not any(model[:late]) and not any(receipt_model[:late]))
    reasons = []
    anchor = next((i for i, (token, role) in enumerate(zip(ep["ids"], ep["roles"], strict=True))
                   if token == ids.r and role == "model"), None)
    if anchor is None or ep["input_end"] is None or ep["clock_at"][anchor] < ep["input_end"]:
        reasons.append("no_post_input_source_opening")
    else:
        try:
            _, mapping = align_source(parent, parent_receipt, ep)
        except ValueError:
            mapping = {}
        if mapping.get(anchor) != point:
            reasons.append("source_opening_mismatch")
        else:
            source_open = ep["clock_at"][anchor]
            # A model sleep token advances the machine by one step before its 5-tick timer starts.
            opening = source_open + delay * (1 + 5 * STEPS_PER_TICK)
            checks["opens_at_least_one_second_after_input"] = opening >= ep["input_end"] + policy.RATE
            checks["no_arrival_during_delay"] = not policy.crosses_input(ep["arrivals"], source_open, opening)
    return checks, reasons + [BRANCH_CHECKS[name] for name, passed in checks.items() if not passed]


def sl_branch_delay(sid, seed):
    return random.Random(f"timing/sl-branch/{seed}/{sid}").choice(mix.SL_BRANCH_DELAYS)


def sl_branch_splice(parent, receipt, point, delay, markers):
    """Mask the whole prefix and train the same contiguous reply as the parent."""
    seq, mask = parent["input_ids"], parent["model"]
    stop, end = point + 1, "episode_end"
    while stop < len(seq):
        if not mask[stop]:
            end = "env_in_reply"
            break
        if seq[stop] == markers["end"]:
            stop += 1
            end = "closed"
            break
        if seq[stop] in markers["sleep"]:
            end = "sleep_in_reply"
            break
        stop += 1
    if not any(start < stop and finish > point + 1 for start, finish in receipt["reply"]):
        return None
    sleep, wake = markers["sleep5"], markers["wake5"]
    late = point + 2 * delay
    branch = dict(id=parent["id"] + "#slbranch", task=parent["task"], set=parent["set"],
                  input_ids=seq[:point] + [sleep, wake] * delay + seq[point:stop],
                  model=[0] * late + [1] * (stop - point), prompt_len=parent["prompt_len"],
                  branch=dict(delay_s=delay, o=point, end=end, sleeping_listener=True),
                  provenance=dict(parent["provenance"], branch=delay))
    reply = mix.expand_mask(receipt["reply"], len(seq))
    result = mix.receipt("branch", branch, receipt["input"], receipt["question"], receipt["source_ids"],
                         reply=[0] * late + reply[point:stop])
    for key in ("model", "reply"):
        result[key] = [list(span) for span in result[key]]
    return branch, result


def sleeping_listener_branch(parent, receipt, point, opening, arrivals, markers, *, seed):
    """Build one seeded branch if there are no arrivals up to its shifted opening."""
    from rtstream.format import STEPS_PER_TICK

    delay = sl_branch_delay(parent["id"], seed)
    late = opening + delay * (1 + 5 * STEPS_PER_TICK)
    if policy.crosses_input(arrivals, opening, late):
        return None, "arrival_during_delay"
    pair = sl_branch_splice(parent, receipt, point, delay, markers)
    if pair is None:
        return None, "empty_reply"
    if len(pair[0]["input_ids"]) > v3.MAX_LEN:
        return None, "over_max_len"
    return pair, "ok"


def collect_sl_branch(candidates, pair, episode, markers):
    """Capture the final W1-style parent and the arrival clock behind its export."""
    parent, receipt = pair
    sid = parent["id"]
    phase = diag.input_phase(parent, markers)
    if phase is None or phase[2] == 0 or phase[3] >= 10:
        candidates.pop(sid, None)
        return
    point = phase[0]
    timing = parent.get("timing_policy", {})
    if timing.get("treatment") == "retime_later" and point == timing["splice"] + 2 * len(timing["timers"]):
        opening = timing["opening"]
    else:
        opening = policy.opening_clocks(episode, markers["r"])[0]
    candidates[sid] = parent, receipt, point, opening, episode["arrivals"]


def sl_branches(candidates, markers, seed):
    added, skipped = [], {}
    eligible, by_class, by_delay = Counter(), Counter(), Counter()
    for sid, (parent, receipt, point, opening, arrivals) in sorted(candidates.items()):
        cls = diag.row_class(parent)
        eligible[cls] += 1
        pair, reason = sleeping_listener_branch(parent, receipt, point, opening, arrivals, markers, seed=seed)
        if pair is None:
            skipped[sid] = dict(reason=reason, row_class=cls, delay_s=sl_branch_delay(sid, seed))
            continue
        added.append(pair)
        by_class[cls] += 1
        by_delay[pair[0]["branch"]["delay_s"]] += 1
    return added, dict(eligible=eligible.total(), eligible_by_class=eligible, added=len(added), by_class=by_class,
                       by_delay=by_delay, skipped=skipped, skip_reasons=Counter(row["reason"] for row in skipped.values()))


def cpu_pair(example, receipt, ep, plan, ids, *, splice_choice=None):
    trim = timing_null.trim_plan(example, receipt, ep, plan["null_trim"], ids) if "null_trim" in plan else None
    pair = example, receipt
    if plan["treatment"] == "retime_later":
        pair = retime_pair(*pair, ep, plan, ids, splice_choice=splice_choice)
        if trim:
            timing = pair[0]["timing_policy"]
            if timing["splice"] >= trim["keep"]:
                raise ValueError(f"{example['id']}: opening was placed after the null trim")
            for key in ("remark", "old_end", "end"):
                trim[key] += timing["opening"] - timing["old"]
            trim["keep"] += 2 * len(timing["timers"])
    return timing_null.trim_pair(*pair, trim, ids) if trim else pair


class HeardQuestionChanged(ValueError):
    """A full forced render re-rendered the heard question (e.g. ASR punctuation): drop the row like a rejection."""


def follows_thought(example, receipt, marker):
    opening = next((i for i, t in enumerate(example["input_ids"]) if t == marker and example["model"][i]), 0)
    return opening > 0 and bool(example["model"][opening - 1]) and any(
        start <= opening - 1 < stop for start, stop in receipt["think"])


def resume_pair(receipt, episode, path, plan, tok):
    sp, meta = episode["spec"], episode["resume"]
    verdict = meta["timing_verdict"]
    k = len(sp.get("constraints") or [])
    if (episode.get("accepted_clean") is not True or verdict.get("reject") is not None
            or meta["cut"] != plan["cut"] or meta["t"] != plan["cut"] or meta["timing_policy"] != plan["treatment"]
            or not meta["replay_ok"] or not meta["prefix_unchanged"]
            or policy.opening_clocks(episode)[:1] != [plan["cut"]]
            or (k and plan["treatment"] == "absorb" and verdict.get("strict_each") != [True] * k)
            or sp["task"] != receipt["task"] or sp["id"] != receipt["provenance"]["spec_id"]
            or sorted(source_ids(sp, training=True)) != receipt["source_ids"]
            or question(sp) not in {receipt["question"], receipt.get("mixfix_question")}):
        raise ValueError(f"{receipt['id']}: incompatible accepted timing resume")
    pair = v3.rendered(receipt, v3.Candidate(episode, path, "timing_policy"))
    pair, _, _ = strip_think_box.reclean_pair(pair, None, tok)
    if plan["treatment"] == "think_until_open" and not follows_thought(
            *pair, tok.convert_tokens_to_ids("<|rt_r|>")):
        raise ValueError(f"{receipt['id']}: regenerated opening does not follow trained thought")
    for row in pair:
        row["timing_policy"] = dict(treatment=plan["treatment"], cut=plan["cut"], mode=(
            "full_forced" if meta["fallback"] else "replay"))
    for name in ("mixfix_question", "heard_question"):
        if name in receipt:
            if name in pair[1] and pair[1][name] != receipt[name]:
                raise HeardQuestionChanged(f"{receipt['id']}: heard question changed during resume")
            pair[1][name] = receipt[name]
    return pair


def wait_opening(ep, entry, labels, *, seed, threshold):
    """Classify the first answer opening after the wait window."""
    sp, arrivals = ep["spec"], ep["arrivals"]
    rule, reused = entry["rule"], entry["reuse"]
    exact = rule == "B" and not reused
    window = policy.wait_window(sp)
    if window is None:
        return None, "missing_wait_window"
    if (not valid_wait(ep, rule, exact=exact)
            or (exact and sp.get("timing_checkin_delay") != entry["spec"].get("timing_checkin_delay"))):
        return None, "opening_inside_wait" if rule == "A" else "invalid_checkin"
    start, stop = window
    opens = policy.opening_clocks(ep)
    checkin = next((step for step in opens if start <= step < stop), None)
    plan = treatment_row(sp["id"], ep, labels, seed, threshold=threshold, after=stop)
    old, cut = plan["old"], plan.get("cut")
    treatment = plan["treatment"]
    if treatment == "no_policy_opening":
        return None, treatment
    if old is None:
        return None, "missing_post_wait_opening"
    endpoint = old + plan["delay_steps"] if old < cut else cut
    if policy.crosses_input(arrivals, min(old, endpoint), max(old, endpoint)):
        return None, "input_crossed"
    if treatment == "absorb":
        return None, "input_follows_policy_opening"
    if treatment == "retime_earlier":
        return None, treatment
    return dict(treatment="explicit_wait" if rule == "A" else "checkin", reused=reused,
                window=list(window), checkin=checkin, final_opening=plan), None


def wait_reply_edits(tokens, spans, tok):
    from rtstream.p2_clean import strip_box

    edits = []
    for i, j in spans:
        text = tok.decode(tokens[i:j])
        if r"\boxed" in text:
            edits.append((i, j, tok.encode(strip_box(text), add_special_tokens=False)))
    return edits


def wait_pair(ep, path, entry, timing, tok, ids):
    from langdetect import DetectorFactory
    from unittest.mock import patch
    from rtstream import p2_filter

    sp = ep["spec"]
    expected = entry["spec"]
    if (sp["id"] != entry["id"] or any(sp.get(k) != expected.get(k) for k in (
            "src", "text", "seed", "wait_rule", "checkin_text", "long_wait"))
            or policy.wait_rule(sp) != entry["rule"]):
        raise ValueError(f"{sp['id']}: wait episode disagrees with selection")
    with patch.object(DetectorFactory, "seed", 0):
        accepted = entry["reuse"] or p2_filter.accept(ep, tok)
    if reason := v3.mix_reject(ep, tok, "arm_s", accepted):
        return None, reason
    example = mix.stream_example(sp["task"], "p3_wait", sp["id"], dict(ep, _mix_input=path), "timing_wait", repaired=False)
    receipt = mix.receipt("streaming", example, path, question(sp), source_ids(sp, training=True),
                          [int(k == "reply") for k in ep["kinds"]])
    receipt["think"] = mix.compact_mask([int(k == "think") for k in ep["kinds"]])
    pair, _, _ = strip_think_box.reclean_pair((example, receipt), None, tok)
    plan = timing["final_opening"]
    pair = cpu_pair(*pair, ep, plan, ids)
    example, receipt = pair
    opening = dict(treatment=plan["treatment"], old=plan["old"], cut=plan["cut"], opening=plan["old"],
                   prefix_index=plan["prefix_index"])
    if plan["treatment"] == "retime_later":
        opening.update(example["timing_policy"])
    edits = wait_reply_edits(example["input_ids"], receipt["reply"], tok)
    if edits:
        pair = strip_think_box.apply_stream_edits(*pair, edits)
        if "splice" in opening:
            opening["splice"] += sum(len(tokens) - (j - i) for i, j, tokens in edits if j <= opening["splice"])
    if len(pair[0]["input_ids"]) > v3.MAX_LEN:
        return None, "over_max_len"
    for row in pair:
        row["timing_policy"] = dict(timing, final_opening=opening)
    for key in ("model", "reply", "think"):
        pair[1][key] = [list(span) for span in pair[1][key]]
    return pair, None


def wait_rows(wait, generated, tok, *, labels, seed, threshold, only=None):
    if wait is None:
        return [], set(), {}
    from rtstream.format import Ids

    ids = Ids.of(tok)
    selection = wait / "wait_selection.jsonl"
    reuse = wait / "wait_reuse.jsonl"
    wanted = v3.by_id(mix.rows(selection))
    if only is not None:
        wanted = {sid: entry for sid, entry in wanted.items() if sid in only}
    inputs = {selection, reuse, *generated}
    files = defaultdict(dict)
    for r in mix.rows(reuse):
        if r["id"] not in wanted:
            continue
        path = Path(r["input"])
        files[path][r["id"]] = r["round"], r["cand"]
        inputs.add(path)
    for path in generated:
        files[path] = {sid: None for sid, entry in wanted.items() if not entry["reuse"]}
    results, found, rejected = [], set(), {}
    for path, refs in files.items():
        if not refs:
            continue
        for ep in mix.rows(path):
            sp = ep["spec"]
            sid = sp["id"]
            if sid not in refs or sid in found:
                continue
            if refs[sid] is not None and refs[sid] != (sp.get("round", 0), sp.get("cand", 0)):
                continue
            entry = wanted[sid]
            timing, reason = wait_opening(ep, entry, labels, seed=seed, threshold=threshold)
            pair = None
            if timing is not None:
                pair, reason = wait_pair(ep, path, entry, timing, tok, ids)
            if pair is not None:
                found.add(sid)
                results.append(pair)
                rejected.pop(sid, None)
            else:
                rejected[sid] = reason
    unseen = wanted.keys() - found - rejected.keys()
    pending = {sid for sid in unseen if not wanted[sid]["reuse"] and not generated}
    rejected.update(dict.fromkeys(unseen - pending, "missing_episode"))
    counts = {rule: dict(kept=0, retimed=0, dropped=0, pending=0) for rule in ("A", "B")}
    reasons = {rule: Counter() for rule in counts}
    for ex, _ in results:
        timing = ex["timing_policy"]
        counts[wanted[ex["id"]]["rule"]]["kept"] += 1
        counts[wanted[ex["id"]]["rule"]]["retimed"] += timing["final_opening"]["treatment"] == "retime_later"
    for sid, reason in rejected.items():
        rule = wanted[sid]["rule"]
        counts[rule]["dropped"] += 1
        reasons[rule][reason] += 1
    for sid in pending:
        counts[wanted[sid]["rule"]]["pending"] += 1
    return results, inputs, dict(selected=len(wanted), accepted=len(results), by_rule=counts,
                                 dropped=dict(sorted(rejected.items())), drop_reasons=reasons, pending=sorted(pending))


def run(source, out, prep, tok, *, resumed=(), wait=None, generated=(), wait_labels=(), preview=False, unrun_ok=False,
        no_wait=False, splice="earliest", sleeping_listener_branches=False):
    plan_file = prep / "train_plan.jsonl"
    report_file = prep / "train_report.json"
    report = v3.read_json(report_file)
    mode, share = policy.parse_splice(splice)
    if report["source_sha256"] != mix.sha256(source / "train.jsonl"):
        raise ValueError("Timing plan was built for a different source export")
    plan = v3.by_id(mix.rows(plan_file))
    receipts = v3.indexed(mix.rows(source / "selection_ids.jsonl"), lambda row: (row["kind"], row["id"]))
    if plan.keys() != {sid for kind, sid in receipts if kind == "streaming"}:
        raise ValueError("Timing plan must cover every streaming base row")
    jobs = {sid for sid, row in plan.items() if row["treatment"] in {"absorb", "retime_earlier"}}
    # (arm W0): no_wait builds the timing mix without the explicit-wait and check-in rows.
    if no_wait and (wait is not None or generated or wait_labels):
        raise ValueError("no_wait excludes the wait inputs")
    if not preview and ((jobs and not resumed) or (wait is None and not no_wait) or (
            wait is not None and v3.read_json(wait / "wait_generate.json") and not generated)):
        raise ValueError("Full timing export requires accepted resume inputs and the completed wait generation")
    generated_reports = {path.with_name("clean_report.json") for path in generated}
    for path in generated_reports:
        v3.read_json(path)

    edits = {}
    realised, outcomes = Counter(), Counter()
    for sid, row in plan.items():
        treatment = row["treatment"]
        if treatment != "consistent" or "null_trim" in row:
            edits["streaming", sid] = None
        else:
            realised[treatment] += 1

    from rtstream.format import Ids
    ids = Ids.of(tok)
    sl_candidates = {}
    if sleeping_listener_branches:
        markers = dict(diag.markers(tok), sleep5=ids.sleep_k[5], wake5=ids.wake_k[5])
    branch_file = source / mix.KINDS["branch"]
    branches = v3.by_id(mix.rows(branch_file))
    if branches.keys() != {sid for kind, sid in receipts if kind == "branch"}:
        raise ValueError("Fixed arm branch rows and receipts disagree")
    by_parent = defaultdict(list)
    for bid, ex in branches.items():
        by_parent[bid.rsplit("#", 1)[0]].append(ex)
    branch_checks = Counter(dict.fromkeys(BRANCH_CHECKS, 0))
    branch_delays = defaultdict(Counter)
    dropped_branches = {}

    def record_branch(ex, checks, reasons):
        bid = ex["id"]
        counts = branch_delays[ex["branch"]["delay_s"]]
        counts["checked"] += 1
        branch_checks.update({name: int(passed) for name, passed in checks.items()})
        if reasons:
            edits["branch", bid] = None
            dropped_branches[bid] = reasons
            counts["dropped"] += 1
        else:
            counts["kept"] += 1

    null_trims = Counter()
    splice_counts = Counter()
    trim_eligible = {sid: row["treatment"] for sid, row in plan.items() if "null_trim" in row}
    trim_outcomes = {sid: "pending_" + treatment if sid in jobs else treatment
                     for sid, treatment in trim_eligible.items()}
    regenerated_trims = 0
    cpu_jobs = {sid for sid, row in plan.items() if row["treatment"] == "retime_later"
                or (row["treatment"] == "consistent" and sid in trim_eligible)}
    wanted, _, _, _ = cal.episode_sources(source / "train.jsonl")
    source_jobs = cpu_jobs | by_parent.keys()
    if sleeping_listener_branches:
        source_jobs |= {sid for sid in plan if ("streaming", sid) not in edits}
    wanted = {path: {key: val for key, val in refs.items() if val[0] in source_jobs} for path, refs in wanted.items()}
    wanted = {path: refs for path, refs in wanted.items() if refs}
    with (source / mix.KINDS["streaming"]).open("rb") as stream:
        index = ordering_index(stream)
        for sid, ep, _ in cal.selected_episodes(wanted):
            key = "streaming", sid
            parent = read_at(stream, index[sid])
            for ex in by_parent.pop(sid, ()):
                checks, reasons = check_recovery_branch(ex, receipts["branch", ex["id"]], parent, receipts[key], ep, ids)
                if len(ex["input_ids"]) > v3.MAX_LEN:
                    reasons.append("over_max_len")
                record_branch(ex, checks, reasons)
            if sid not in cpu_jobs:
                if sleeping_listener_branches and key not in edits:
                    collect_sl_branch(sl_candidates, (parent, receipts[key]), ep, markers)
                continue
            choice = None
            row = plan[sid]
            if row["treatment"] == "retime_later":
                if mode == "single":
                    choice = policy.single_timer(row, ep["arrivals"])
                if mode != "earliest":
                    sleep5 = policy.single_timer(row, ep["arrivals"], (5,))
                    if sleep5 is not None:
                        splice_counts["sleep5_eligible"] += 1
                        draw = policy.splice_draw(sid, report["seed"])
                        for fraction in (.25, .5, 1.):
                            splice_counts[f"sleep5_selected_{fraction:g}"] += draw < fraction
                        if mode == "sleep5_mix" and draw < share:
                            choice = sleep5
            pair = cpu_pair(parent, receipts[key], ep, row, ids, splice_choice=choice)
            if len(pair[0]["input_ids"]) <= v3.MAX_LEN:
                edits[key] = pair
                if sleeping_listener_branches:
                    collect_sl_branch(sl_candidates, pair, ep, markers)
                realised[plan[sid]["treatment"]] += 1
                if mode != "earliest" and row["treatment"] == "retime_later":
                    splice_counts["retime_later_exported"] += 1
                    splice_counts["one_timer"] += len(pair[0]["timing_policy"]["timers"]) == 1
                    splice_counts["alternative_used"] += choice is not None
                if trim := pair[0]["timing_policy"].get("null_trim"):
                    null_trims[trim["end"] - trim["remark"]] += 1
                    trim_outcomes[sid] = "trimmed_" + plan[sid]["treatment"]
            else:
                outcomes["over_max_len"] += 1
                if sid in trim_eligible:
                    trim_outcomes[sid] = "over_max_len"
    for missing in by_parent.values():
        for ex in missing:
            record_branch(ex, {}, ["missing_source_parent"])

    found = set()
    attempted = {}
    resume_reports = set()
    for path in resumed:
        run_report = path.with_name("resume_info.json")
        resume_reports.add(run_report)
        for sid, info in v3.read_json(run_report)["timing_jobs"].items():
            row = plan.get(sid, {})
            treatment = info["treatment"]
            expected = sid in jobs and treatment == row["treatment"]
            expected |= row.get("treatment") == "retime_later" and treatment == "think_until_open"
            if not expected or sid in attempted or info["cut"] != row["cut"]:
                raise ValueError(f"{run_report}: unexpected or duplicate job attempt {sid}")
            attempted[sid] = info
            if sid in jobs and sid in trim_eligible and info["reject"] is not None:
                trim_outcomes[sid] = "resume_rejected_" + info["reject"]
        for ep in mix.rows(path):
            sid = ep["resume"]["export_id"]
            if sid not in attempted or sid in found:
                raise ValueError(f"{path}: unexpected or duplicate accepted resume {sid}")
            key = "streaming", sid
            treatment = attempted[sid]["treatment"]
            try:
                pair = resume_pair(receipts[key], ep, path, dict(plan[sid], treatment=treatment), tok)
            except HeardQuestionChanged:
                outcomes["resume_heard_question_changed"] += 1
                found.add(sid)          # attempted and accepted by the resume run, dropped here
                continue
            if sid in trim_eligible:
                trim_outcomes[sid] = "regenerated_without_eligible_tail"
            if report.get("threshold") is not None and (target := timing_null.trim_target(ep, seed=report["seed"])):
                trim = timing_null.trim_plan(*pair, ep, target, ids)
                pair = timing_null.trim_pair(*pair, trim, ids)
                null_trims[trim["end"] - trim["remark"]] += 1
                regenerated_trims += 1
                if sid in trim_eligible:
                    trim_outcomes[sid] = "regenerated_and_trimmed"
            if treatment == "think_until_open":
                previous = edits[key]
                if previous is not None:
                    realised["retime_later"] -= 1
                    if trim := previous[0]["timing_policy"].get("null_trim"):
                        null_trims[trim["end"] - trim["remark"]] -= 1
            edits[key] = pair
            if sleeping_listener_branches:
                collect_sl_branch(sl_candidates, pair, ep, markers)
            realised[treatment] += 1
            found.add(sid)
    if found != {sid for sid, row in attempted.items() if row["reject"] is None}:
        raise ValueError("Accepted resume rows and the shard reports disagree")
    unrun = sorted(jobs - attempted.keys())
    # (option 1): with unrun_ok the jobs of resume shards that were never run are dropped like rejected
    # jobs (their rows start as removals above); they never stay in their old, policy-contradicting form.
    if not preview and unrun and not unrun_ok:
        raise ValueError(f"Timing jobs missing from shard reports: {len(unrun)}")
    wait_config = {}
    wait_inputs = set()
    wait_pairs, wait_results = [], {}
    if wait is not None:
        paths = list(map(Path, wait_labels or report.get("updates", ())))
        if not paths:
            raise ValueError("Timing wait export requires structural labels")
        threshold = report.get("threshold", .5)
        seed = report.get("seed", policy.SEED)
        labels, _ = label_cache(None, paths, threshold=threshold)
        wait_pairs, wait_inputs, wait_results = wait_rows(wait, generated, tok, labels=labels, seed=seed,
                                                          threshold=threshold)
        wait_config = dict(wait=str(wait), generated=list(map(str, generated)), labels=list(map(str, paths)),
                           seed=seed, threshold=threshold)
        wait_inputs.update(paths)
    kept_branches = len(branches) - len(dropped_branches)
    if not preview:
        base_count = report["existing_chat"] + realised.total() + kept_branches
        per_rule_target = round(base_count / 18)
        by_rule = Counter()
        capped = []
        for pair in wait_pairs:
            timing = pair[0]["timing_policy"]
            category = timing["treatment"]
            if by_rule[category] < per_rule_target:
                capped.append(pair)
                by_rule[category] += 1
            else:
                counts = wait_results["by_rule"]["A" if category == "explicit_wait" else "B"]
                counts["capped_out"] = counts.get("capped_out", 0) + 1
                counts["kept"] -= 1
                counts["retimed"] -= timing["final_opening"]["treatment"] == "retime_later"
        wait_results.update(target_each=per_rule_target, capped_out=len(wait_pairs) - len(capped), exported=len(capped),
                            share_by_rule={rule: by_rule[rule] / (base_count + len(capped))
                                           for rule in ("explicit_wait", "checkin")})
        wait_pairs = capped
    for ex, _ in wait_pairs:
        if ("streaming", ex["id"]) in receipts:
            raise ValueError(f"{ex['id']}: wait row collides with existing export id")
        realised[ex["timing_policy"]["treatment"]] += 1

    source_manifest = source / "manifest.json"
    old_manifest = v3.read_json(source_manifest)
    mixfix = old_manifest.get("mixfix")
    if mixfix and dropped_branches:
        mixfix = dict(mixfix, long_branches={sid: delay for sid, delay in mixfix.get("long_branches", {}).items()
                                            if sid not in dropped_branches})
    timing = dict(source=str(source.resolve()), source_manifest_sha256=mix.sha256(source_manifest),
                  source_receipts=str((source / "selection_ids.jsonl").resolve()),
                  rekeys=str(REKEYS), plan=str(plan_file), preview=preview,
                  dropped_branches=sorted(dropped_branches), unrun_jobs=unrun if unrun_ok else [], no_wait=no_wait,
                  replaced=sorted(sid for (kind, sid), pair in edits.items() if kind == "streaming" and pair),
                  added=sorted(ex["id"] for ex, _ in wait_pairs))
    if wait_config:
        timing["wait"] = wait_config
    splice_report = {}
    if mode != "earliest":
        timing["splice"] = dict(variant=splice, seed=report["seed"])
        count = splice_counts["retime_later_exported"]
        splice_report["splice"] = dict(variant=splice, **splice_counts,
                                      one_timer_share=splice_counts["one_timer"] / count if count else 0)
    inputs = {plan_file, report_file, source_manifest, source / "selection_ids.jsonl", branch_file, REKEYS,
              *resumed, *resume_reports, *wait_inputs, *generated_reports}
    added_branches, sl_report = [], {}
    if sleeping_listener_branches:
        seed = report.get("seed", policy.SEED)
        added_branches, result = sl_branches(sl_candidates, markers, seed)
        sl_report["sleeping_listener_branches"] = result
        timing["sleeping_listener_branches"] = dict(seed=seed, delays={ex["id"]: ex["branch"]["delay_s"]
                                                                       for ex, _ in added_branches})
        if {("branch", ex["id"]) for ex, _ in added_branches} & receipts.keys():
            raise ValueError("Sleeping-listener branch id collides with existing export id")
    manifest = write_overlay(out, source, edits, added_branches, inputs, mixfix,
                             timing_rows=wait_pairs, timing_metadata=timing)
    return manifest, dict(realised=realised, dropped_branches=len(dropped_branches),
                          branches=dict(checked=len(branches), kept=kept_branches, checks_passed=branch_checks,
                                        by_delay=branch_delays, dropped=dropped_branches),
                          null_trim=dict(count=null_trims.total(), histogram_steps=null_trims,
                                         eligible_original=len(trim_eligible), original_outcomes=Counter(trim_outcomes.values()),
                                         regenerated_trimmed=regenerated_trims),
                          pending=[] if unrun_ok else unrun, unrun_dropped=len(unrun) if unrun_ok else 0,
                          unrun_by_task=Counter(plan[sid].get("task") for sid in unrun) if unrun_ok else {},
                          rejected_resumes=Counter(r["reject"] for r in attempted.values() if r["reject"]),
                          no_policy_opening=report["totals"].get("no_policy_opening", 0), other_drops=outcomes,
                          waits=wait_results, preview=preview, **splice_report, **sl_report)
