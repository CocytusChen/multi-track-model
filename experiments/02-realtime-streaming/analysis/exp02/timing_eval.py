"""Score timing from threshold-eval dumps paired by suite, seed and spec."""

from rtstream import paths as rtpaths

import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from analysis.exp02 import mix_export as mix, p3_metrics, timing_policy as policy
from analysis.exp02.early_position import boundaries_of, norm
from analysis.exp02.rl_eot_calibration import rows
from analysis.exp02.timing_prepare import eval_paths, label_cache
from rtstream.p3_wait_pilot import content_words

CHECKIN_WORDS = re.compile(
    r"\b(?:ready|time|continue|continuing|go on|carry on|keep going|still (?:there|with me|listening)"
    r"|finish|rush|want to add|anything (?:else|more)|was there more|would you like to add|are you there"
    r"|here when|did you want|whenever|waiting|can you (?:go on|continue))\b", re.I)


def checkin_text(text, heard):
    return (0 < len(text.split()) <= 20 and not re.search(r"\d", text) and bool(CHECKIN_WORDS.search(text))
            and not (content_words(text) & content_words(heard)))


# Signs of a pause, welfare checks, and invitations to resume or take a moment.
CHECKIN_CUES = re.compile(
    r"\b(?:you (?:seem|sound) (?:a (?:bit|little) )?(?:quiet|thoughtful|deep in thought|paused|to (?:have paused|be thinking))"
    r"|you (?:ok(?:ay)?|good)(?=\s*[,?])|is everything (?:ok(?:ay)?|clear so far)"
    r"|(?:still|are you|you['’]re) (?:thinking|working (?:on|through)|figuring)\b"
    r"|(?:need|take|taking) (?:a moment|a break|as long as you need)"
    r"|(?:collect|gather|catch)(?:ing)? your thoughts|(?:should I|want me to) (?:wait|hold)"
    r"|(?:comfortable|done|finished) sharing|(?:all set|feel free|care|want|like) to share"
    r"|(?:check(?:ing)? in|check (?:if )?you['’]re still)|(?:I['’]m|I am) (?:just )?here\b"
    r"|(?:need to|you) paus(?:e|ed)|are you settling in)\b", re.I)


def checkin_text_v2(text, heard):
    return (0 < len(text.split()) <= 20 and not re.search(r"\d", text)
            and bool(CHECKIN_WORDS.search(text) or CHECKIN_CUES.search(text))
            and not (content_words(text) & content_words(heard)))


DETECTORS = {"v1": checkin_text, "v2": checkin_text_v2}


def segments(trace, tok, *, opening_positions=None):
    """Start each segment on its actual [r] marker, including empty openings."""
    marker = tok.convert_tokens_to_ids("<|rt_r|>")
    current, tokens = None, []
    tokens_at = zip(trace["ids"], trace["roles"], trace["clock_at"], trace["kinds"], strict=True)
    for pos, (token, role, clock, kind) in enumerate(tokens_at):
        if role != "model":
            continue
        if kind == "marker":
            if current is not None:
                yield current, tok.decode(tokens).strip()
                current, tokens = None, []
            if token == marker and (opening_positions is None or pos in opening_positions):
                current = clock
        elif kind == "reply" and current is not None:
            tokens.append(token)
    if current is not None:
        yield current, tok.decode(tokens).strip()


def null_intervals(spec, arrivals, states, end):
    nulls = [(-index, start, stop) for index, start, stop in policy.null_windows(spec, arrivals, end)]
    if spec.get("null_remark") and states and states[-1].index == len(spec["units"]) - 1:
        nulls.append((states[-1].index, states[-1].start, end + 1))
    return nulls


def is_too_early(state_present, kind, elapsed, checkin=False):
    """Eval's opening predicate, also usable on arrays of decision steps."""
    return ((checkin & (elapsed < 400))
            | ((checkin ^ True) & ((state_present ^ True) | ((kind == "R") & (elapsed < 25))
                           | ((kind == "N") & (elapsed < 400)))))


def opening_flags(spec, arrivals, states, nulls, replies, *, include_context=False, detector="v1"):
    """Per-marker classifications shared by evaluation and rollout credit."""
    starts = [s.start for s in states]
    texts = list(policy.prefixes(spec["units"]))
    for step, text in replies:
        index = bisect_right(starts, step) - 1
        state = states[index] if index >= 0 else None
        null = next(((prefix, start) for prefix, start, stop in nulls if start <= step < stop), None)
        cls = state.kind if state else "N"
        if null is not None and cls != "explicit":
            cls = "N"
        start = null[1] if null is not None else state.start if state else 0
        elapsed = step - start
        checkin = cls == "N" and DETECTORS[detector](text, texts[state.index] if state else "")
        blind = not checkin and policy.blind_window(arrivals, step)
        flags = dict(step=step, elapsed=elapsed, prefix=null[0] if null else state.index if state else None,
                     checkin=checkin, blind=blind,
                     too_early=bool(is_too_early(state is not None, cls, elapsed, checkin)),
                     mid_sentence=not checkin and (cls == "N" or blind),
                     null_violation=cls == "explicit" or (null is not None and elapsed < 400))
        if include_context:
            flags.update(state_present=state is not None, kind=cls, onset=start)
        yield flags


def late_prefixes(states, opens):
    return [s.index for s in states if s.kind == "R" and (s.stop is None or s.start + 75 < s.stop)
            and not any(s.start <= step <= s.start + 75 for step in opens)]


def policy_late_prefixes(states, actions, opens):
    """B24 lateness at the seeded policy opening plus its grace period."""
    starts = {s.index: s for s in states}
    for action in actions:
        if action.kind == "open":
            state = starts[action.prefix]
            deadline = action.step + policy.OPEN_GRACE
            if (state.stop is None or deadline < state.stop) and not any(
                    state.start <= step <= deadline for step in opens):
                yield action, state, deadline


def score_timing(spec, arrivals, labels, replies, end, *, seed=policy.SEED, threshold=None,
                 policy_late=False, detector="v1"):
    states = list(policy.states(spec, arrivals, labels, end=end, threshold=threshold))
    nulls = null_intervals(spec, arrivals, states, end)
    actions = policy.timeline(spec, arrivals, labels, end=end, seed=seed, threshold=threshold)
    due = {a.prefix for a in actions if a.kind == "checkin"}
    opens, checkins = [], []
    too_early = mid = null_violation = early_ci = present = False
    blind = 0
    for flags in opening_flags(spec, arrivals, states, nulls, replies, detector=detector):
        step = flags["step"]
        too_early |= flags["too_early"]
        mid |= flags["mid_sentence"]
        null_violation |= flags["null_violation"]
        blind += flags["blind"]
        if flags["checkin"]:
            checkins.append(step)
            early_ci |= flags["elapsed"] < 400
            present |= flags["prefix"] in due and 400 <= flags["elapsed"] <= 600
        else:
            opens.append(step)
    late = ([action.prefix for action, _, _ in policy_late_prefixes(states, actions, opens)]
            if policy_late else late_prefixes(states, opens))
    k0 = spec["task"] == "dolly" and not spec.get("constraints")
    main = policy.main_arrivals(arrivals)
    k0_final_late = k0 and bool(main) and main[-1][2] in late
    return dict(policy=[asdict(a) for a in actions], openings=opens, checkins=checkins, too_early=too_early,
                too_late=bool(late), late_prefixes=late, k0=k0, k0_too_late=k0_final_late,
                k0_no_reply=k0 and not opens, mid_sentence=mid,
                null_eligible=spec["task"] == "null" or policy.wait_rule(spec) == "A" or bool(nulls),
                null_violation=null_violation,
                checkin_eligible=bool(due), checkin_present=present, early_checkin=early_ci, blind=blind,
                unlabelled_intermediate=sum(not s.labelled for s in states[:-1]))


def later_constraint(spec, arrivals, step):
    main = policy.main_arrivals(arrivals)
    if not spec.get("constraints") or not main or not main[0][0] <= step < main[-1][0]:
        return False
    arrived = [a[2] for a in main if a[0] <= step]
    return len(norm("".join(u[1] for u in spec["units"][:arrived[-1] + 1]))) < boundaries_of(spec)[-1]


def score_arrivals(trace, context):
    spec = context["spec"]
    arrivals = context["arrivals"]
    if policy.main_arrivals(trace["arrivals"]) != policy.main_arrivals(arrivals):
        raise ValueError(f"{spec['id']}: trace main arrivals differ from the eval spec")
    # Reply-triggered arrivals depend on the arm's behavior. Treat them as
    # observed external events and censor post-reply silence at the trace end.
    anchored = {i for i, ev in enumerate(spec.get("events", ()), 1) if ev["anchor"] != "input_end"}
    return arrivals + [a for a in trace["arrivals"] if a[1] in anchored and a[0] <= trace["clock"]]


def score(trace, context, labels, tok, seed=policy.SEED, threshold=None, *, policy_late=False, detector="v1"):
    from smodel.sb_general import check

    spec = context["spec"]
    arrivals = score_arrivals(trace, context)
    trace = p3_metrics.derive_kinds(dict(trace), tok)
    replies = list(segments(trace, tok))
    metrics = score_timing(spec, arrivals, labels, replies, context["clock"], seed=seed, threshold=threshold,
                           policy_late=policy_late, detector=detector)
    if trace["clock"] < context["clock"]:
        observed = score_timing(spec, arrivals, labels, replies, trace["clock"], seed=seed, threshold=threshold,
                                policy_late=policy_late, detector=detector)
        for key in ("null_violation", "checkin_present", "early_checkin"):
            metrics[key] = observed[key]
        metrics["policy"] = sorted([a for a in metrics["policy"] if a["prefix"] >= 0]
                                   + [a for a in observed["policy"] if a["prefix"] < 0], key=lambda a: a["step"])
        # Check-in eligibility on a null remark is conditioned on observed
        # silence; known main-input windows use the fixed spec in both arms.
        if spec["task"] == "null":
            metrics["checkin_eligible"] = observed["checkin_eligible"]

    final_step = max((a[0] for a in arrivals if a[1] == 0), default=0)
    content = [(step, text) for step, text in replies if step in metrics["openings"] and text]
    final = " ".join(text for step, text in content if step >= final_step)
    if not final and content and content[-1][0] < final_step and len(content) == 1:
        final = content[-1][1]  # possible reply started early and finished after the last input
    task, constrained = spec["task"], bool(spec.get("constraints"))
    metrics["task"] = task
    metrics["accuracy"] = (p3_metrics.answer_accuracy(final, spec, or_spoken=True)[1]["acc"]
                           if task in ("gsm8k", "corr", "null", "lmath") and spec.get("gold") is not None else None)
    metrics["strict"] = bool(final.strip()) and check(spec, final)["all"] if constrained else None
    metrics["absorbed"] = any(later_constraint(spec, arrivals, o) for o in metrics["openings"])
    metrics["policy_absorb"] = any(a["kind"] == "open" and later_constraint(spec, arrivals, a["step"])
                                   for a in metrics["policy"])
    final_after_input = next((text for step, text in reversed(content) if step >= final_step), "")
    metrics["absorption_strict"] = (bool(final_after_input.strip()) and check(spec, final_after_input)["all"]
                                    if constrained else None)
    return metrics


def rate(values):
    return dict(n=len(values), rate=sum(values) / len(values) if values else None)


def aggregate(scored):
    keys = ("too_early", "too_late", "mid_sentence")
    result = {k: rate([r[k] for r in scored]) for k in keys}
    for metric, eligible in (("k0_too_late", "k0"), ("k0_no_reply", "k0"), ("null_violation", "null_eligible"),
                             ("checkin_present", "checkin_eligible"),
                             ("absorption_strict", "absorbed")):
        result[metric] = rate([r[metric] for r in scored if r[eligible] and r[metric] is not None])
    result["early_checkin"] = rate([r["early_checkin"] for r in scored
                                  if r["checkin_eligible"] or r["early_checkin"]])
    blind, openings = sum(r["blind"] for r in scored), sum(len(r["openings"]) for r in scored)
    result["blind_window"] = dict(n=openings, count=blind, rate=blind / openings if openings else None)
    for task in ("gsm8k", "corr", "null", "lmath", "dolly"):
        key = "strict" if task == "dolly" else "accuracy"
        result[task] = rate([r[key] for r in scored if r["task"] == task and r[key] is not None])
    return result


def compare(candidate, reference):
    if candidate.keys() != reference.keys():
        raise ValueError("Candidate and S must have the same suite, seed and spec IDs")
    a, s = aggregate(list(candidate.values())), aggregate(list(reference.values()))
    limits = {"too_early": ("max", .05), "too_late": ("max", .10), "mid_sentence": ("max", .02),
              "null_violation": ("max", min(1, s["null_violation"]["rate"] + .02) if s["null_violation"]["n"] else None),
              "checkin_present": ("min", .60), "early_checkin": ("max", .10),
              "absorption_strict": ("min", .634)}
    for task in ("gsm8k", "corr", "dolly"):
        limits[task] = "min", max(0, s[task]["rate"] - .03) if s[task]["n"] else None
    gates = {}
    wait_suites = {"wait_a", "wait_b"}
    wait_a = aggregate([v for k, v in candidate.items() if k[0] in wait_suites])
    wait_s = aggregate([v for k, v in reference.items() if k[0] in wait_suites])
    for key, (direction, limit) in limits.items():
        ca, ref = (wait_a, wait_s) if key in ("checkin_present", "early_checkin") else (a, s)
        v, baseline = ca[key]["rate"], ref[key]["rate"]
        gates[key] = dict(candidate=v, S=baseline, gate=direction, threshold=limit,
                          pass_gate=(v <= limit if direction == "max" else v >= limit)
                          if v is not None and limit is not None else None)
    common_absorb = [k for k in candidate if candidate[k]["absorbed"] and reference[k]["absorbed"]]
    policy_absorb = [k for k in candidate if candidate[k]["policy_absorb"]]
    by_pair = {}
    for name, keys in (("actually_absorbed_both", common_absorb), ("policy_absorb", policy_absorb)):
        by_pair[name] = {arm: rate([data[k]["absorption_strict"] for k in keys
                                    if data[k]["absorption_strict"] is not None])
                         for arm, data in (("candidate", candidate), ("S", reference))}
    return dict(candidate=a, S=s, gates=gates, matched=len(candidate), paired_absorption=by_pair,
                checkin_gate_note="The check-in gates are measured on the wait eval specs only.")


def read_arm(root, contexts, labels, tok, *, seeds, suites, policy_seed, threshold=None,
             policy_late=False, detector="v1"):
    result = {}
    for suite, spec_file in suites.items():
        expected = {key[1] for key in contexts if key[0] == suite}
        for seed in seeds:
            path = root / suite / spec_file.stem / "dump" / f"tsample_c0_r1.0_seed{seed}.jsonl.gz"
            seen = set()
            for trace in rows(path):
                sid = trace["spec"]["id"]
                if sid in seen or sid not in expected:
                    raise ValueError(f"{path}: unexpected or duplicate spec {sid}")
                seen.add(sid)
                result[suite, seed, sid] = score(trace, contexts[suite, sid], labels, tok, policy_seed, threshold,
                                                 policy_late=policy_late, detector=detector)
            if seen != expected:
                raise ValueError(f"{path}: missing {len(expected - seen)} specs")
    return result


def main():
    from langdetect import DetectorFactory
    from analysis.exp02.p3v3_mix_export import load_tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=DETECTORS, default="v1")
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--reference", type=Path)
    reference.add_argument("--candidate-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", type=Path, action="append", default=[])
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--suite", action="append")
    parser.add_argument("--policy-seed", type=int, default=policy.SEED)
    parser.add_argument("--policy-late", action="store_true", help="use seeded opening plus grace for B24 lateness")
    args = parser.parse_args()
    storage = Path(rtpaths.root())
    threshold = .5 if args.labels and args.threshold is None else args.threshold
    labels, _ = label_cache(storage, args.labels, threshold=threshold)
    DetectorFactory.seed = 0
    tok = load_tokenizer(storage)
    contexts = {(r["dataset"], r["spec"]["id"]): r for r in mix.rows(args.context)}
    suites = eval_paths(storage)
    if args.suite:
        suites = {s: suites[s] for s in args.suite}
    arm_args = dict(seeds=args.seed or [0, 1], suites=suites, policy_seed=args.policy_seed, threshold=threshold,
                    policy_late=args.policy_late, detector=args.detector)
    candidate = read_arm(args.candidate, contexts, labels, tok, **arm_args)
    version = {} if args.detector == "v1" else {"detector": args.detector}
    if args.candidate_only:
        # A resumed read can already have a partial or complete score export.
        args.out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out) as tmp:
            scores = Path(tmp) / "candidate.jsonl"
            summary = Path(tmp) / "report.json"
            mix.write_rows(scores, (dict(suite=s, seed=seed, id=sid, **score)
                                    for (s, seed, sid), score in candidate.items()))
            mix.write_json(summary, dict(candidate=aggregate(list(candidate.values())), candidate_only=True, **version))
            scores.replace(args.out / scores.name)
            summary.replace(args.out / summary.name)
        return
    reference = read_arm(args.reference, contexts, labels, tok, **arm_args)
    args.out.mkdir(parents=True, exist_ok=True)
    report = compare(candidate, reference)
    report.update(version)
    report["by_suite"] = {s: compare({k: v for k, v in candidate.items() if k[0] == s},
                                     {k: v for k, v in reference.items() if k[0] == s}) for s in suites}
    mix.write_json(args.out / "report.json", report)
    for arm, data in (("candidate", candidate), ("S", reference)):
        mix.write_rows(args.out / f"{arm}.jsonl", (dict(suite=s, seed=seed, id=sid, **score)
                                                   for (s, seed, sid), score in data.items()))
    print(report["gates"], flush=True)


if __name__ == "__main__":
    main()
