"""Replay kept P2v2 speech episodes with aligned noisy arrivals, on CPU.

The optional content guard biases the noise away from words the teacher repeats.
"""
from __future__ import annotations

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import accumulate
import json
import multiprocessing
import os
from pathlib import Path
import random
import re

from analysis.exp02.mix_export import stream_example, write_json, write_rows
from rtstream.jsonl_io import exists_jsonl, open_jsonl

TASKS = ("gsm8k", "corr", "null", "dolly")
EXPORT = "runs/p2v2_sft_data/mix_20261128T112144Z"
SPEC_HEAD = re.compile(r'^\{"spec":\s*\{"id":\s*"([^"]+)",\s*"task":\s*"[^"]+",\s*"kind":\s*"([^"]+)"')
BASE_ENV = dict(RT_ARM="A", RT_V3="1", RT_V4="1", RT_V46="1", RT_SENT="punkt", RT_CLEAN5="1", RT_RELAYOUT2="1")
TEACHER_ENV = dict(RT_THINK_AFTER="0", RT_SYS4="short", RT_REPLY_CUE="1", RT_META4="0", RT_BUDGET="1",
                   RT_LIVE_LABEL="1")
JOIN_ENV = dict(RT_JOIN_DIGIT="1", RT_JOIN_LETTER="1")
GUARD_MAX_ROUNDS = 3
FUNCTION_WORDS = frozenset("""
    a an the this that these those some any all both each either neither every no another other such
    much many more most less least fewer few several enough own same
    i me my mine myself you your yours yourself yourselves he him his himself she her hers herself
    it its itself we us our ours ourselves they them their theirs themselves
    who whom whose what which whoever whatever whichever when where why how here there
    am is are was were be been being have has had having do does did done doing
    can could may might must shall should will would ought
    and or nor but if than as because although though while whereas whether unless until since
    before after once so yet for in on at by from to of about above across against along among
    around behind below beneath beside between beyond despite down during except inside into
    near off onto out outside over past per through throughout toward towards under underneath
    unlike up upon via with within without
    not only also too very just even still already again ever never always often sometimes
    now then thus hence therefore indeed yes t tis
    aren't can't couldn't didn't doesn't don't hadn't hasn't haven't isn't mightn't mustn't
    needn't shan't shouldn't wasn't weren't won't wouldn't
    i'm i've i'll i'd you're you've you'll you'd he's he'll he'd she's she'll she'd
    it's it'll it'd we're we've we'll we'd they're they've they'll they'd
    that's that'll that'd there's there'll there'd here's what's what'll what'd
    who's who'll who'd where's when's why's how's let's
""".split())


class ReplayReject(ValueError):
    pass


def storage():
    return Path(rtpaths.root())


def output_dir(prefix, out=None):
    root = storage() / "runs/p3v3/noise"
    path = (Path(out) if out else root / f"{prefix}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}").resolve()
    roots = [p.resolve() for p in (root, root.with_name("b4fix2"))]
    if not any(path.is_relative_to(p) and path != p for p in roots):
        raise ValueError(f"Output must be inside {roots[0]} or {roots[1]}")
    path.mkdir(parents=True)
    return path


def rows(path):
    with open_jsonl(str(path)) as f:
        yield from (json.loads(line) for line in f)


def visible_sources(export):
    """Read just the kept IDs and their clean profiles from the export."""
    original = {}
    for line in rows(export / "streaming.jsonl"):
        if line["task"] not in TASKS:
            continue
        p = line["provenance"]
        if p["repaired"]:
            name = "full5_new_clean.jsonl" if p["source"] == "new_p2v2" else "full5_old_clean.jsonl"
        else:
            name = "episodes.jsonl"
        if line["id"] in original:
            raise ValueError(f"Ambiguous kept id: {line['id']}")
        original[line["id"]] = (Path(p["clean_dir"]) / name, line["task"])
    return original


def find_speech(export):
    """Index forms from the exact kept candidate files. Scan only the spec header."""
    by_clean = defaultdict(set)
    sources = visible_sources(export)
    for sid, (path, _) in sources.items():
        by_clean[path].add(sid)
    speech = set()
    for path, wanted in by_clean.items():
        unseen = wanted.copy()
        with open_jsonl(str(path)) as f:
            for line in f:
                match = SPEC_HEAD.match(line)
                if match is None:
                    sp = json.loads(line)["spec"]
                    sid, form = sp["id"], sp["kind"]
                else:
                    sid, form = match.groups()
                if sid in unseen:
                    unseen.remove(sid)
                    if form == "speech":
                        speech.add(sid)
                    if not unseen:
                        break
        if unseen:
            raise ValueError(f"{path} is missing {len(unseen)} kept ids")
    return {sid: sources[sid][1] for sid in speech}


def sampling(speech, levels, seed, *, delay, exclude=(), confusions=None):
    """Draw each level in proportion to the speech share of the four comparison tasks."""
    by_task = {task: sorted(sid for sid, label in speech.items() if label == task) for task in TASKS}
    total = len(speech)
    exclude = set(exclude)
    rng = random.Random(seed)
    result = {}
    for level, size in levels.items():
        targets = {task: size * len(by_task[task]) / total for task in TASKS}
        counts = {task: int(targets[task]) for task in TASKS}
        for task in sorted(TASKS, key=lambda t: counts[t] - targets[t])[:size - sum(counts.values())]:
            counts[task] += 1
        for task, n in counts.items():
            eligible = [sid for sid in by_task[task] if sid not in result and sid not in exclude]
            for sid in rng.sample(eligible, n):
                assignment = dict(level=level, policy="protected", seed=rng.randrange(1 << 32),
                                  delay_s=None if delay else 0)
                if confusions:
                    assignment["confusions"] = str(confusions.resolve())
                result[sid] = assignment
    return result


def source_paths(example, receipt):
    clean = Path(receipt["input"])
    p = example["provenance"]
    if p["repaired"]:
        raw_dir = clean.parent / clean.name.split("_clean.", 1)[0]
    else:
        raw_dir = clean.parent.with_name(clean.parent.name.split("_clean", 1)[0])
    return clean, raw_dir / "episodes.jsonl"


def clean_env(example, clean_path):
    """Profiles from reclean_rb.sh, reclean_cell.sh, p2v2_pilot.sh and d2_repair_clean.py."""
    task, p = example["task"], example["provenance"]
    old = p["source"] == "old_p2"
    env = dict(BASE_ENV)
    if not old or task in {"corr", "dolly"}:
        env.update(TEACHER_ENV)
    if task == "dolly":
        env.update(RT_EARLYCUE="1", RT_FINALREPLY="1")
    else:
        env.update(RT_STRIP_BOX="1")
        if old:
            env["RT_STRIP_BOX_ALL"] = "1"
        elif task in {"gsm8k", "null", "corr"}:
            env.update(RT_ANSWER_REF="offline2", RT_SHORTMATH_SPOKEN="1")
        elif task == "lmath":
            env.update(RT_LMATH_V2="1", RT_LMATH_SPOKEN="1", RT_LMATH_V2_SHIFT="1", RT_SAY_BRACKETS="1",
                       RT_BCHUNK_REQ="1", RT_SAY_RESAMPLE="1", RT_SAY_NOSKIP="1")
        if task == "corr":
            env.update(RT_CORRVAL="1", RT_HALFSENT="1", RT_HALFSENT_JOINS="all", RT_FILLSPAN="1")
            if not old:
                env["RT_CORR_DIRECT"] = "3"
    if "_mf1127" in str(clean_path) or p["repaired"]:
        env.update(JOIN_ENV)
    return env


def identity(row):
    sp, resume = row["spec"], row.get("resume") or {}
    return sp["id"], sp.get("round", 0), sp.get("cand", 0), resume.get("attempt")


def payload(row):
    return [(k, t) for k, t, r in zip(row["kinds"], row["ids"], row["roles"])
            if r == "model" and k in ("think", "reply")]


def raw_candidates(path, wanted):
    out = defaultdict(list)
    with open_jsonl(str(path)) as f:
        for line in f:
            head = SPEC_HEAD.match(line)
            if head and head[1] not in wanted:
                continue
            d = json.loads(line)
            key = identity(d)
            if key[0] in wanted and key == wanted[key[0]]:
                out[key[0]].append(d)
    return out


def render(example, d, clean):
    p = example["provenance"]
    return stream_example(example["task"], p["source"], example["id"], dict(d, _mix_input=clean), p["cell"], p["repaired"])


def aligned_needs(raw, need, clean_machine, noisy_machine, align):
    """Map visible raw token prefixes to aligned noisy token prefixes per utterance."""
    clean = defaultdict(list)
    noisy = defaultdict(list)
    for a in clean_machine.arrivals:
        clean[a.utt].append(a.ids)
    for a in noisy_machine.arrivals:
        noisy[a.utt].append(a.ids)
    for machine, targets in ((clean_machine, clean), (noisy_machine, noisy)):
        for utt, event in enumerate(machine.events, 1):
            targets[utt] = [ids for _, ids, _, _ in event.units]
    prefix = {utt: list(accumulate(map(len, units))) for utt, units in noisy.items()}
    raw_arrivals = iter(raw["arrivals"])
    raw_user = [t for r, t in zip(raw["roles"][raw["prompt_len"]:], raw["ids"][raw["prompt_len"]:])
                if r != "model" and t < 151669]
    current = next(raw_arrivals, None)
    last = {}
    remaining = 0
    consumed = 0
    out = {}
    for pos, count in sorted(need.items()):
        while consumed < count:
            if current is None:
                raise ReplayReject("raw_user_alignment")
            _, utt, j, n, _ = current
            if utt not in clean or j >= len(clean[utt]) or len(clean[utt][j]) != n:
                raise ReplayReject("raw_user_alignment")
            take = min(count - consumed, n - remaining)
            if raw_user[consumed:consumed + take] != clean[utt][j][remaining:remaining + take]:
                raise ReplayReject("raw_user_alignment")
            consumed += take
            remaining += take
            if take:
                last[utt] = j, remaining
            if remaining == n:
                remaining = 0
                current = next(raw_arrivals, None)
        requirements = {}
        for utt, (j, tokens_seen) in last.items():
            if utt == 0:
                mapped = align["source_to_unit"][j]
            else:
                mapped = align["events"][utt - 1][j]
            if mapped is not None:
                requirements[utt] = prefix[utt][mapped]
                if utt != 0:
                    requirements[utt] += tokens_seen - len(clean[utt][j])
        out[pos] = requirements
    return out


def seen_violations(d):
    """The p2_audit token-count check plus the per-utterance prefix and coverage checks."""
    seen = dict(d["raw_need"])
    per_utt = dict(d["raw_need_utterances"])
    n, violations = 0, 0
    delivered = Counter()
    arrivals = iter(d["arrivals"])
    current = next(arrivals, None)
    remaining = 0
    for i in range(d["prompt_len"], len(d["ids"])):
        if d["roles"][i] != "model" and d["ids"][i] < 151669:
            while current is not None and current[3] == remaining:
                remaining = 0
                current = next(arrivals, None)
            if current is None or current[0] > d["clock_at"][i]:
                violations += 1
            if current is not None:
                delivered[current[1]] += 1
                remaining += 1
            n += 1
        elif d["roles"][i] == "model":
            if d["kinds"][i] in ("think", "reply") and i not in seen:
                violations += 1
            if i in seen and (n < seen[i] or i not in per_utt
                              or any(delivered[u] < count for u, count in per_utt[i])):
                violations += 1
    return violations


def restatements(d, tok):
    from analysis.exp02.ood_asr import wer_words

    return _restatements(d, tok, wer_words)


def content_words(text):
    from analysis.exp02.ood_asr import NUMBER_WORDS, WORD
    from rtstream.asr_noise import WHOLE_WORD

    for m in WHOLE_WORD.finditer(text):
        word = m[0].casefold().replace("’", "'")
        if WORD.fullmatch(word) and word not in FUNCTION_WORDS and word not in NUMBER_WORDS:
            yield word


def content_restatements(d, tok):
    return _restatements(d, tok, content_words)


def _restatements(d, tok, words):
    from rtstream.p2_filter import stream_text

    heard = set(words("".join(t for _, t, _ in d["spec"]["units"])))
    # Dynamic remarks keep their text. Only count words absent from the complete noisy input.
    for ev, *_ in d["fired"]:
        heard.update(words(d["spec"]["events"][ev]["text"]))
    meta = d["spec"]["asr_noise"]
    lost = {w for ed in meta["edits"] if ed["kind"] in {"deletion", "garble", "substitution"}
            for w in words(ed["before"])} - heard
    hits = Counter(w for k in ("think", "reply") for w in words(stream_text(d, tok, k)) if w in lost)
    return dict(hits)


def first_reply(d):
    end = d["input_end"]
    return (next((t for t, k in zip(d["clock_at"], d["kinds"]) if k == "reply" and t >= end), None)
            if end is not None else None)


def _initial_guard_metrics(assignment):
    return dict(guard_rounds=0, protected_words=sorted(set(assignment.get("protect_words") or ())),
                initial_content_restatements={})


def _guarded_replay(replay, assignment, tok, metrics):
    for round_number in range(GUARD_MAX_ROUNDS + 1):
        noisy, timing = replay(assignment)
        hits = content_restatements(noisy, tok)
        if round_number == 0:
            metrics["initial_content_restatements"] = hits
        if not hits:
            return noisy, timing
        if round_number == GUARD_MAX_ROUNDS:
            raise ReplayReject("content_restatement")
        words = sorted(set(metrics["protected_words"]).union(hits))
        metrics.update(guard_rounds=round_number + 1, protected_words=words)
        assignment = dict(assignment, protect_words=words)


def _replay(example, candidates, clean, assignment, tok, ids, stok, guard_metrics=None):
    from rtstream import p2_build, p2_clean

    for raw in candidates:
        if raw["spec"]["kind"] != "speech":
            raise ReplayReject("not_speech")
        if raw["spec"].get("closed_loop"):
            raise ReplayReject("closed_loop")
        if example["provenance"]["repaired"] and not raw.get("accepted_clean"):
            continue
        base, _, _, _ = p2_clean.clean_one(raw, tok, ids, stok, [])
        if base is not None and render(example, base, clean) == example:
            break
    else:
        raise ReplayReject("zero_replay_mismatch" if candidates else "raw_candidate_missing")

    clean_e = p2_build.episode(raw["spec"], tok, ids, stok)
    # Repairs can add flags to the spec during generation. Check the actual arrival stream
    # before applying any alignment; a different reconstruction must never be used.
    if [tuple(u) for u in raw["spec"]["units"]] != clean_e.spec["units"]:
        raise ReplayReject("raw_units_mismatch")

    def replay(noise_assignment):
        return _replay_noisy(raw, base, clean_e, noise_assignment, tok, ids, stok)

    noisy, metrics = (replay(assignment) if guard_metrics is None
                      else _guarded_replay(replay, assignment, tok, guard_metrics))
    metrics["restatements"] = restatements(noisy, tok)
    return noisy, metrics


def _replay_noisy(raw, base, clean_e, assignment, tok, ids, stok):
    from rtstream import p2_build, p2_clean
    noisy_e = p2_build.episode(dict(raw["spec"], asr_noise=assignment), tok, ids, stok)
    noise = noisy_e.spec["asr_noise"]
    same = not noise["edits"] and not noise["delay_s"] and noisy_e.spec["units"] == clean_e.spec["units"]
    if same:
        noisy = dict(base, spec=noisy_e.spec, relayout_need_waits=0)
        # The identity case inherits the original audit. Shells where cleaning was a
        # pass-through derive their prefix needs directly from the raw timeline.
        cum, checks = 0, {}
        for i in range(raw["prompt_len"], len(raw["ids"])):
            if raw["roles"][i] != "model":
                cum += raw["ids"][i] < 151669
            else:
                checks[i] = cum
        if base.get("raw_need") is None:
            noisy["raw_need"] = list(checks.items())
        noisy["raw_need_utterances"] = [(p, []) for p, _ in noisy["raw_need"]]
    else:
        def rebuild(need):
            return noisy_e, aligned_needs(raw, need, clean_e.m, noisy_e.m, noise["align"])

        noisy, why, _, _ = p2_clean.clean_one(raw, tok, ids, stok, [], replay_input=rebuild)
        if noisy is None:
            raise ReplayReject(why or "clean_rejected")
    if payload(noisy) != payload(base):
        raise ReplayReject("teacher_tokens_changed")
    if seen_violations(noisy):
        raise ReplayReject("seen")
    # Detect a truncated input tail even when it was never required by a model token.
    if noisy["input_end"] is None or len(noisy["fired"]) != len(base["fired"]):
        raise ReplayReject("input_incomplete")
    before, after = first_reply(base), first_reply(noisy)
    shift = (after - before) / p2_build.R if before is not None and after is not None else None
    relative = ((after - noisy["input_end"]) - (before - base["input_end"])) / p2_build.R if shift is not None else None
    metrics = dict(relayout_need_waits=noisy["relayout_need_waits"], reply_shift_s=shift,
                   reply_latency_shift_s=relative)
    return noisy, metrics


def _worker(env, raw_groups, save_episodes, guard_content):
    # Each worker handles one historical profile, including modules that read RT_ flags at import.
    for key in tuple(os.environ):
        if key.startswith("RT_"):
            del os.environ[key]
    os.environ.update(env)
    from transformers import AutoTokenizer
    from rtstream.p2_build import episode
    from rtstream.format import Ids, extend_tokenizer
    from rtstream.stable_tok import StableTokenizer
    from rtstream.stable_tok import StableTokenizerError

    tok = extend_tokenizer(AutoTokenizer.from_pretrained(storage() / "runs/rt_base_markers", local_files_only=True))
    ids, stok = Ids.of(tok), StableTokenizer(tok)
    for path, jobs in raw_groups.items():
        wanted = {ex["id"]: (ex["id"], ex["round"], ex["provenance"]["cand"], ex["attempt"]) for ex, _, _ in jobs}
        candidates = raw_candidates(path, wanted) if exists_jsonl(str(path)) else {}
        for ex, clean, spec in jobs:
            choices = candidates.get(ex["id"], ())
            raw_spec = next((d["spec"] for d in choices if not ex["provenance"]["repaired"] or d.get("accepted_clean")),
                            None) if save_episodes else None
            result, failure = None, None
            guard_metrics = _initial_guard_metrics(spec) if guard_content else None
            try:
                new, metrics = _replay(ex, choices, clean, spec, tok, ids, stok, guard_metrics)
                raw_spec = new["spec"] if save_episodes else None
                result = (dict(render(ex, new, clean), asr_noise=new["spec"]["asr_noise"]),
                          new if save_episodes else None, metrics)
            except ReplayReject as e:
                failure = str(e)
            except (ValueError, IndexError, KeyError, StopIteration, OverflowError, StableTokenizerError) as e:
                failure = f"alignment:{type(e).__name__}: {e}"
            if failure and raw_spec and raw_spec["kind"] == "speech":
                raw_spec = episode(dict(raw_spec, asr_noise=spec), tok, ids, stok).spec
            yield ex["id"], result, failure, raw_spec, guard_metrics


def _worker_list(env, raw_groups, save_episodes, guard_content=False):
    return list(_worker(env, raw_groups, save_episodes, guard_content))


def run(export, assignments, out, *, workers=2, save_episodes=False, guard_content=False):
    examples = {ex["id"]: ex for ex in rows(export / "streaming.jsonl") if ex["id"] in assignments}
    receipts = {r["id"]: r for r in rows(export / "selection_ids.jsonl")
                if r["kind"] == "streaming" and r["id"] in examples}
    profiles = defaultdict(lambda: defaultdict(list))
    failures = {}
    for sid, assignment in assignments.items():
        if sid not in receipts:
            failures[sid] = "not_in_export"
            continue
        ex = examples[sid]
        clean, raw = source_paths(ex, receipts[sid])
        env = tuple(sorted(clean_env(ex, clean).items()))
        profiles[env][raw].append((ex, clean, assignment))
    accepted = {}
    raw_specs = {}
    guards = {} if guard_content else None
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             max_tasks_per_child=1) as pool:
        jobs = [pool.submit(_worker_list, dict(env), groups, save_episodes, guard_content)
                for env, groups in profiles.items()]
        for job in jobs:
            for sid, result, failure, raw_spec, guard_metrics in job.result():
                if failure is None:
                    accepted[sid] = result
                else:
                    failures[sid] = failure
                if raw_spec is not None:
                    raw_specs[sid] = raw_spec
                if guards is not None:
                    guards[sid] = guard_metrics
    if guards is not None:
        for sid, assignment in assignments.items():
            if sid not in guards:
                guards[sid] = _initial_guard_metrics(assignment)
    report = write_results(out, assignments, accepted, failures, examples, save_episodes=save_episodes, guards=guards)
    if save_episodes:
        return report, raw_specs, examples, receipts
    return report


def distribution(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return dict(n=0)
    return dict(n=len(v), min=v[0], mean=sum(v) / len(v), p50=v[(len(v) - 1) // 2],
                p90=v[int(.9 * (len(v) - 1))], max=v[-1])


def write_results(out, assignments, accepted, failures, examples, *, save_episodes=False, guards=None):
    attempts = defaultdict(list)
    for sid, noise in assignments.items():
        task = examples.get(sid, {}).get("task", "unknown")
        label = "off" if noise.get("delay_s") == 0 else "on"
        for key in ("all", f"level/{noise['level']}", f"task/{task}", f"level_task/{noise['level']}/{task}",
                    f"level_delay/{noise['level']}/{label}"):
            attempts[key].append(sid)

    def stats(sids):
        reasons = Counter(failures[sid] for sid in sids if sid in failures)
        ok = [accepted[sid][2] for sid in sids if sid in accepted]
        noise = [accepted[sid][0]["asr_noise"] for sid in sids if sid in accepted]
        off_target = Counter(m["wer_outside_level"] for m in noise if "wer_outside_level" in m)
        restated = sum(bool(m["restatements"]) for m in ok)
        result = dict(attempted=len(sids), passed=len(ok), failed=sum(reasons.values()), reasons=dict(reasons),
                      relayout_need_waits=sum(m["relayout_need_waits"] for m in ok),
                      episodes_with_need_waits=sum(m["relayout_need_waits"] > 0 for m in ok),
                      realised_wer=distribution(m["wer"] for m in noise), wer_outside_level=dict(off_target),
                      reply_shift_s=distribution(m["reply_shift_s"] for m in ok),
                      reply_latency_shift_s=distribution(m["reply_latency_shift_s"] for m in ok),
                      restated_episodes=restated, restatement_share=restated / len(ok) if ok else None)
        if guards is not None:
            flagged = [sid for sid in sids if guards[sid]["initial_content_restatements"]]
            rounds = Counter(guards[sid]["guard_rounds"] for sid in flagged if sid in accepted)
            redrawn_ok = sum(rounds.values())
            rejected = len(flagged) - redrawn_ok
            # Share denominators are the assigned episodes in this group.
            result["content_guard"] = dict(
                flagged=len(flagged), flagged_share=len(flagged) / len(sids),
                redrawn_ok=redrawn_ok, redrawn_ok_share=redrawn_ok / len(sids),
                rejected=rejected, rejected_share=rejected / len(sids),
                redrawn_ok_by_round={n: rounds[n] for n in range(1, GUARD_MAX_ROUNDS + 1)})
        return result

    report = {key: stats(sids) for key, sids in sorted(attempts.items())}
    write_rows(out / "streaming.jsonl", (accepted[sid][0] for sid in assignments if sid in accepted))
    write_rows(out / "ids_failed.jsonl", (dict(id=sid, reason=failures[sid], asr_noise=assignments[sid])
                                         for sid in assignments if sid in failures))
    guard_rows = guards or {}
    write_rows(out / "metrics.jsonl",
               (dict(id=sid, **(accepted[sid][2] if sid in accepted else {}), **guard_rows.get(sid, {}))
                for sid in assignments if sid in accepted or guards is not None))
    if save_episodes:
        write_rows(out / "episodes.jsonl", (accepted[sid][1] for sid in assignments if sid in accepted))
    write_json(out / "audit.json", report)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, default=storage() / EXPORT)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--assignments", type=Path, help="JSONL with id and asr_noise per line")
    ap.add_argument("--count", type=int, default=1000, help="Sample this many ids when no assignments are supplied")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--confusions", type=Path)
    ap.add_argument("--delay", choices=("on", "off", "balanced"), default="balanced")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--guard-content", action="store_true", help="Redraw noise that removes words the teacher repeats")
    args = ap.parse_args()
    out = output_dir("reuse", args.out)
    if args.assignments:
        assignments = {}
        for row in rows(args.assignments):
            if row["id"] in assignments:
                ap.error(f"duplicate assignment for {row['id']}")
            assignments[row["id"]] = dict(row["asr_noise"])
        if args.confusions:
            for assignment in assignments.values():
                assignment["confusions"] = str(args.confusions.resolve())
    else:
        speech = find_speech(args.export)
        assignments = sampling(speech, {"light": args.count // 2, "medium": args.count - args.count // 2},
                               args.seed, delay=args.delay != "off", confusions=args.confusions)
        if args.delay == "balanced":
            groups = defaultdict(list)
            for sid, noise in assignments.items():
                groups[noise["level"]].append(sid)
            rng = random.Random(args.seed)
            for sids in groups.values():
                for sid in rng.sample(sids, len(sids) // 2):
                    assignments[sid]["delay_s"] = 0
    write_rows(out / "assignments.jsonl", (dict(id=sid, asr_noise=assignment) for sid, assignment in assignments.items()))
    report = run(args.export, assignments, out, workers=args.workers, guard_content=args.guard_content)
    print(json.dumps(dict(out=str(out), **report["all"]), indent=2))


if __name__ == "__main__":
    main()
