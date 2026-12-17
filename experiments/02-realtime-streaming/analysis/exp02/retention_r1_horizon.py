"""One exact N1d160 stream, three clock prefixes. See horizon270_preregistration.md."""
from rtstream import paths as rtpaths

from bisect import bisect_left
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from analysis.exp02 import r1_stops_thinking as stops
from analysis.exp02 import retention_r1_judge as judge
from analysis.exp02 import retention_r1_structure as structure
from analysis.exp02.p3_metrics import R
from analysis.exp02.p3_retention import proportion
from analysis.exp02.retention_r1_anchoring import decode
from analysis.exp02.retention_r1_latency import SPEC

CUTS = (90, 180, 270)
SEED = "r1/h270"
DRAWS = 10_000
DERIVED = "specs_r1_math500.jsonl"
SUMMARY = "stream/math500/summary.json"
VERDICTS = "judge/stream_math500.jsonl"
STAGES = {
    "stream": ("stream/math500/DONE", [DERIVED, "stream/decode_mode", SUMMARY, structure.DUMP]),
    "judge": ("judge/stream_math500.DONE", [VERDICTS, "judge/stream_math500.json"]),
    "horizon-report": ("horizon_report.DONE", ["horizon_report.json", "horizon_report.md",
                                               "reader_sample.jsonl", "reader_key.jsonl"]),
}


def derive(source):
    """Preserve even the original escaping and spacing. P2 defaults to 90 s."""
    lines = source.splitlines(keepends=True)
    specs = list(map(json.loads, lines))
    if (len(specs) != 200 or len({s["id"] for s in specs}) != 200 or
            any(s["set"] != "math500" or "horizon_s" in s for s in specs) or
            any(not line.endswith(b"}\n") for line in lines)):
        raise ValueError("Expected the 200 original R1 MATH500 specs")
    return b"".join(line[:-2] + b', "horizon_s": 270}\n' for line in lines)


def limit(seconds):
    # Floor the render time, ceil the last arrival. All 200 have fractional arrivals.
    return int(seconds * R) - 1


def prefix(row, seconds):
    # clock_at is the step before the token advances the machine.
    stop = row["input_end"] + limit(seconds)
    n = bisect_left(row["clock_at"], stop)
    return dict(row, clock=min(stop, row["clock"]),
                **{k: row[k][:n] for k in ("ids", "roles", "clock_at")})


def reply(row, parser, tok):
    _, replies, _ = parser.split(row["ids"], row["roles"])
    return next(filter(None, (decode(tok, span) for span in reversed(replies))), "")


def windows(row, parser, tok):
    ids, roles = row["ids"], row["roles"]
    before, _, spans = parser.split(ids, roles, indices=True)
    content = [i for i, t in enumerate(ids) if roles[i] == "model" and t not in parser.markers]
    spans.insert(0, content[:before])
    result = {}
    for a, b in ((60, 90), (90, 180)):
        start, stop = (row["input_end"] + limit(s) for s in (a, b))
        parts = (decode(tok, [ids[i] for i in span if start <= row["clock_at"][i] < stop]) for span in spans)
        result[f"window_{a}_{b}"] = "\n".join(filter(None, parts))[-1500:]
    return result


def episodes(run):
    with (run / DERIVED).open() as f, gzip.open(run / structure.DUMP, "rt") as dump:
        for spec, row in zip(map(json.loads, f), map(json.loads, dump), strict=True):
            clocks = row["clock_at"]
            if (row["spec"] != spec or not row["done"] or not row["rule_log"].get("exact_r")
                    or row["input_end"] != row["arrivals"][-1][0]
                    or not 0 <= row["clock"] - row["input_end"] <= limit(270)
                    or len(clocks) != len(row["ids"]) or len(clocks) != len(row["roles"])
                    or clocks != sorted(clocks) or clocks[-1] > row["clock"]):
                raise ValueError(f"Invalid exact stream for {spec['id']}")
            yield row


def evaluate(rows, parser, tok):
    # Give evaluate unique internal IDs even when one item changes its answer.
    cache, index = {}, []
    for row in rows:
        spec = row["spec"]
        for seconds in CUTS:
            text = reply(prefix(row, seconds), parser, tok)
            key = spec["id"], text
            if key not in cache:
                cache[key] = dict(id=len(cache), problem=spec["text"], gold=spec["gold"], reply=text,
                                  no_answer=None if text else "empty_reply")
            index.append((spec["id"], seconds, cache[key]["id"]))
    scored, summary = judge.evaluate(list(cache.values()), max_model_len=24576)
    return [dict(scored[i], id=sid, cutoff_s=s) for sid, s, i in index], summary


def decision(delta):
    if delta < 5:
        return f"Δ = {delta:+.1f} points < 5. Target loops and restarts. Do not extend the RL rollout horizon."
    return (f"Δ = {delta:+.1f} points ≥ 5. A longer RL rollout horizon is justified. "
            "Keep monitoring loops and restarts.")


def paired(diffs):
    rng = random.Random(SEED)
    n = len(diffs)
    samples = sorted(sum(rng.choices(diffs, k=n)) * 100 / n for _ in range(DRAWS))
    return dict(delta_pp=sum(diffs) * 100 / n, bootstrap95_pp=[samples[DRAWS // 40 - 1], samples[39 * DRAWS // 40 - 1]])


def analyze(rows, scored, parser, tok):
    results = {s: [] for s in CUTS}
    readers, keys = [], {}
    scores = iter(scored)
    for row in rows:
        sid = row["spec"]["id"]
        keys[sid] = dict(id=sid, verdicts={}, end_classes={})
        for s in CUTS:
            cut = prefix(row, s)
            info, reader = stops.episode(cut, parser, tok, limit=limit(s), include_gold=False)
            score = next(scores, None)
            text = next(reversed(reader["replies"]), "")
            if (not score or (score["id"], score["cutoff_s"], score["reply"]) != (sid, s, text)
                    or score["judge_verdict"] not in ((*judge.VERDICTS, "PARSE_FAILURE") if text else ("NO_ANSWER",))):
                raise ValueError(f"Missing, mismatched or invalid verdict for {sid} at {s}")
            last = info["last_content_step"]
            active = last is not None and last >= info["limit_step"] - 2
            results[s].append(dict(correct=score["judge_verdict"] == "CORRECT", active=active,
                                   loop=active and info["terminal_loop"], heavy=info["heavy_replies"],
                                   parse_failure=score["judge_verdict"] == "PARSE_FAILURE"))
            keys[sid]["verdicts"][s] = score["judge_verdict"]
            keys[sid]["end_classes"][s] = info["end_class"]
        if results[90][-1]["active"]:
            reader.pop("thinking_tail")
            readers.append(dict(reader, **windows(row, parser, tok)))
    if next(scores, None) is not None:
        raise ValueError("Extra verdicts")
    readers.sort(key=lambda r: r["id"])
    sample = readers[::max(1, len(readers) // 20)][:20]
    metrics, differences = {}, {}
    for s, items in results.items():
        n = len(items)
        correct, active, loop, heavy = (sum(x[k] for x in items) for k in ("correct", "active", "loop", "heavy"))
        metrics[s] = dict(accuracy=dict(proportion(correct, n), wilson95=structure.wilson(correct, n)),
                          active=proportion(active, n), tail_loop_active=proportion(loop, active),
                          heavy_repetition=proportion(heavy, n), parse_failures=sum(x["parse_failure"] for x in items))
        if s != 90:
            differences[f"{s}-90"] = paired([x["correct"] - y["correct"]
                                              for x, y in zip(items, results[90], strict=True)])
    context = dict(archived_top20=proportion(129, 200), exact_minus_archive_pp=metrics[90]["accuracy"]["pct"] - 64.5)
    report = dict(cutoffs=metrics, paired=differences, bootstrap_seed=SEED, resamples=DRAWS, context=context,
                  decision=decision(differences["270-90"]["delta_pp"]))
    return report, sample, [keys[r["id"]] for r in sample]


def markdown(report):
    def rate(m):
        return f"{m['count']}/{m['n']} ({m['pct']:.1f}%)" if m["n"] else "0/0 (undefined)"

    lines = ["# N1d160 exact [r] MATH500", "",
             "| Seconds | Accuracy | Wilson 95% | Active | Tail loop among active | Heavy repetition |",
             "|---:|---:|---:|---:|---:|---:|"]
    for s, m in report["cutoffs"].items():
        lo, hi = m["accuracy"]["wilson95"]
        lines.append(f"| {s} | {rate(m['accuracy'])} | {lo:.1f}–{hi:.1f}% | {rate(m['active'])} | "
                     f"{rate(m['tail_loop_active'])} | {rate(m['heavy_repetition'])} |")
    lines += ["", "Judge parse failures count as incorrect. Counts by cutoff are " +
              ", ".join(f"{m['parse_failures']} at {s} s" for s, m in report["cutoffs"].items()) + "."]
    lines += ["", f"Paired bootstrap with {DRAWS:,} resamples and seed `{SEED}`", ""]
    for pair, d in report["paired"].items():
        lo, hi = d["bootstrap95_pp"]
        lines.append(f"- {pair} s gave {d['delta_pp']:+.1f} points (95% CI [{lo:+.1f}, {hi:+.1f}]).")
    lines += ["", f"At 90 s, exact [r] was {report['context']['exact_minus_archive_pp']:+.1f} points "
              "from archived top-20 (129/200). This comparison is descriptive.", "", report["decision"]]
    return "\n".join(lines) + "\n"


def write(path, text):
    with path.open("x") as f:
        f.write(text)


def json_text(data):
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def json_lines(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def receipt(run, stage, model):
    _, files = STAGES[stage]
    hashes = {name: digest((run / name).read_bytes()) for name in files}
    if stage != "stream":
        previous = "stream" if stage == "judge" else "judge"
        marker = STAGES[previous][0]
        hashes[marker] = digest((run / marker).read_bytes())
        hashes["judge_code"] = digest(Path(judge.__file__).read_bytes())
        hashes["horizon_code"] = digest(Path(__file__).read_bytes())
    return dict(model=str(model), decode="exact_r", horizon_s=270, seed=0, sha256=hashes)


def completed(run, derived, model):
    """Only accept a contiguous sequence of complete stages, including directories."""
    expected, done = set(), []
    for stage, (marker, files) in STAGES.items():
        if not (run / marker).is_file():
            break
        for name in [marker, *files]:
            path = run / name
            expected.add(path)
            while path.parent != run:
                path = path.parent
                expected.add(path)
        done.append(stage)
    actual = set(run.rglob("*"))
    if not done or actual != expected or any(p.is_symlink() for p in actual):
        raise ValueError(f"Partial or unexpected destination at {run}")
    if (run / DERIVED).read_bytes() != derived or (run / "stream/decode_mode").read_text() != "exact_r\n":
        raise ValueError("Mismatched horizon or decode mode")
    for stage in done:
        marker, _ = STAGES[stage]
        if json.loads((run / marker).read_text()) != receipt(run, stage, model):
            raise ValueError(f"Mismatched {stage} receipt")
    return done


def execute(phase, storage, model):
    root = storage / "runs/retention/r1"
    run = root / "N1d160/exact_h270"
    source = (root / SPEC).read_bytes()
    manifest = json.loads((root / "specs/specs_manifest.json").read_text())
    if digest(source) != manifest["sha256"][DERIVED]:
        raise ValueError("Changed source specs")
    derived = derive(source)
    if run.is_symlink() or run.parent.is_symlink():
        raise ValueError("Linked horizon destination")
    fresh = not run.exists()
    if fresh and phase == "stream":
        run.mkdir(parents=True)
    lock = os.open(run, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = [] if fresh else completed(run, derived, model)
        if phase in done:
            if phase == "horizon-report":
                print(json.loads((run / "horizon_report.json").read_text())["decision"])
            return
        if phase != list(STAGES)[len(done)]:
            raise ValueError(f"Missing earlier stage for {phase}")
        if phase == "stream":
            (run / "stream/math500/dump").mkdir(parents=True)
            write(run / "stream/decode_mode", "exact_r\n")
            with (run / DERIVED).open("xb") as f:
                f.write(derived)
            subprocess.run([sys.executable, "-m", "rtstream.eval.threshold_eval", "--model", str(model),
                            "--specs", str(run / DERIVED), "--rule", "tsample", "--rule_seed", "0",
                            "--seed", "0", "--taus", "1.0", "--gpu_mem", "0.5", "--rule_max_model_len",
                            "24576", "--out", str(run / SUMMARY), "--dump", str((run / structure.DUMP).parent)],
                           check=True)
            summary = json.loads((run / SUMMARY).read_text())
            if (summary["model"] != str(model) or summary["seed"] != 0
                    or summary["runs"]["tsample_c0_r1.0_seed0"]["gsm8k"]["n"] != 200):
                raise ValueError("Invalid stream summary")
            for _ in episodes(run):
                pass
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(storage / "runs/rt_base_markers", local_files_only=True)
            parser = structure.Segments(tok)
            if phase == "judge":
                (run / "judge").mkdir()
                scores, summary = evaluate(episodes(run), parser, tok)
                write(run / VERDICTS, json_lines(scores))
                write(run / "judge/stream_math500.json", json_text(dict(unique_inputs=summary, rows=len(scores))))
            else:
                with (run / VERDICTS).open() as f:
                    report, sample, key = analyze(episodes(run), map(json.loads, f), parser, tok)
                write(run / "reader_sample.jsonl", json_lines(sample))
                write(run / "reader_key.jsonl", json_lines(key))
                write(run / "horizon_report.json", json_text(report))
                write(run / "horizon_report.md", markdown(report))
                print(report["decision"])
        write(run / STAGES[phase][0], json_text(receipt(run, phase, model)))
    finally:
        os.close(lock)


if __name__ == "__main__":
    action, checkpoint = sys.argv[1:]
    storage = Path(rtpaths.root())
    if (os.getenv("RT_EXACT_R") != "1" or os.getenv("R1_HORIZON_S") != "270"
            or Path(checkpoint) != storage / "runs/timing/b38/N1d160/final" or action not in STAGES):
        sys.exit("Expected exact N1d160 at 270 s")
    try:
        execute(action, storage, checkpoint)
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Refusing {action}: {exc}")
