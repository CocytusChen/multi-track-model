"""R1 scoring, judging and comparison. Run via scripts/retention_r1.sh."""
from rtstream import paths as rtpaths

import argparse
import gzip
import json
import math
import os
from pathlib import Path

from analysis.exp02 import p3_metrics, r1f_premature as r1f, retention_r1_judge as judge
from analysis.exp02 import retention_r1_latency as latency
from analysis.exp02.p3_retention import EMPTY_CLASSES, last_boxed, math500_specs, proportion
from analysis.exp02.retention_r1_structure import DUMP, opening_delay, opening_metrics, pre_end_metric, reply_structure, wilson
from rtstream.decode_mode import check_read, requested_mode, retention_run
from rtstream.retention_r1_specs import load_mmlu

LABELS = {"base": "base", "S": "S (P3v3S)", "W2": "W2", "BT": "BT", "A_rqb": "A_rqb",
          "A_checkin": "A_checkin", "N1c": "N1c", "B3_final": "B3_final"}
REFERENCE = {"chat": "base", "stream": "S"}
STREAM_MODELS = (*LABELS, "A_rqb_turn", "N1d160")
SUITES = ("ifeval", "math500")
CAPS = ("MATH500 uses the harness defaults. Thinking and reply content have no separate token caps "
        "(max_model_tokens=0). They share the 90 s horizon after speech at 50 steps/s with markers and waits. "
        "R1 plans leave 4,499 steps after the last scheduled arrival. No thinking cap below 4,096 applies, "
        "but 4,096 thinking tokens are not reserved. The 16,384-token context also includes the prompt and input.")


def write(path, text, *, exclusive=False):
    if exclusive:
        with path.open("x") as f:
            f.write(text)
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def mmlu_result(data):
    group = data["results"]["mmlu"]
    n = group.get("sample_len") or sum(v["effective"] for v in data["n-samples"].values())
    acc, stderr = float(group["acc,none"]), float(group["acc_stderr,none"])
    return dict(proportion(round(n * acc), n), acc=acc, acc_stderr=stderr)


def mmlu_samples(subjects):
    """lm-eval's native --samples selects only eval_docs, leaving dev untouched."""
    return {f"mmlu_{subject}": ids for subject, ids in subjects.items()}


def rescore_samples(directory, subjects, *, result_path=None):
    """Read one lm-eval run, rejecting duplicate, absent or wrongly filtered examples."""
    hits = n = 0
    residual = 0
    for task, ids in mmlu_samples(subjects).items():
        if result_path:
            suffix = result_path.stem.removeprefix("results_")
            paths = [result_path.parent / f"samples_{task}_{suffix}.jsonl"]
        else:
            paths = list(directory.glob(f"*/samples_{task}_*.jsonl"))
        if len(paths) != 1:
            raise ValueError(f"Expected one sample file for {task}, found {len(paths)}")
        wanted = set(ids)
        seen = set()
        correct = 0
        with paths[0].open() as f:
            for row in map(json.loads, f):
                i = row["doc_id"]
                if i in seen or row["acc"] not in (0, 1):
                    raise ValueError(f"Duplicate or invalid sample {task}/{i}")
                seen.add(i)
                if i in wanted:
                    correct += int(row["acc"])
        if not wanted <= seen or (result_path and seen != wanted):
            raise ValueError(f"Wrong MMLU sample IDs for {task}")
        n += len(ids)
        hits += correct
        residual += correct * (1 - correct / len(ids))
    # lm-eval's pooled_sample_stderr for binary scores across the leaf subjects.
    stderr = math.sqrt(residual / (n - len(subjects)) / n) if n > len(subjects) else None
    return dict(proportion(hits, n), acc=hits / n, acc_stderr=stderr)


def score_mmlu(chat, spec, *, full_run):
    directory = chat / "mmlu"
    path = None if full_run else max(directory.glob("*/results_*.json"), key=lambda p: p.stat().st_mtime_ns)
    result = rescore_samples(directory, spec["subjects"], result_path=path)
    if path:
        logged = mmlu_result(json.loads(path.read_text()))
        if (logged["n"], logged["count"]) != (result["n"], result["count"]):
            raise ValueError("MMLU samples disagree with lm-eval group result")
        result = logged
    result["subset_sha256"] = spec["sha256"]
    write(chat / "mmlu_subset.json", json.dumps(result, indent=2) + "\n")
    print(result)


def judge_math(storage, run, mode):
    dest = run / "judge"
    if mode == "stream" and any(dest.glob("stream_math500.*")):
        raise FileExistsError(f"Refusing to overwrite streaming judge results in {dest}")
    rows, summary = judge.evaluate(judge.read_items(storage, run, mode))
    dest.mkdir(exist_ok=True)
    write(dest / f"{mode}_math500.jsonl", "".join(json.dumps(row) + "\n" for row in rows), exclusive=mode == "stream")
    write(dest / f"{mode}_math500.json", json.dumps(summary, indent=2) + "\n", exclusive=mode == "stream")
    print(summary)


def judge_chat16k(out):
    dest = out / "chat16k"
    specs = math500_specs(out / latency.SPEC)
    items = latency.cuts(out, specs)
    check = latency.agreement(out, specs, items)
    rows, unique = latency.judge_cuts(items)
    summary = dict(unique_inputs=unique, cuts=latency.cut_metrics(rows), agreement_4096=check)
    write(dest / "judge_math500.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    write(dest / "judge_math500.json", json.dumps(summary, indent=2) + "\n")
    print(summary)


def judge_validation(out, command, output=None):
    path = (output or out) / "judge_validation/sample.jsonl"
    if command == "judge-sample":
        source = out / "S/judge/stream_math500.jsonl"
        with source.open() as f:
            sample = judge.validation_sample(list(map(json.loads, f)))
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            saved = [dict(json.loads(line), human_verdict=None) for line in path.read_text().splitlines()]
            if saved != sample:
                raise ValueError(f"Existing validation sample differs, preserving {path}")
        else:
            write(path, "".join(json.dumps(row) + "\n" for row in sample))
        print(path)
    else:
        with path.open() as f:
            result = judge.agreement(list(map(json.loads, f)))
        text = json.dumps(result, indent=2)
        write(path.with_name("agreement.json"), text + "\n")
        print(text)


def stream_metrics(rows, tok, suite):
    if suite == "math500":
        from analysis.interaction.rescore_last import math_ok
    reply_id = tok.convert_tokens_to_ids("<|rt_r|>")
    delays = []
    hits = n = 0
    for row in rows:
        if row["spec"]["set"] != suite:
            raise ValueError(f"Unexpected spec in {suite} dump")
        n += 1
        delay = opening_delay(row, reply_id)
        if delay is None:
            continue
        delays.append(delay)
        p3_metrics.derive_kinds(row, tok)
        reply = " ".join(seg[2] for seg in p3_metrics.reply_segments(row, tok))
        if suite == "ifeval":
            hits += p3_metrics.ifeval_strict(row, tok, reply)
        else:
            hits += bool(math_ok(last_boxed(reply), row["spec"]["gold"]))
    result = opening_metrics(delays, n)
    result["strict" if suite == "ifeval" else "acc"] = proportion(hits, n)
    return result


def stream_score(storage, dest, suite):
    if (dest / "score.json").exists():
        raise FileExistsError(f"Refusing to overwrite {dest / 'score.json'}")
    from transformers import AutoTokenizer
    if suite == "ifeval":
        from langdetect import DetectorFactory
        DetectorFactory.seed = 0
    tok = AutoTokenizer.from_pretrained(storage / "runs/rt_base_markers")
    with gzip.open(dest / "dump/tsample_c0_r1.0_seed0.jsonl.gz", "rt") as f:
        result = stream_metrics(map(json.loads, f), tok, suite)
    if result["empty"]["n"] != {"ifeval": 541, "math500": 200}[suite]:
        raise ValueError(f"Incomplete {suite} dump")
    write(dest / "score.json", json.dumps(result, indent=2) + "\n", exclusive=True)
    print(suite, result)


def collect(run):
    result = {"chat": {}, "stream": {}}
    chat = run / "chat"
    if (path := chat / "mmlu_subset.json").is_file():
        result["chat"]["mmlu"] = {"acc": json.loads(path.read_text())}
    if run.name == "S" and (path := chat / "mmlu.json").is_file():
        result["chat"]["mmlu_full"] = {"acc": json.loads(path.read_text())}
    path = chat / f"{run.name}.score.json"
    if path.is_file() and (chat / "score.DONE").is_file():
        result["chat"].update(json.loads(path.read_text())["chat_mode_artefacts"])
    for suite in SUITES:
        if suite in result["chat"]:
            scores = result["chat"][suite]
            scores["think_unclosed"] = proportion(scores["empty_classes"]["think_unclosed"], scores["empty"]["n"])
        dest = run / "stream" / suite
        path = dest / "score.json"
        if path.is_file() and (dest / "DONE").is_file() and path.stat().st_mtime_ns >= (dest / "DONE").stat().st_mtime_ns:
            scores = {}
            for key, value in json.loads(path.read_text()).items():
                if key in ("pre_end", "premature"):
                    scores.update(pre_end=value, premature=value)
                else:
                    scores[key] = value
            result["stream"][suite] = scores
            if suite == "math500":
                scores["boxed_acc"] = scores.pop("acc")
    for mode in REFERENCE:
        path = run / f"judge/{mode}_math500.json"
        if path.is_file() and path.with_suffix(".DONE").is_file():
            summary = json.loads(path.read_text())
            scores = result[mode].setdefault("math500", {})
            scores["judge_acc" if mode == "chat" else "acc"] = summary["acc"]
            scores["judge_parse_failures"] = summary["parse_failures"]
            scores["judge_no_answer"] = summary["no_answer"]
            if mode == "chat":
                scores["judge_acc_artefact_free"] = summary["acc_artefact_free"]
    result["status"] = {mode: "scored" if result[mode] else "not run" for mode in REFERENCE}
    return result


def comparison(models):
    for model in models.values():
        for mode, ref in REFERENCE.items():
            for suite, metrics in model[mode].items():
                baseline = models[ref][mode].get(suite, {})
                for key, value in metrics.items():
                    if not isinstance(value, dict) or "pct" not in value:
                        continue
                    value["wilson95_pct"] = wilson(value["count"], value["n"])
                    other = baseline.get(key, {}).get("pct")
                    value["delta_pp"] = value["pct"] - other if None not in (other, value["pct"]) else None


def cell(value):
    if value is None:
        return "not run"
    if not value["n"]:
        return "undefined"
    lo, hi = value["wilson95_pct"]
    delta = value["delta_pp"]
    change = f"{delta:+.2f}" if delta is not None else "n/a"
    return f"{value['pct']:.2f} [{lo:.2f}, {hi:.2f}] Δ {change}"


def metrics():
    yield "chat", "mmlu", "acc", "MMLU subset accuracy*"
    yield "chat", "mmlu_full", "acc", "MMLU full accuracy (S only)"
    yield "chat", "ifeval", "prompt_level_strict_acc", "IFEval strict"
    yield "chat", "ifeval", "prompt_level_loose_acc", "IFEval loose"
    yield "chat", "ifeval", "empty", "IFEval empty"
    yield "chat", "ifeval", "prompt_level_strict_acc_artefact_free", "IFEval strict excluding empties"
    yield "chat", "ifeval", "prompt_level_loose_acc_artefact_free", "IFEval loose excluding empties"
    yield "chat", "math500", "acc", "MATH500 boxed accuracy"
    yield "chat", "math500", "judge_acc", "MATH500 judge accuracy"
    yield "chat", "math500", "empty", "MATH500 empty"
    yield "chat", "math500", "acc_artefact_free", "MATH500 boxed accuracy excluding empties"
    yield "chat", "math500", "judge_acc_artefact_free", "MATH500 judge accuracy excluding empties"
    for suite, name, key in (("ifeval", "IFEval", "strict"), ("math500", "MATH500", "acc")):
        yield "stream", suite, key, f"{name} " + ("strict" if key == "strict" else "judge accuracy")
        yield "stream", suite, "empty", f"{name} empty"
        yield "stream", suite, "pre_end", f"{name} pre-end openings"
        if suite == "ifeval":
            yield "stream", suite, "timing_defects", "IFEval timing defects (B + C)"
        for seconds in (1, 2, 5):
            yield "stream", suite, f"within_{seconds}s", f"{name} opened within {seconds} s"


def verbosity_note(delta):
    if delta is None:
        return "base comparison unavailable"
    if abs(delta) <= 10 or math.isclose(abs(delta), 10, abs_tol=1e-12, rel_tol=0):
        return "shared cap artefact"
    return f"verbosity difference vs base: {delta:+.2f} points"


def table(out, output=None):
    output = output or out
    labels = {k: v for k, v in LABELS.items() if k not in ("N1c", "B3_final") or (out / k).is_dir()}
    if (out / "N1d160" / DUMP).is_file():
        labels["N1d160"] = "N1d160"
    classified = r1f.load_classification(out, output)["models"]
    for key in classified:
        labels.setdefault(key, key)
    models = {key: collect(out / key) for key in labels}
    for key, result in classified.items():
        scores = models[key]["stream"].setdefault("ifeval", {})
        pre_end = pre_end_metric(result) or pre_end_metric(scores)
        defects = result["short_or_mid"]
        if pre_end is not None:
            if scores.get("pre_end", pre_end) != pre_end or defects["n"] != pre_end["n"]:
                raise ValueError(f"{key} R1f opening counts disagree with the stream score")
            scores.update(pre_end=pre_end, premature=pre_end)
        scores["timing_defects"] = defects
        models[key]["status"]["stream"] = "scored"
    if (out / "specs/mmlu_subset.json").is_file():
        spec = load_mmlu(out / "specs")
        for key, model in models.items():
            score = model["chat"].get("mmlu", {}).get("acc")
            if score and (score.get("subset_sha256") != spec["sha256"] or score["n"] != spec["n"]):
                raise ValueError(f"{key} MMLU score uses a different subset")
    comparison(models)
    report = dict(labels=labels, references=REFERENCE, models=models, streaming_caps=CAPS,
                  streaming_ifeval="strict only",
                  timing="Opening delay is the first model [r] time minus input_end in seconds. "
                         "The median includes pre-end openings as negative delays. "
                         "Within-window rates count first openings from zero through the stated delay, inclusive, "
                         "among episodes with a reply. JSON keys ending in *_all use all episodes.")
    lines = ["# R1 capability retention", "",
             "Cells show percentages with 95% Wilson intervals and Δ in percentage points. "
             "Chat uses base as reference. Streaming uses S (P3v3S). Base cannot run the RT format. "
             "R1f defines the IFEval timing classes.[^timing]", "",
             "| Protocol and metric | " + " | ".join(labels.values()) + " |", "|---|" + "---|" * len(models)]
    for mode, suite, key, label in metrics():
        values = [cell(model[mode].get(suite, {}).get(key)) for model in models.values()]
        lines.append(f"| {mode.title()} · {label} | " + " | ".join(values) + " |")
    lines += ["", "\\* MMLU uses 2,809 of 14,042 test questions across 57 subjects, sampled once at 20% "
              "per subject with rounding. All five dev examples are unchanged. S also has a full-run reference.", "",
              "[^timing]: The timing defect row counts pre-end openings less than 0.5 s after a sentence-final delivery (B) "
              "or mid-sentence (C), as a share of all prompts. This row applies only to IFEval "
              "because R1 has no sentence structure model for MATH500.", "",
              "## Chat-mode artefacts", "",
              "The chat template closes the user turn. RT has no end-of-input token and no suffix is added. "
              "A missing think close, a blank answer after it or RT markers alone can leave no scorable text "
              "when an RT model runs in chat mode. These items count as failures in all-item accuracy. "
              "Artefact-free accuracy excludes them and is undefined when all answers are empty.", "",
              "Think-unclosed shares use all chat items at the 4,096-token cap. An absolute gap from base "
              "of at most 10 percentage points is a shared cap artefact. Larger gaps show the signed "
              "verbosity difference vs base.", "",
              "| Model | IFEval think-unclosed | IFEval note | MATH500 think-unclosed | MATH500 note |",
              "|---|---|---|---|---|"]
    for model, data in models.items():
        cells = [labels[model]]
        for suite in SUITES:
            share = data["chat"].get(suite, {}).get("think_unclosed")
            if share:
                share["note"] = "reference" if model == "base" else verbosity_note(share["delta_pp"])
            cells.extend([cell(share), share["note"] if share else "not run"])
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    timing = []
    for model, data in models.items():
        name = labels[model]
        if "mmlu" in data["chat"]:
            stderr = data["chat"]["mmlu"]["acc"]["acc_stderr"]
            lines.append(f"- {name} MMLU subset acc_stderr {stderr:.6f} (fraction)")
        for suite in SUITES:
            if "empty_classes" in data["chat"].get(suite, {}):
                counts = data["chat"][suite]["empty_classes"]
                lines.append(f"- {name} {suite} — " + ", ".join(f"{k} {counts[k]}" for k in EMPTY_CLASSES))
            if "median_opening_delay_s" in data["stream"].get(suite, {}):
                median = data["stream"][suite]["median_opening_delay_s"]
                text = f"{median:.3f} s" if median is not None else "undefined"
                timing.append(f"- {name} {suite} median opening delay {text}")
    lines += ["", "## MATH500 judge", "",
              "Qwen3-8B scores the last streaming reply and cross-checks available chat runs against boxed scores. "
              "Missing answers and parse failures count as misses in all-item accuracy. "
              "The judge skips empty replies, including unclosed chat thoughts.", ""]
    for model, data in models.items():
        for mode in REFERENCE:
            scores = data[mode].get("math500", {})
            if "judge_parse_failures" in scores:
                lines.append(f"- {labels[model]} {mode} — parse failures {scores['judge_parse_failures']}, "
                             f"missing answers {scores['judge_no_answer']}")
    lines += ["", "## Streaming", "", "IFEval is strict only because smodel.sb_general.check has no loose variant. "
              "Empty means no reply opened. Pre-end openings count prompts where the first opening preceded input_end. "
              + report["timing"], "", *timing, "", CAPS, ""]
    manifest = out / "specs/specs_manifest.json"
    if manifest.exists():
        spec = json.loads(manifest.read_text())
        report["specs"] = spec
        levels = ", ".join(f"level {k} {n}" for k, n in spec["math500_by_level"].items())
        lines += [f"Speech, mid, ontime. All 541 IFEval items and 200 MATH500 items ({levels}).", ""]
    if (path := out / "latency_accuracy.json").is_file():
        data = json.loads(path.read_text())
        lines.append(latency.markdown(data))
        # Keep the dense curves in the standalone file.
        del data["grid_s"]
        for model in data["models"].values():
            del model["curve"]
        report["latency_accuracy"] = data
    notes = Path(__file__).resolve().parents[2] / "docs/report.md"
    if notes.exists():
        lines.append(notes.read_text())
    output.mkdir(parents=True, exist_ok=True)
    write(output / "report.json", json.dumps(report, indent=2) + "\n")
    write(output / "report.md", "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("table").add_argument("model", nargs="?", choices=["B3_final"])
    for command in ("latency-accuracy", "reply-structure", "anchoring"):
        commands.add_parser(command)
    for command in ("judge-sample", "judge-agreement"):
        commands.add_parser(command).add_argument("model", nargs="?", choices=["N1d160"])
    for command in ("judge-candidates", "judge-corrected"):
        commands.add_parser(command).add_argument("model", choices=["N1d160", "BT"])
    commands.add_parser("judge").add_argument("model", choices=[m for m in STREAM_MODELS if m != "base"])
    commands.add_parser("judge-chat").add_argument("model", choices=["S", "base", "N1c", "B3_final"])
    commands.add_parser("judge-chat16k").add_argument("model", choices=["base"])
    commands.add_parser("mmlu").add_argument("model", choices=LABELS)
    commands.add_parser("mmlu-samples")
    commands.add_parser("mmlu-rescore").add_argument("model", choices=["S"])
    stream = commands.add_parser("stream-score")
    stream.add_argument("model", choices=STREAM_MODELS)
    stream.add_argument("suite", choices=SUITES)
    args = parser.parse_args()
    if requested_mode() == "exact_r" and args.command not in ("stream-score", "judge"):
        parser.error(f"R1 {args.command} is legacy-only")
    storage = Path(rtpaths.root())
    out = storage / "runs/retention/r1"
    output = Path(os.environ.get("R1_OUTPUT_ROOT", out))
    if args.command == "table":
        if args.model is None:
            table(out, output)
        else:
            from analysis.exp02.retention_r1_b3 import RELEASE_MODELS, release_markdown

            models = {key: collect(out / key) for key in RELEASE_MODELS}
            markdown = release_markdown(storage, out, models)
            output.mkdir(parents=True, exist_ok=True)
            write(output / "r1_b3final.md", markdown)
    elif args.command == "judge-chat16k":
        judge_chat16k(out)
    elif args.command == "latency-accuracy":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(storage / "runs/rt_base_markers", local_files_only=True)
        data = latency.latency_accuracy(out, tok)
        md = latency.markdown(data)
        write(out / "latency_accuracy.json", json.dumps(data, indent=2) + "\n")
        write(out / "latency_accuracy.md", md)
        print(md)
    elif args.command in ("reply-structure", "anchoring"):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(storage / "runs/rt_base_markers", local_files_only=True)
        export = storage / "runs/timing/b30/export_bt4/arm_S"
        if args.command == "anchoring":
            from analysis.exp02.retention_r1_anchoring import anchoring
            data, md = anchoring(export, out, tok, output)
        else:
            data, md = reply_structure(export, out, tok)
        name = args.command.replace("-", "_")
        dest = (output if args.command == "anchoring" else out) / name
        dest.mkdir(exist_ok=True)
        write(dest / f"{name}.json", json.dumps(data, indent=2) + "\n")
        write(dest / f"{name}.md", md)
        print(md)
    elif args.command in ("judge", "stream-score"):
        run = retention_run(out / args.model)
        check_read(run / "stream", retention=True)
        if args.command == "judge":
            judge_math(storage, run, "stream")
        else:
            stream_score(storage, run / "stream" / args.suite, args.suite)
    elif args.command == "judge-chat":
        judge_math(storage, out / args.model, "chat")
    elif args.command in ("judge-sample", "judge-agreement", "judge-candidates", "judge-corrected"):
        if args.model is None:
            judge_validation(out, args.command, output)
        else:
            from analysis.exp02.retention_r1_validation import validate
            validate(storage, out / args.model, output / f"judge_validation_{args.model}", args.command)
    else:
        spec = load_mmlu(out / "specs")
        if args.command == "mmlu-samples":
            print(json.dumps(mmlu_samples(spec["subjects"])))
        else:
            score_mmlu(out / args.model / "chat", spec, full_run=args.command == "mmlu-rescore")


if __name__ == "__main__":
    main()
