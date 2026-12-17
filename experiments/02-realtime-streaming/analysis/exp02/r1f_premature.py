"""Diagnose first [r] on frozen R1 IFEval speech. Run via scripts/retention_r1.sh premature."""
from rtstream import paths as rtpaths

from bisect import bisect_right
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import string

from analysis.exp02 import p3_metrics
from analysis.exp02.p3_retention import proportion
from analysis.exp02.retention_r1_structure import accuracy, opening_metrics, opening_step, pre_end_metric, relative_delay
from rtstream.arrival import sentence_final

MODELS = ("BT", "A_rqb", "N1c", "W2", "A_checkin", "S", "A_rqb_turn", "N1d160")
DUMP = "stream/ifeval/dump/tsample_c0_r1.0_seed0.jsonl.gz"
EARLY = ("A", "B", "C")
CLASSES = (*EARLY, "on_time", "empty")
ANNOTATIONS = Path(__file__).with_name("r1f_ifeval_sentences.tsv")


@dataclass
class Schedule:
    arrivals: list
    steps: list
    finals: set
    # Number of non-filler words delivered through each unit, starting with the empty prefix.
    words: list
    ends: list
    pauses: list


def schedule(spec, arrivals):
    """R1 ontime speech has one word per unit. Count a final unpunctuated tail as a sentence."""
    words, ends, pauses = [0], [], []
    for i, ((_, text, filler), a) in enumerate(zip(spec["units"], arrivals, strict=True)):
        if a[1:3] != [0, i] or not a[3] or len(text.split()) != 1:
            raise ValueError(f"Unexpected speech unit for {spec['id']} at {i}")
        words.append(words[-1] + int(not filler))
        if sentence_final(text) and i + 1 < len(arrivals):
            ends.append(words[-1])
            nxt = arrivals[i + 1]
            pauses.append(dict(unit=i, word=words[-1], step=a[0],
                               gap_s=(nxt[0] - a[0]) / p3_metrics.R,
                               to_onset_s=(nxt[4] - a[0]) / p3_metrics.R))
    return Schedule(arrivals, [a[0] for a in arrivals], {p["unit"] for p in pauses},
                    words, ends + [words[-1]], pauses)


def classify(row, plan, reply_id):
    step = opening_step(row, reply_id)
    delay = relative_delay(step, row["input_end"])
    item = dict(step=step, delay_s=delay)
    if delay is None or delay >= 0:
        return dict(item, group="empty" if delay is None else "on_time")
    # New arrivals win ties. A word with onset <= step but delivery > step is still unseen.
    k = bisect_right(plan.steps, step)
    silence = (step - plan.steps[k - 1]) / p3_metrics.R if k else None
    group = "C"
    if k - 1 in plan.finals:
        group = "A" if silence >= .5 else "B"
    return dict(item, group=group, silence_s=silence, next_word_started=plan.arrivals[k][4] <= step,
                words_left=plan.words[-1] - plan.words[k],
                sentences_left=len(plan.ends) - bisect_right(plan.ends, plan.words[k]))


def load_classification(root, output=None):
    path = (output or root) / "premature/premature.json"
    if not path.exists():
        path = root / "premature/premature.json"
    data = json.loads(path.read_text()) if path.exists() else {"models": {}}
    for model in MODELS:
        if (root / model / DUMP).exists() and model not in data["models"]:
            raise ValueError(f"Missing R1f classification for {model}. Run bash scripts/retention_r1.sh premature")
    return data


def frozen_inputs(root):
    raw = (root / "specs/specs_r1_ifeval.jsonl").read_bytes()
    digest, *lines = ANNOTATIONS.read_text().splitlines()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Instruction annotations require the frozen R1 IFEval spec")
    return list(map(json.loads, raw.splitlines())), lines


def mapped_checks(spec, line, sentences):
    """One-based inclusive TSV spans in check order, including repeated IDs."""
    sid, *labels = line.split("\t")
    if sid != spec["id"]:
        raise ValueError(f"Unexpected spec ID {sid}")
    checks = []
    for label, c in zip(labels, spec["constraints"], strict=True):
        name, span = label.split("@")
        indices = list(map(int, span.split("-")))
        first, last = indices[0], indices[-1]
        if name != c["id"] or not 1 <= first <= last <= sentences:
            raise ValueError(f"Invalid annotation {sid} {label}")
        checks.append(dict(c, first=first, last=last))
    return checks


def inputs(root, tok):
    """Replay the same seeded speech renderer as R1, including fillers and step rounding."""
    from rtstream.eval.threshold_eval import plans_for
    from rtstream.format import Ids
    from rtstream.stable_tok import StableTokenizer

    specs, lines = frozen_inputs(root)
    prepared = []
    plans = plans_for(specs, tok, Ids.of(tok), StableTokenizer(tok), prepared_specs=prepared)
    schedules, prompts = {}, {}
    for spec, rendered, plan, line in zip(specs, prepared, plans, lines, strict=True):
        sid = spec["id"]
        if sid in schedules:
            raise ValueError(f"Unexpected spec ID {sid}")
        arrivals = [[t, 0, i, len(ids), onset] for i, (t, ids, _, onset) in enumerate(plan.arrivals)]
        p = schedule(rendered, arrivals)
        plain = [w.strip() for _, w, filler in rendered["units"] if not filler]
        if plain != spec["text"].split():
            raise ValueError(f"Prompt word alignment changed for {sid}")
        checks = mapped_checks(spec, line, len(p.ends))
        schedules[sid] = p
        prompts[sid] = dict(words=p.words[-1], sentences=len(p.ends), sentence_end_words=p.ends,
                            input_end=p.steps[-1], pauses=p.pauses, checks=checks)
    return {s["id"]: s for s in specs}, schedules, prompts


def openings(path, specs, schedules, reply_id):
    seen = set()
    with gzip.open(path, "rt") as f:
        for row in map(json.loads, f):
            sid = row["spec"]["id"]
            if sid in seen or specs.get(sid) != row["spec"]:
                raise ValueError(f"Duplicate or mismatched IFEval spec {sid} in {path}")
            seen.add(sid)
            plan = schedules[sid]
            if row["arrivals"] != plan.arrivals or row["input_end"] != plan.steps[-1]:
                raise ValueError(f"Arrival schedule mismatch for {sid} in {path}")
            yield sid, row, classify(row, plan, reply_id)
    if seen != specs.keys():
        raise ValueError(f"Incomplete dump {path}")


def exposure(prompt, item):
    """Conservative sentence-level attribution. A split sentence cannot establish a late check."""
    delivered = prompt["words"] - item["words_left"]
    ends = [0] + prompt["sentence_end_words"]
    return ["after" if ends[c["first"] - 1] >= delivered else
            "before" if ends[c["last"]] <= delivered else "overlap" for c in prompt["checks"]]


def prompt_exposure(positions):
    return "after" if "after" in positions else "overlap" if "overlap" in positions else "before"


def score(row, tok, item, prompt):
    if item["group"] == "empty":
        return dict(item, correct=False, each=None)
    p3_metrics.derive_kinds(row, tok)
    reply = " ".join(seg[2] for seg in p3_metrics.reply_segments(row, tok))
    result = p3_metrics.ifeval_checks(row, tok, reply)
    item.update(correct=result["all"], each=result["each"])
    if item["group"] in EARLY:
        positions = exposure(prompt, item)
        item["positions"] = positions
        item["exposure"] = prompt_exposure(positions)
        item["failed_positions"] = (sorted({pos for pos, ok in zip(positions, item["each"], strict=True) if not ok})
                                    if item["each"] is not None else None)
    return item


def letter_variation(path, tok, items):
    """Bound strict replay variation from lm-eval substituting random ASCII letters."""
    variable = []
    with gzip.open(path, "rt") as f:
        for row in map(json.loads, f):
            spec = row["spec"]
            if spec["id"] not in ("ifeval/19/speech_mid", "ifeval/22/speech_mid"):
                continue
            check, = (c for c in spec["constraints"] if c["id"] == "keywords:letter_frequency")
            if check["kwargs"]["letter"] not in ("#", "!"):
                continue
            p3_metrics.derive_kinds(row, tok)
            reply = " ".join(seg[2] for seg in p3_metrics.reply_segments(row, tok))
            outcomes = set()
            for letter in string.ascii_lowercase:
                check["kwargs"]["letter"] = letter
                outcomes.add(p3_metrics.ifeval_checks(row, tok, reply)["all"])
            if len(outcomes) > 1:
                variable.append(spec["id"])
    fixed = sum(item["correct"] for sid, item in items.items() if sid not in variable)
    return dict(variable_ids=variable, minimum=fixed, maximum=fixed + len(variable))


def analyze(root, tok):
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    specs, schedules, prompts = inputs(root, tok)
    reply_id = tok.convert_tokens_to_ids("<|rt_r|>")
    models = {}
    for model in MODELS:
        path = root / model / DUMP
        if not path.exists():
            continue
        # lm-eval draws a substitute letter for the non-letters on prompts 19 and 22.
        random.seed(0)
        items = {sid: score(row, tok, item, prompts[sid])
                 for sid, row, item in openings(path, specs, schedules, reply_id)}
        result = summarize(items)
        ref = path.parents[1] / "score.json"
        if ref.exists():
            reference = json.loads(ref.read_text())
            reference["pre_end"] = pre_end_metric(reference)
            for key, actual in (("pre_end", result["pre_end"]), ("strict", result["strict"]),
                                ("empty", result["classes"]["empty"]["share"])):
                if any(actual[k] != reference[key][k] for k in ("count", "n")):
                    if model == "N1d160" and key == "strict" and actual["n"] == reference[key]["n"]:
                        variation = letter_variation(path, tok, items)
                        if variation["minimum"] <= reference[key]["count"] <= variation["maximum"]:
                            result["strict_replay"] = dict(variation, saved=reference[key])
                            continue
                    raise ValueError(f"{model} {key} disagrees with {ref}")
        result["score_verified"] = ref.exists() and "strict_replay" not in result
        models[model] = result
        print(model, result["pre_end"], result["strict"])
    if not models:
        raise ValueError("No streaming IFEval dumps")
    return dict(rate=p3_metrics.R, spec_sha256=ANNOTATIONS.read_text().splitlines()[0],
                pauses=pause_summary(prompts), prompts=prompts, models=models, paired=paired(models))


def quantiles(values):
    return dict(mean=statistics.mean(values) if values else None,
                **{f"p{q}": p3_metrics.q(values, q / 100) for q in (0, 10, 25, 50, 75, 90, 95, 100)})


def pause_summary(prompts):
    rows = list(prompts.values())
    n = len(rows)
    pauses = [pause for row in rows for pause in row["pauses"]]
    result = dict(n=n, sentences=quantiles([r["sentences"] for r in rows]),
                  trailing=proportion(sum(r["sentences"] > 1 for r in rows), n),
                  trailing_check=proportion(sum(any(c["first"] > 1 for c in r["checks"]) for r in rows), n),
                  internal=len(pauses))
    for key in ("gap_s", "to_onset_s"):
        result[key] = dict(quantiles([p[key] for p in pauses]),
                           **{f"ge_{t}": proportion(sum(any(p[key] >= t for p in r["pauses"]) for r in rows), n)
                              for t in (.5, .6)})
    return result


def absorption(rows):
    failures = [r for r in rows if not r["correct"]]
    late = [r for r in failures if "after" in (r["failed_positions"] or [])]
    other = [r for r in rows if "after" not in (r["failed_positions"] or [])]
    return dict(strict={k: accuracy([r for r in rows if r["exposure"] == k])
                        for k in ("after", "overlap", "before")},
                failed_after=proportion(len(late), len(failures)),
                failed_after_all=proportion(len(late), len(rows)),
                strict_with_late_failure=accuracy(late), strict_without_late_failure=accuracy(other),
                only_after=sum(r["failed_positions"] == ["after"] for r in late),
                overlap_no_after=sum("overlap" in (r["failed_positions"] or []) for r in other),
                only_before=sum(r["failed_positions"] == ["before"] for r in failures),
                blank=sum(r["failed_positions"] is None for r in failures))


def summarize(items):
    rows = list(items.values())
    delays = [r["delay_s"] for r in rows if r["delay_s"] is not None]
    pre_end = opening_metrics(delays, len(rows))["pre_end"]
    classes = {}
    for group in CLASSES:
        subset = [r for r in rows if r["group"] == group]
        n = len(subset)
        data = dict(share=proportion(n, len(rows)), strict=accuracy(subset))
        if group in EARLY:
            data.update(among_early=proportion(n, pre_end["count"]),
                        words_left=quantiles([r["words_left"] for r in subset]),
                        sentences_left=quantiles([r["sentences_left"] for r in subset]),
                        absorption=absorption(subset))
        if group == "A":
            long = [r for r in subset if r["silence_s"] >= .6]
            data.update(ge_06=proportion(len(long), n), ge_06_all=proportion(len(long), len(rows)),
                        ge_06_strict=accuracy(long),
                        next_word_started=proportion(sum(r["next_word_started"] for r in subset), n))
        classes[group] = data
    if sum(classes[k]["share"]["count"] for k in EARLY) != pre_end["count"]:
        raise ValueError("Early classes disagree with R1 opening metrics")
    defects = sum(classes[k]["share"]["count"] for k in ("B", "C"))
    return dict(pre_end=pre_end, premature=pre_end, short_or_mid=proportion(defects, len(rows)),
                strict=accuracy(rows), classes=classes, items=items)


def late_accuracy(keys, early, scored):
    """Apply the early model's late-check mask identically to both models."""
    hits = []
    for sid in keys:
        each = scored[sid]["each"]
        positions = early[sid]["positions"]
        ok = each is not None and all(hit for hit, pos in zip(each, positions, strict=True) if pos == "after")
        hits.append(dict(correct=ok))
    return accuracy(hits)


def paired(models):
    result = {}
    if "BT" not in models:
        return result
    bt = models["BT"]["items"]
    for name, model in models.items():
        if name == "BT":
            continue
        rows = model["items"]
        ids = [sid for sid, r in rows.items() if r["group"] == "A" and bt[sid]["group"] == "on_time"]
        result[name] = {}
        for label, keys in (("all", ids), ("after", [i for i in ids if rows[i]["exposure"] == "after"])):
            wins = sum(rows[i]["correct"] and not bt[i]["correct"] for i in keys)
            losses = sum(bt[i]["correct"] and not rows[i]["correct"] for i in keys)
            result[name][label] = dict(model=accuracy([rows[i] for i in keys]), bt=accuracy([bt[i] for i in keys]),
                                       wins=wins, losses=losses,
                                       delta_pp=100 * (wins - losses) / len(keys) if keys else None)
            if label == "after":
                result[name][label].update(late_model=late_accuracy(keys, rows, rows),
                                           late_bt=late_accuracy(keys, rows, bt))
    return result


def main():
    from transformers import AutoTokenizer
    from analysis.exp02.retention_r1 import write

    storage = Path(rtpaths.root())
    tok = AutoTokenizer.from_pretrained(storage / "runs/rt_base_markers", local_files_only=True)
    root = storage / "runs/retention/r1"
    result = analyze(root, tok)
    dest = Path(os.environ.get("R1_OUTPUT_ROOT", root)) / "premature"
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "premature.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    write(dest / "premature.md", markdown(result))


def share(value):
    return f"{value['count']}/{value['n']} ({value['pct']:.2f}%)" if value["n"] else "—"


def interval(value):
    if not value["n"]:
        return "—"
    lo, hi = value["wilson95_pct"]
    return f"{value['count']}/{value['n']} {value['pct']:.1f}% [{lo:.1f}, {hi:.1f}]"


def table(lines, headings, rows):
    lines.extend(["| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def markdown(data):
    models, p = data["models"], data["pauses"]
    lines = ["# R1f · What does an early IFEval opening mean?", "",
             "**Pre-end openings** count prompts where the first model `[r]` precedes the final input delivery. "
             "Timing defects (B + C) include short waits and mid-sentence openings.", ""]
    for name in ("A_rqb", "N1c"):
        if name not in data["paired"]:
            continue
        model, pair = models[name], data["paired"][name]["all"]
        if not pair["model"]["n"]:
            continue
        a = model["classes"]["A"]
        later = data["paired"][name]["after"]
        lines.append(f"- **{name}** met the sentence-final 0.5 s rule on {share(a['among_early'])} early openings. "
                     f"Short waits or mid-sentence openings accounted for {share(model['short_or_mid'])} of all prompts. "
                     f"On {pair['model']['n']} prompts where {name} met the rule and BT waited, {name} passed {pair['model']['count']} "
                     f"and BT passed {pair['bt']['count']} ({pair['delta_pp']:+.1f} percentage points). "
                     f"On the {later['model']['n']} pairs with later instructions, {name} passed all later checks "
                     f"{later['late_model']['count']} times and BT did so {later['late_bt']['count']} times.")
    lines.extend(["", "These are matched prompts across different models. They cannot isolate the effect of making "
                  "the same model wait. Passing after an early marker can also reflect stopping and restarting "
                  "a reply under R1’s final-reply scoring rule.", "",
                  "## How often was there a pause?", "",
                  f"Of {p['n']} prompts, {share(p['trailing'])} had text after sentence one and "
                  f"{share(p['trailing_check'])} had at least one scored instruction wholly in later sentences. "
                  "Some continuations are examples, source passages or more of the request.", "",
                  f"Quantiles use the lower order statistic. Gaps pool {p['internal']:,} internal sentence ends. "
                  "Threshold shares count prompts with at least one qualifying gap.", ""])
    rows = []
    for key, label in (("sentences", "Sentences per prompt"), ("gap_s", "Until next delivery (s)"),
                       ("to_onset_s", "Until next speech onset (s)")):
        stat = p[key]
        rows.append([label, *[stat[f"p{q}"] for q in (0, 10, 25, 50, 75, 90, 95, 100)],
                     *[share(stat[k]) if k in stat else "—" for k in ("ge_0.5", "ge_0.6")]])
    table(lines, ["Measure", "Min", "P10", "P25", "P50", "P75", "P90", "P95", "Max", "≥0.5 s", "≥0.6 s"], rows)
    lines.extend(["R1 delivers speech units at word end. The decision clock measures time since the last delivery "
                  f"at {data['rate']:g} steps/s. A new arrival at the opening step wins the tie. "
                  "The gap to delivery includes the duration of the next word. The onset row measures acoustic silence "
                  "in the simulation. A gap of exactly 0.5 s counts in this table even though the next arrival resets "
                  "the clock at that instant.", "",
                  "## Opening time and prompt strict accuracy", "",
                  "**A** meets the requested early-opening rule, sentence-final with ≥0.5 s since delivery. "
                  "**B** is sentence-final with a shorter wait. **C** is mid-sentence. "
                  "**On time** includes equality with `input_end` and all later openings. **Empty** means no `[r]`. "
                  "A marker alone counts as opened. A sentence end is a timing cue and does not guarantee a complete request.", "",
                  "All accuracy cells show passes/total, percent and Wilson 95% interval in percent. "
                  "A dash marks an empty denominator or an inapplicable measure.", ""])
    table(lines, ["Model", "Pre-end openings", "A / pre-end openings", "A ≥0.6 s / all", "B + C / all",
                  "Next word underway / A", "Overall strict"],
          ([name, share(pre_end_metric(m)), share(a["among_early"]), share(a["ge_06_all"]), share(m["short_or_mid"]),
            share(a["next_word_started"]), interval(m["strict"])]
           for name, m in models.items() for a in [m["classes"]["A"]]))
    lines.extend(["Remaining input is shown as P50 / P90. Words exclude injected fillers. "
                  "Sentences include an unfinished sentence and a final unpunctuated tail. "
                  "Sentence ends use the turn-state test on each delivered unit, so abbreviations can count as ends.", ""])
    rows = []
    for name, m in models.items():
        for key, c in m["classes"].items():
            remaining = [f"{c[k]['p50']} / {c[k]['p90']}" if k in c and c["share"]["count"] else "—"
                         for k in ("words_left", "sentences_left")]
            rows.append([name, key.replace("_", " "), share(c["share"]), interval(c["strict"]), *remaining])
    table(lines, ["Model", "Class", "Share of all", "Strict", "Words left", "Sentences left"], rows)

    lines.extend(["## Matched against BT", "",
                  "Each pair has a class A opening and an on-time BT opening on the same ID. "
                  "The second row restricts each comparison to prompts with a wholly later instruction. "
                  "Wins and losses count strict passes unique to the early model and BT, respectively. "
                  "The last columns score only the checks stated after the early opening, using identical checks for BT.", ""])
    rows = []
    for name, groups in data["paired"].items():
        for key, g in groups.items():
            delta = f"{g['delta_pp']:+.1f}" if g["delta_pp"] is not None else "—"
            rows.append([name, "All" if key == "all" else "Later check", interval(g["model"]), interval(g["bt"]),
                         f"{g['wins']} / {g['losses']}", delta,
                         interval(g["late_model"]) if key == "after" else "—",
                         interval(g["late_bt"]) if key == "after" else "—"])
    table(lines, ["Model", "Subset", "Strict", "BT strict", "Wins / losses", "Δ pp",
                  "All later checks pass", "BT same checks"], rows)
    total = sum(len(r["checks"]) for r in data["prompts"].values())
    lines.extend(["## Absorption of trailing instructions", "",
                  f"I mapped all {total} checks by hand to the sentence or span stating the instruction in each "
                  "frozen prompt, in scorer order, including repeated IDs. The mapping uses the directive, "
                  "including required formatting or counts spread across sentences. Redundant restatements and "
                  "illustrative examples generally do not extend a span. The original kwargs determine the score "
                  "even when the wording differs (e.g. item 454 asks for 400 words and the check uses 336).", "",
                  "On items 19 and 22 the installed lm-eval letter checker substitutes a random letter for "
                  "`#` and `!`. This replay seeds Python with 0 per model as well as seeding language detection. "
                  "R1 saved only totals, so those two individual check verdicts cannot be verified against the original draw.", "",
                  "**Later** means at least one check’s entire span was still unseen. **Overlap** means no such check, "
                  "but at least one span straddled the opening. **Earlier** means every span was complete. "
                  "These groups use input alone. Sentence-level mapping cannot resolve clauses inside the current sentence "
                  "or show when a model inferred a requirement.", ""])
    groups = [(name, k, m["classes"][k]["absorption"]) for name, m in models.items() for k in EARLY]
    table(lines, ["Model", "Class", "Strict with later", "Strict with overlap", "Strict with earlier only"],
          ([name, k, *[interval(a["strict"][key]) for key in ("after", "overlap", "before")]] for name, k, a in groups))
    lines.extend(["A prompt with any failed later check necessarily fails strict. "
                  "The failure split below distinguishes those cases from failures on other checks. "
                  "‘Only later’ counts failures confined to wholly later instructions. "
                  "Overlap takes precedence over earlier in the remaining failures. Blank scored replies have no check verdicts.", ""])
    table(lines, ["Model", "Class", "Any later failure / class", "Any later / failures", "Only later",
                  "Overlap, no later", "Only earlier", "Blank", "Strict with later failure", "Strict without"],
          ([name, k, share(a["failed_after_all"]), share(a["failed_after"]), a["only_after"],
            a["overlap_no_after"], a["only_before"], a["blank"], interval(a["strict_with_late_failure"]),
            interval(a["strict_without_late_failure"])] for name, k, a in groups))
    missing = [name for name in MODELS if name not in models]
    for name, model in models.items():
        if replay := model.get("strict_replay"):
            lines.append(f"**{name}** strict uses the seeded replay {share(model['strict'])}. R1 saved "
                         f"{share(replay['saved'])}. Varying the substitute letter on "
                         f"{', '.join(replay['variable_ids'])} permits {replay['minimum']} to "
                         f"{replay['maximum']} passes. Pre-end and unopened counts match. "
                         "The following verification covers the other models.")
    lines.append("The replayed schedules match the dumps. " +
                 ("All pre-end, unopened and prompt strict counts match R1 score files. "
                  if all(m["score_verified"] for m in models.values() if "strict_replay" not in m)
                  else "See JSON for score file coverage. ") +
                 (f"No dump was available for {', '.join(missing)}. " if missing else "") +
                 "`premature.json` contains per-ID pauses, check spans, opening states and verdicts.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
