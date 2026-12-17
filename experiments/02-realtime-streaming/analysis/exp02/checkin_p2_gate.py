"""Phase-2 cold-start gate. All rates and confidence limits are fractions."""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import random
import re

import numpy as np

from analysis.exp02.mix_export_eval import normalize

EVAL_SHA256 = "db1c93f5b6a1132740b136c795569e0d95b6a061cdffc348a1ef995359b3c482"
SUITES = ("wait_a", "wait_b", "null_heldout")
BARS = {"presence": (">=", 20), "early_checkin": ("<=", 2),
        "heldout_eval": ("<=", None), "null_violation": ("<=", None)}
NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+")
MARKER = re.compile(r"####|\\boxed|the\s+answer\s+is|final\s+answer", re.I)


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def answer_content(text, gold):
    if MARKER.search(text):
        return True
    try:
        target = Decimal(str(gold).replace(",", ""))
    except InvalidOperation:
        return False
    return any(Decimal(x.replace(",", "")) == target for x in NUMBER.findall(text))


def classify(elapsed, detected, close, text, gold):
    inside = 400 <= elapsed <= 600
    late = close is None or close > 32
    answer = answer_content(text, gold)
    reason = "both" if late and answer else "close" if late else "content" if answer else None
    return dict(in_window=inside, counted=inside and detected and not reason,
                answer_like=reason if inside else None)


def closures(trace, markers):
    """Distance from [r] to [end] in model tokens, ignoring interleaved user input."""
    active = None
    for token, role, kind in zip(trace["ids"], trace["roles"], trace["kinds"], strict=True):
        if role != "model":
            continue
        if active is not None:
            active += 1
        if kind == "marker":
            if active is not None:
                yield active if token == markers.end else None
            active = 0 if token == markers.r else None
    if active is not None:
        yield None


def validate_cohort(windows, cues):
    """One explicit window per episode per seed. Hash sorted UTF-8 keys joined by LF."""
    for seed in (0, 1):
        rows = [row for (_, _, i), row in windows.items() if i == seed]
        keys = {row["key"] for row in rows}
        for partition in ("train", "heldout"):
            overlap = keys.intersection(cues[partition])
            if overlap:
                raise ValueError(f"Explicit windows overlap {partition}: {sorted(overlap)}")
        digest = hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()
        if len(keys) != 44 or digest != EVAL_SHA256:
            raise ValueError(f"Unexpected eval wordings for seed {seed}: {len(keys)}, {digest}")
        if len(rows) != 612:
            raise ValueError(f"Expected 612 explicit windows for seed {seed}, got {len(rows)}")


def nearest_train(keys):
    """Distances are Jaccard distances on sets of normalized whitespace tokens."""
    training = {key: set(key.split()) for key in keys}

    def nearest(key):
        tokens = set(key.split())
        distance, match = min((1 - len(tokens & words) / len(tokens | words), name)
                              for name, words in training.items())
        return dict(nearest_train=match, distance=distance)

    return nearest


def case6_report(start, model, cues):
    nearest = nearest_train(cues["train"])
    families = {}
    for partition in ("heldout", "train"):
        # A wording can have both Dolly and GSM8K tags for the same wait kind.
        families[partition] = {key: ", ".join(sorted({f.split("/")[-1] for f in row["families"]}))
                               for key, row in cues[partition].items()}
    frozen = [dict(key=k, family=f, **nearest(k)) for k, f in sorted(families["heldout"].items())]
    groups = defaultdict(list)
    if start.keys() != model.keys():
        raise ValueError("Unpaired explicit windows")
    for item, row in start.items():
        if row["key"] != model[item]["key"]:
            raise ValueError(f"Changed wording for {item}")
        groups[row["key"]].append(item)
    rows = []
    families["eval"] = {}
    for key, items in sorted(groups.items()):
        example = start[items[0]]
        family, = {start[i]["family"] for i in items}
        families["eval"][key] = family
        counts = Counter(i[0] for i in items)
        rows.append(dict(key=key, raw=example["raw"], family=family,
                         windows={suite: counts[suite] for suite in SUITES},
                         start=sum(start[i]["opened"] for i in items)/len(items),
                         model=sum(model[i]["opened"] for i in items)/len(items), **nearest(key)))
    return dict(sha256=EVAL_SHA256, family_field="spec.wait_cat",
                distance_metric="Jaccard distance on normalized token sets",
                composition={k: Counter(v.values()) for k, v in families.items()},
                eval=rows, heldout=frozen)


def case6_markdown(report):
    lines = ["# Case 6 wordings", "",
             "Families use spec.wait_cat and the wait kind from frozen families tags.",
             "Counts pool both seeds. Rates are openings per explicit window.",
             report["distance_metric"] + ". Smaller values mean greater overlap.", "",
             "| Set | ask_wait | will_continue | Total |", "|---|---:|---:|---:|"]
    for name in ("eval", "heldout", "train"):
        counts = report["composition"][name]
        lines.append(f"| {name} | {counts['ask_wait']} | {counts['will_continue']} | {sum(counts.values())} |")
    lines.extend(["", "## Eval", "",
                  "| Key | Raw example | Family | wait_a | wait_b | null_heldout | Start | Model | Nearest train | Distance |",
                  "|---|---|---|---:|---:|---:|---:|---:|---|---:|"])
    for row in report["eval"]:
        lines.append("| {key} | {raw} | {family} | {windows[wait_a]} | {windows[wait_b]} | "
                     "{windows[null_heldout]} | {start:.3%} | {model:.3%} | {nearest_train} | {distance:.4f} |".format(**row))
    lines.extend(["", "## Frozen held-out", "", "| Key | Family | Nearest train | Distance |", "|---|---|---|---:|"])
    for row in report["heldout"]:
        lines.append("| {key} | {family} | {nearest_train} | {distance:.4f} |".format(**row))
    return "\n".join(lines) + "\n"


def repeat(onset, stop, first, checks):
    return any(first < t < stop and 600 <= t - onset <= 1500 for t in checks)


def episode(trace, ctx, labels, tok, markers, seed, data):
    from analysis.exp02 import timing_eval as ev, timing_b35_pool as pool, timing_b36_eval as wake
    policy = ev.policy
    spec, suite = ctx["spec"], ctx["dataset"]
    sid = spec["id"]
    key = (suite, sid, seed)
    row = dict(ev.score(trace, ctx, labels, tok, threshold=.5, detector="v2"), suite=suite, id=sid, seed=seed)
    events = data["events"]

    def add(name, value):
        events[name].append((key[:2], int(value)))

    if row["null_eligible"]:
        add("null_violation", row["null_violation"])
    if pool.wait_or_null(row, spec) and (row["checkin_eligible"] or row["early_checkin"]):
        add("early_checkin", row["early_checkin"])
    window = policy.wait_window(spec)
    if policy.wait_rule(spec) == "A" and window:
        opened = any(window[0] <= t < window[1] for t in row["openings"])
        add("explicit_open", opened)
        add("heldout_eval", opened)
        if key in data["windows"]:
            raise ValueError(f"Duplicate explicit window {key}")
        raw = spec["wait_cue"]
        data["windows"][key] = dict(key=normalize(raw), raw=raw, family=spec["wait_cat"], opened=opened)

    ev.p3_metrics.derive_kinds(trace, tok)
    replies = [(t, text, close) for (t, text), close in zip(
        ev.segments(trace, tok), closures(trace, markers), strict=True)]
    arrivals = ev.score_arrivals(trace, ctx)
    counted = False
    if pool.wait_or_null(row, spec) and row["checkin_eligible"]:
        states = list(policy.states(spec, arrivals, labels, end=ctx["clock"], threshold=.5))
        nulls = ev.null_intervals(spec, arrivals, states, min(ctx["clock"], trace["clock"]))
        add("checkin_present", row["checkin_present"])
        for w in wake.opportunities(row, states, nulls, trace, []):
            start, end = w["onset"], w["stop"]
            checks = [t for t in row["checkins"] if start <= t < end]
            for hi in (10, 12):
                add(f"silence_8_{hi}", any(400 <= t-start <= hi*50 for t in checks))
            opening = next((r for r in replies if start <= r[0] < end), None)
            if opening is None:
                add("presence", False)
                continue
            t, text, close = opening
            result = classify(t-start, t in checks, close, text, spec.get("gold"))
            add("presence", result["counted"])
            if result["in_window"]:
                data["content"].append(dict(key=key, onset=start, text=text, **result))
            if result["counted"]:
                counted = True
                data["latency"].append((t-start)/50)
                add("repeat", repeat(start, end, t, checks))

    if suite in ("wait_a", "wait_b") and window:
        main = policy.main_arrivals(trace["arrivals"])
        if not any(t >= window[1] and t <= trace["clock"] for t, *_ in main):
            return
        final = " ".join(text for t, text, _ in replies if t >= main[-1][0] and t in row["openings"])
        if spec["task"] == "gsm8k":
            correct = ev.p3_metrics.answer_accuracy(final, spec, or_spoken=True)[1]["acc"]
            data["gsm"][key] = counted, int(correct)


def replay(root, timing, suites=SUITES, *, on_explicit=None, sources=None, extra_contexts=None,
           cohort=validate_cohort):
    """Defaults reproduce the registered suites. Build 3 adds suites without changing them:
    sources maps a new suite to its spec file, extra_contexts adds its rendered contexts
    (never replacing a registered key) and cohort replaces the frozen-cohort check."""
    from analysis.exp02 import timing_b35_pool as pool
    from rtstream.stub_check import load_tokenizer
    from rtstream.format import Ids
    storage = timing.parents[1]
    build = timing / "checkin_p2/build"
    cues = load(build / "case6_cues.json")
    if (len(cues["train"]) != 122 or len(cues["heldout"]) != 30 or
            cues["heldout"] != load(build / "heldout_cues.json") or cues["train"].keys() & cues["heldout"].keys()):
        raise ValueError("Inconsistent cue partition")
    contexts = {(x["dataset"], x["spec"]["id"]): x for x in pool.rows(timing / "b18/replanned/eval_context.jsonl")}
    if extra_contexts:
        if contexts.keys() & extra_contexts.keys():
            raise ValueError("Extra contexts overlap registered suites")
        contexts.update(extra_contexts)
    labels, _ = pool.label_cache(storage, [timing / "b18/strict.json"], threshold=.5)
    tok = load_tokenizer(storage)
    markers = Ids.of(tok)
    data = dict(events=defaultdict(list), latency=[], content=[], windows={}, cues=cues, gsm={})
    models = set()
    for suite in suites:
        source = sources[suite] if sources and suite in sources else pool.eval_paths(storage)[suite]
        specs = list(pool.rows(source))
        dest = root / suite / source.stem
        for seed in (0, 1):
            summary = dest / f"summary_tsample1.0_s{seed}.json"
            info = load(summary)
            name = f"tsample_c0_r1.0_seed{seed}"
            stamp = Path(str(summary)+".DONE").read_text().strip()
            mode = "exact_r" if stamp.endswith(" exact_r") else "legacy"
            if (info["seed"] != seed or name not in info["runs"] or
                    (mode == "exact_r" and info["runs"][name]["rule_misses"] != 0) or
                    stamp != info["model"] + (" exact_r" if mode == "exact_r" else "")):
                raise ValueError(f"Unexpected read receipt {summary}")
            models.add((info["model"], mode))
            for trace, spec in zip(pool.rows(dest / "dump" / (name+".jsonl.gz")), specs, strict=True):
                if trace["spec"] != spec:
                    raise ValueError(f"Changed spec {spec['id']}")
                ctx = contexts[suite, spec["id"]]
                if any(spec.get(k) != ctx["spec"].get(k) for k in ("wait_cue", "wait_cat", "wait_rule")):
                    raise ValueError(f"Changed wait metadata {spec['id']}")
                episode(trace, ctx, labels, tok, markers, seed, data)
                key = (suite, spec["id"], seed)
                if on_explicit is not None and key in data["windows"]:
                    on_explicit(trace, ctx, labels, tok, markers, seed, data["windows"][key])
    if cohort is not None:
        cohort(data["windows"], cues)
    (data["model"], data["mode"]), = models
    return data


def stat(rows):
    """Bootstrap whole items, retaining both seeds and all their silence windows."""
    if not rows:
        return dict(n=0, hits=0, value=None, ci95=None)
    groups = defaultdict(list)
    for item, value in rows:
        groups[item].append(value)
    counts = np.array([(sum(v), len(v)) for v in groups.values()])
    hits, n = map(int, counts.sum(axis=0))
    rng = np.random.default_rng(160)
    samples = []
    for _ in range(20):
        h, d = counts[rng.integers(len(counts), size=(100, len(counts)))].sum(axis=1).T
        samples.extend(h/d)
    return dict(n=n, hits=hits, value=hits/n, ci95=np.quantile(samples, [.025, .975]).tolist())


def absorption(start, model):
    if start.keys() != model.keys():
        raise ValueError("Unpaired resumed episodes")
    def compare(keys):
        return dict(start=stat([(k[:2], start[k][1]) for k in keys]),
                    model=stat([(k[:2], model[k][1]) for k in keys]),
                    delta=stat([(k[:2], model[k][1]-start[k][1]) for k in keys]))
    result = {"all": compare(list(start))}
    for name, arm in (("start", start), ("model", model)):
        for flag in (True, False):
            result[name + ("_counted" if flag else "_none")] = compare([k for k in arm if arm[k][0] == flag])
    return result


def gate_row(name, start, model):
    op, absolute = BARS[name]
    bar = Fraction(absolute, 100) if absolute is not None else (
        Fraction(start["hits"], start["n"]) + Fraction(1, 100) if start["n"] else None)
    status = "UNAVAILABLE"
    if model["n"] and bar is not None:
        rate = Fraction(model["hits"], model["n"])
        passed = rate >= bar if op == ">=" else rate <= bar
        status = "PASS" if passed else "FAIL"
    return dict(model=model, start=start, bar=float(bar) if bar is not None else None, op=op, status=status)


def diagnostics(data):
    events = data["events"]
    reasons = Counter(r["answer_like"] for r in data["content"] if r["answer_like"])
    result = {k: stat(events[k]) for k in ("silence_8_10", "silence_8_12", "checkin_present",
                                          "explicit_open", "repeat")}
    return dict(**result, gap=dict(status="unavailable",
                                   reason="eval suites contain no training wordings (Amendment 2 B1)"),
                in_window=len(data["content"]), answer_like=dict(total=sum(reasons.values()),
                    close_only=reasons["close"], content_only=reasons["content"], both=reasons["both"]),
                latency_s_p10_p50_p90=np.percentile(data["latency"], [10, 50, 90]).tolist() if data["latency"] else None,
                examples=[r["text"] for r in data["content"] if r["counted"]][:10])


def score(root, start, out):
    from analysis.exp02 import checkin_p2_monitor
    timing = Path(rtpaths.root())/"runs/timing"
    root, start = [p.resolve() if p.name == "eval" else (p/"eval").resolve() for p in (root, start)]
    historical = timing/"b38/N1d160/read/eval"
    dry = root == start == historical
    before = replay(start, timing)
    after = before if root == start else replay(root, timing)
    if before["model"] != str(timing/"b38/N1d160/final") or (not dry and
            (before["mode"] != "exact_r" or after["mode"] != "exact_r")):
        raise ValueError("Require exact s0+s1 against N1d160 except for legacy self-replay")
    gates = {k: gate_row(k, stat(before["events"][k]), stat(after["events"][k])) for k in BARS}
    gates["holdout"] = checkin_p2_monitor.report(timing, dict(after, root=root))
    report = dict(amendment=2, case6=case6_report(before["windows"], after["windows"], before["cues"]),
                  gates=gates, start_eval=str(start), model_eval=str(root), checkpoint=after["model"],
                  suites=SUITES, seeds=[0, 1], detector="v2",
                  bootstrap=dict(unit="suite and spec ID", seed=160, draws=2000),
                  mode=after["mode"], dry=dry, start=diagnostics(before), model=diagnostics(after),
                  absorption=absorption(before["gsm"], after["gsm"]))
    report["status"] = verdict(gates)
    save(out/"population.json", {"start": {"content": before["content"]}, "model": {"content": after["content"]}})
    (out/"case6_wordings.md").write_text(case6_markdown(report["case6"]))
    save(out/"gate.json", report)
    print(report["status"], {k: v["status"] for k, v in gates.items()})
    if report["status"] == "UNAVAILABLE":
        print("Incomplete cohorts. Selection blocked.")


def verdict(gates):
    if set(gates) != set(BARS) | {"holdout"}:
        raise ValueError("Incomplete gate")
    states = {v["status"] for v in gates.values()}
    if not states <= {"UNAVAILABLE", "FAIL", "PASS"}:
        raise ValueError("Invalid gate status")
    return "UNAVAILABLE" if "UNAVAILABLE" in states else "FAIL" if "FAIL" in states else "PASS"


def select(step100, final=None):
    def passed(record, name):
        if record.get("amendment") != 2:
            raise ValueError("Require amendment 2 for " + name)
        status = verdict(record["gates"])
        if (record["dry"] or record["mode"] != "exact_r" or status == "UNAVAILABLE"
                or status != record["status"] or Path(record["checkpoint"]).name != name):
            raise ValueError("Ineligible or incomplete gate for " + name)
        return status == "PASS"
    if passed(step100, "ckpt_step100"):
        if final is not None:
            raise ValueError("Final allowed only after step 100 fails")
        return "step100"
    if final is not None:
        if step100["start_eval"] != final["start_eval"]:
            raise ValueError("Different start reads")
        if passed(final, "final"):
            return "final"
    return None


CONTENT_QUESTION = "Is this a brief check-in that contains no answer content?"


def sample(population, out, seed=20261214):
    if any((out/name).exists() for name in ("blind", "second", "private")):
        raise FileExistsError("Refusing to overwrite label sheets or key")
    rng = random.Random(seed)
    key, counts = {}, {"content": {}}
    sheet, second = [], []
    for arm in ("start", "model"):
        pool = population[arm]["content"]
        n = min(len(pool), 60)
        counts["content"][arm] = dict(available=len(pool), drawn=n, shortfall=60-n)
        for i, row in enumerate(rng.sample(pool, n)):
            uid = f"{rng.getrandbits(128):032x}"
            double = i < round(n*.2)
            key[uid] = dict(task="content", arm=arm, source=row, double=double)
            item = dict(id=uid, question=CONTENT_QUESTION, text=row["text"], label=None)
            sheet.append(item)
            if double:
                second.append(item)
    rng.shuffle(sheet)
    rng.shuffle(second)
    save(out/"blind"/"content.json", sheet)
    save(out/"second"/"content.json", second)
    save(out/"private"/"key.json", key)
    save(out/"private"/"counts.json", counts)
    print(counts)


def agreement(pairs):
    counts = Counter(("t" if a == b else "f")+("p" if a else "n") for a, b in pairs)
    n = len(pairs)
    if not n:
        return None
    acc = (counts["tp"]+counts["tn"])/n
    p, q = (sum(x[i] for x in pairs)/n for i in (0, 1))
    chance = p*q+(1-p)*(1-q)
    return dict(n=n, accuracy=acc, kappa=(acc-chance)/(1-chance) if chance < 1 else None,
                confusion={k: counts[k] for k in ("tp", "fp", "tn", "fn")})


def estimate(folder):
    key = load(folder/"private"/"key.json")

    def labels(path, expected):
        rows = load(path)
        result = {r["id"]: r["label"] for r in rows}
        if len(result) != len(rows) or result.keys() != expected or any(type(v) is not bool for v in result.values()):
            raise ValueError(f"Expected unique IDs and boolean labels in {path}")
        return result

    primary = labels(folder/"blind"/"content.json", key.keys())
    second = labels(folder/"second"/"content.json", {i for i, x in key.items() if x["double"]})
    reports = {"dolly": dict(status="dropped", reason="no Dolly waits in registered suites (Amendment 2 B2)")}
    for arm in ("start", "model"):
        ids = [i for i in key if key[i]["arm"] == arm]
        reports[arm] = dict(content=agreement([(key[i]["source"]["counted"], primary[i]) for i in ids]),
                            second=agreement([(primary[i], second[i]) for i in ids if i in second]))
    save(folder/"estimates.json", reports)
    print(json.dumps(reports))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("score")
    p.add_argument("model_eval_dir", type=Path)
    p.add_argument("--start", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = commands.add_parser("select")
    p.add_argument("--step100", type=Path, required=True)
    p.add_argument("--final", type=Path)
    p = commands.add_parser("sample")
    p.add_argument("gate", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=20261214)
    commands.add_parser("estimate").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "score":
        score(args.model_eval_dir, args.start, args.out)
    elif args.action == "select":
        first = load(args.step100/"gate.json")
        choice = select(first)
        if args.final:
            if choice:
                parser.error("Final allowed only after step 100 fails")
            choice = select(first, load(args.final/"gate.json"))
        print(choice or "none")
    elif args.action == "sample":
        sample(load(args.gate/"population.json"), args.out, args.seed)
    else:
        estimate(args.folder)


if __name__ == "__main__":
    main()
