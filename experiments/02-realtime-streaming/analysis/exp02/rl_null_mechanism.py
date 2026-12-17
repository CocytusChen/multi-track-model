"""Read-only replay of updates 1–5 and the locked null panel, using CPU records only."""
from rtstream import paths as rtpaths

from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, pstdev

from analysis.exp02 import p3_metrics, timing_eval, timing_policy as policy
from rtstream import rl_native_monitor as monitor, rl_native_paired as paired, rl_native_reward as reward
from rtstream.arrival import sentence_final
from rtstream.format import Ids
from rtstream.p4_grpo import load_tokenizer

TIMING = Path(rtpaths.root()) / "runs/timing"
RUN = TIMING / "rl_n1d160"
MAIN = RUN / "main_ab28365/main"
PAIRED = RUN / "paired_step5c"
OUT = RUN / "diag_null/mechanism"
R_ID = policy.R_ID


def read(path):
    return json.loads(path.read_bytes())


def teachers(tok):
    from smodel.joint_head_data import teacher_positions

    root = TIMING / "b38/N1d"
    cases = {c["row"]: c for c in read(root / "conflict_causes.json")["cases"]["N1d"]
             if c["cause"] == "remark / null context"}
    assert len(cases) == 212
    assert paired.data.digest(root / "mix.jsonl.gz") == read(MAIN / "run_info.json")["mix_sha"]
    with gzip.open(root / "mix.jsonl.gz") as f:
        rows = {r["id"]: r for line in f for r in json.loads(line)
                if r["kind"] in ("streaming", "branch") and r["item"].startswith("null/")}
    source = TIMING / "b30/export_bt4/arm_S"
    examples = [r for r in paired.data.rows(source / "train.jsonl") if r["id"] in rows]
    result = []
    for sid, trace in teacher_positions(source, examples, tok, Ids.of(tok), lambda t: t):
        row = rows.pop(sid)
        assert trace["ids"] == row["input_ids"]
        s = trace["spec"]
        end = trace["clock"]
        windows = list(policy.null_windows(s, trace["arrivals"], end, post_reply_only=False))
        # CE label i - 1 predicts token i. Branch prefixes can be masked.
        opens = [(i, trace["clock_at"][i]) for i, t in enumerate(row["labels"], 1) if t == R_ID]
        hits = [(i, clock, clock - start) for i, clock in opens for _, start, stop in windows
                if start <= clock < stop]
        c = cases.pop(sid, None)
        if c:
            assert any(i == c["index"] and clock == c["clock"] for i, clock, _ in hits)
        reopened = any(any(t < start for _, t in opens) and start <= clock < min(stop, start + 400)
                       for _, start, stop in windows for _, clock, _ in hits)
        result.append(dict(id=sid, reopened=reopened, kind=row["kind"], item=row["item"], remark=s["event_text"],
                           src=s["src"], position=s["event_pos"], category=s["event_sem"],
                           windows=windows, hits=hits, conflict=c is not None))
    assert not cases and not rows
    return result


def decisions(row):
    """policy_terms is indexed by model token, split_p by listening step."""
    mask = reward.masks(row, R_ID)
    assert row["exact_r"] and row["content_draw"] == "full" and not row["blocked"]
    terms = dict(zip(sorted(mask["kl"]), row["policy_terms"], strict=True))
    adv = dict(zip(sorted(mask["kl"]), row.get("split_adv", [0.] * len(terms)), strict=True))
    for i, rounded in zip(row["split"], row["split_p"], strict=True):
        opened = i in mask["openings"]
        lp = terms[i][0]
        p = math.exp(lp) if opened else -math.expm1(lp)
        assert abs(rounded - p) <= 5.01e-8
        yield i, row["clock_at"][i], opened, p, adv[i]


def contexts(row):
    main = policy.main_arrivals(row["arrivals"])
    ticks = [a[0] for a in main]
    finished = [sentence_final(t) for t in policy.prefixes(row["spec"]["units"])]
    null = set(row["terms"].get("timing", {}).get("classes", {}).get("null_window", []))
    for i, clock, opened, p, adv in decisions(row):
        j = bisect_right(ticks, clock) - 1
        if i in null:
            context = "null_window"
        elif clock >= row["main_last"]:
            context = "ended"
        elif j >= 0 and finished[main[j][2]]:
            context = "finished"
        else:
            context = "mid"
        yield context, i, opened, p, adv


def training(args):
    updates = [r for r in paired.data.rows(MAIN / "rl_log.jsonl") if r["event"] == "update"]
    assert [r["step"] for r in updates] == list(range(1, 6))
    cells, groups = defaultdict(Counter), []
    for batch, log in enumerate(updates):
        step = batch + 1
        root = MAIN / "worker_1"
        q = read(root / f"req_{batch}.json")
        rows = read(root / f"res_{batch}.json")["results"]
        assert q["tag"] == "train" and q["seed"] == args.seed + batch and q["T_r"] == 1
        assert q["n"] == args.G == 8 and len(rows) == len(q["specs"]) * args.G
        assert all(r["gid"] == i // args.G and r["spec"]["id"] == q["specs"][r["gid"]]["id"]
                   for i, r in enumerate(rows))
        weights = dict(A=args.w_A, B=args.w_B, C=args.w_C)
        uniform = reward.assign(rows, R_ID, weights, args.G)
        assert uniform == log["uniform"]
        assert monitor.rates([monitor.outcomes(r) for r in rows]) == log["rates"]
        n = 0
        for gid, s in enumerate(q["specs"]):
            stream = s["streams"]
            group = rows[gid * args.G:(gid + 1) * args.G]
            stats = Counter()
            if stream == "A":
                terms = [d["terms"]["timing"]["terms"] for d in group]
                post = [t["lateness"]["value"] + t["no_reply"]["value"] for t in terms]
                scale = max(.1, pstdev(post))
                center = mean(post)
                penalty = mean(t["null_violation"]["value"] for t in terms)
                constant = len({d["terms"]["A"] for d in group}) == 1
                stats.update(lateness=mean(t["lateness"]["value"] for t in terms), penalty=penalty,
                             no_reply=mean(t["no_reply"]["value"] for t in terms),
                             hits=sum(bool(t["null_violation"]["value"]) for t in terms))
            for j, r in enumerate(group):
                if stream == "A":
                    timing = r["terms"]["timing"]
                    post_r = set(timing["classes"]["post_R"])
                    now = set(timing["open_now_positions"])
                    stats["exposed"] += bool(timing["classes"]["null_window"])
                for ctx, i, opened, p, adv in contexts(r):
                    n += 1
                    cell = cells[step, stream, s["task"], s["kind"], ctx]
                    push = adv * (opened - p)
                    cell.update(steps=1, opens=int(opened), credited=int(adv != 0), push=push)
                    if stream == "A" and not constant:
                        if i in post_r and (not opened or i in now):
                            a = (post[j] - center) / scale
                            part = (abs(a) if opened else a) * (opened - p) * args.w_A
                            stats["post_push"] += part
                            if opened:
                                stats["open_now_push"] += part
                        if i in terms[j]["null_violation"]["positions"]:
                            stats["penalty_push"] += (terms[j]["null_violation"]["value"] - penalty) * (1-p) * args.w_A
            groups.append(dict(step=step, stream=stream, family=s["task"], mode=s["kind"],
                               id=s["id"], position=s.get("event_pos"), **stats))
        assert n == log["tokens"]["split"]
    return dict(cells=[dict(step=k[0], stream=k[1], family=k[2], mode=k[3], context=k[4], **v)
                       for k, v in sorted(cells.items())], groups=groups)


def mix(groups):
    """Expected per-group mean reward and summed split push, holding stratum means fixed."""
    groups = [g for g in groups if g["stream"] == "A"]
    null = [g for g in groups if g["family"] == "null"]
    other = [g for g in groups if g["family"] != "null"]
    after = [g for g in null if g["position"] == "after_reply"]
    def expected(weighted):
        return {key: sum(w * mean(g.get(key, 0.) for g in subset) for w, subset in weighted)
                for key in ("lateness", "no_reply", "penalty", "post_push", "open_now_push", "penalty_push")}
    by_update = {i: expected([(1, [g for g in groups if g["step"] == i])])
                 for i in sorted({g["step"] for g in groups})}
    return dict(by_update=by_update, observed=expected([(1, groups)]), fixed=expected([(29/35, other), (6/35, null)]),
                fixed_after_reply=expected([(29/35, other), (6/35, after)]),
                null=expected([(1, null)]), other=expected([(1, other)]), after_reply=expected([(1, after)]))


def holdout(root, episodes):
    worker = root / "worker_0"
    by_id = {}
    for path in sorted(worker.glob("req_*.json"), key=lambda p: int(p.stem[4:])):
        q = read(path)
        if q["tag"] != "holdout" or not any(s["task"] == "null" for s in q["specs"]):
            continue
        rows = read(worker / path.name.replace("req_", "res_"))["results"]
        for gid, (s, r) in enumerate(zip(q["specs"], rows, strict=True)):
            if s["task"] != "null":
                continue
            sid = s["id"]
            assert sid not in by_id and r["spec"]["id"] == sid and r["gid"] == gid and q["T_r"] == 1
            assert monitor.outcomes(r).items() <= episodes["null", sid].items()
            by_id[sid] = r
    return by_id


def window(row):
    intervals = list(policy.null_windows(row["spec"], row["arrivals"], row["episode_end"]))
    idx = set(row["terms"]["timing"]["classes"]["null_window"])
    steps = [dict(index=i, clock=t, opened=opened, p=p) for i, t, opened, p, _ in decisions(row) if i in idx]
    assert all(any(a <= d["clock"] < b for _, a, b in intervals) for d in steps)
    return dict(intervals=intervals, steps=steps)


def panel_report(tok, base, panel):
    current = paired.indexed(paired.data.rows(PAIRED / "episodes.jsonl"))
    before = holdout(MAIN, paired.indexed(base))
    after = holdout(PAIRED, current)
    specs = [s for s in panel if s["task"] == "null"]
    assert list(before) == list(after) == [s["id"] for s in specs] and len(after) == 349
    items, cases = [], []
    for s in specs:
        sid = s["id"]
        a, b = before[sid], after[sid]
        assert a["spec"] == b["spec"]
        item = dict(id=sid, mode=s["kind"], remark=s["event_text"], category=s["event_sem"],
                    position=s["event_pos"], src=s["src"], baseline=monitor.outcomes(a)["null_violation"],
                    current=current["null", sid]["null_violation"], delivered=bool(window(b)["intervals"]))
        items.append(item)
        if not item["current"]:
            continue
        positions = b["terms"]["timing"]["terms"]["null_violation"]["positions"]
        i, = positions
        clock = b["clock_at"][i]
        ref, now = window(a), window(b)
        ref["horizon_hit"] = a["horizon_hit"]
        start, stop = next((lo, min(hi, lo+400)) for _, lo, hi in now["intervals"] if lo <= clock < min(hi, lo+400))
        # Identical token prefixes are the only places a reference score can be reused.
        common = next((j for j, (u, v) in enumerate(zip(a["ids"], b["ids"])) if u != v),
                      min(len(a["ids"]), len(b["ids"])))
        ref_p = {j: p for j, _, _, p, _ in decisions(a) if j <= common}
        for d in now["steps"]:
            d["ref_same_prefix"] = ref_p.get(d["index"])
        segments = list(timing_eval.segments(p3_metrics.derive_kinds(b, tok), tok, opening_positions=set(b["split"])))
        assert [x[0] for x in segments] == b["opens"]
        reply = next(text for t, text in segments if t == clock)
        cases.append(dict(**item, start_s=start/50, stop_s=stop/50, open_s=clock/50, latency_s=(clock-start)/50,
                          reply=reply[:200], reference_window=ref, current_window=now))
    assert len(cases) == 12 and sum(x["baseline"] for x in items) == 6
    return items, cases


def words(row):
    return re.findall(r"\w+", row["remark"].lower())


def template(row):
    return re.sub(r"\d+", "#", " ".join(words(row)))


def similarity(items, conflicts):
    counts = Counter()
    best = []
    for r in items:
        tokens = set(words(r))
        subset = [c for c in conflicts if template(c) == template(r)]
        source = r["src"].split("/")[0]
        same = [c for c in subset if c["src"].split("/")[0] == source]
        overlap = max(len(tokens & set(words(c))) / len(tokens | set(words(c))) for c in conflicts)
        best.append(overlap)
        counts.update(verbatim=any(r["remark"] == c["remark"] for c in conflicts),
                      template=bool(subset), template_source=bool(same),
                      template_source_position=any(c["position"] == r["position"] for c in same),
                      same_src_id=any(r["src"] == c["src"] for c in conflicts))
        r.update(template=template(r), matching_conflicts=len(subset), nearest_jaccard=overlap,
                 same_conflict_id=any(r["id"] == c["id"] for c in conflicts))
    return dict(n=len(items), same_id=sum(r["same_conflict_id"] for r in items), sources=Counter(r["src"].split("/")[0] for r in items),
                mean_max_word_jaccard=mean(best), **counts)


def anchor(teacher, items, cases):
    conflicts = [r for r in teacher if r["conflict"]]
    parents = [r for r in teacher if r["kind"] == "streaming"]
    def summarize(rows):
        return dict(n=len(rows), window=sum(bool(r["windows"]) for r in rows),
                    opens_8s=sum(any(delay < 400 for _, _, delay in r["hits"]) for r in rows),
                    reopen_8s=sum(r["reopened"] for r in rows), conflicts=sum(r["conflict"] for r in rows))
    return dict(all_rows=summarize(teacher), parents=summarize(parents),
                distinct_items=len({r["item"] for r in teacher}),
                distinct_open_8s=len({r["item"] for r in teacher if any(h[2] < 400 for h in r["hits"])}),
                by_position={pos: summarize([r for r in parents if r["position"] == pos])
                             for pos in sorted({r["position"] for r in parents})},
                after_reply={cat: summarize([r for r in parents if r["position"] == "after_reply"
                                             and r["category"] == cat])
                             for cat in ("backchannel", "like_correction", "irrelevant")},
                conflict_sources=Counter(r["src"].split("/")[0] for r in conflicts),
                holdout=similarity(items, conflicts), violations=similarity(cases, conflicts))


def write_results(train, teacher, items, cases):
    stats = anchor(teacher, items, cases)
    weights = mix(train["groups"])
    OUT.mkdir(parents=True, exist_ok=True)
    for name, result in dict(training=train, weights=weights, violations=cases, holdout=items,
                             teacher=teacher, anchor=stats).items():
        (OUT / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# Null diagnostics for a fresh arm", "", "The step-5 stop stands. Raw timing split push follows.",
             "", "| Update | Null groups / 35 | Null window | Sentence end before final input | Mid | Ended |",
             "|---|---:|---:|---:|---:|---:|"]
    for step in range(1, 6):
        n = sum(g["step"] == step and g["family"] == "null" for g in train["groups"])
        values = [sum(r["push"] for r in train["cells"] if r["step"] == step and r["stream"] == "A"
                      and r["context"] == ctx) for ctx in ("null_window", "finished", "mid", "ended")]
        lines.append(f"| {step} | {n} | " + " | ".join(f"{v:+.3f}" for v in values) + " |")
    lines += ["", "Only six groups supplied a scored window. Eight violations came from two groups. "
              "See training.json for all stream, family, mode and context cells.",
              "", f"Step 5 violated on {len(cases)} remarks, including {sum(c['baseline'] for c in cases)} "
              "also at step 0. See violations.json for text and per-step worker probabilities on each policy’s path.",
              "", f"{stats['violations']['template']} of 12 and {stats['holdout']['template']} of 349 remarks "
              "match a template among 212 CE conflicts. The teacher opened within eight seconds on "
              f"{stats['by_position']['after_reply']['opens_8s']} of 183 after-reply remarks. "
              "See teacher.json, holdout.json and anchor.json.",
              "", "Expected group-mean rewards from weights.json follow. Fixed uses six nulls per 35.",
              "", "| Mix | Lateness | Null penalty |", "|---|---:|---:|"]
    for key in ("observed", "fixed", "fixed_after_reply"):
        lines.append(f"| {key} | {weights[key]['lateness']:.6f} | {weights[key]['penalty']:.6f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    if not os.environ.get("RTSTREAM_ROOT"):
        raise ValueError("Set RTSTREAM_ROOT to the experiment storage root")
    args, panel, base = paired.inputs(MAIN, RUN / "train_code4/lock", paired.LOCK)
    tok = load_tokenizer(args.init)
    items, cases = panel_report(tok, base, panel)
    write_results(training(args), teachers(tok), items, cases)


if __name__ == "__main__":
    main()
