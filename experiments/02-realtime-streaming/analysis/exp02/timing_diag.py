"""CPU diagnosis of the timing-policy run. Read-only on the run outputs.

train  per-row decision sequence between the last input arrival and the first trained [r] in the B19 export, by row
       class: per-decision [r] target rate in elapsed-silence bins (0-0.6 / 0.6-1 / 1-2 / 2-5 / 5+ s), inserted
       sleep timers before [r] (p50 / p90), and what precedes the opening (timer wake / arrival / thinking / now
       marker).
decode the same quantities on eval traces after the last main arrival before the policy opening (candidate and S):
       realised per-decision open rate by elapsed bin (an estimate of the mean tempered P([r]) at T_r = 1), the
       action mix after the policy point for too-late / no-reply episodes, and the opening context.
dolly  v2 k >= 1 strict compliance split by k and by absorption (opened before a constraint arrived vs after the full
       request), among replied items; 10 low-scoring reply samples.
Clock: one decode step per model token; [sleep k] spans k ticks of 10 steps; environment tokens take no step.
Usage: PYTHONPATH=. python -m analysis.exp02.timing_diag {train,decode,dolly} --out DIR
"""
from rtstream import paths as rtpaths

import argparse
import gzip
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

RATE, TICK = 50, 10
BINS = [(0, 30, "0-0.6"), (30, 50, "0.6-1"), (50, 100, "1-2"), (100, 250, "2-5"), (250, 10 ** 9, "5+")]


def bin_of(e):
    return next(name for lo, hi, name in BINS if lo <= e < hi)


def markers(tok):
    vocab = tok.get_added_vocab()
    sleep = {i: int(t.split("_")[-1].rstrip("|>")) for t, i in vocab.items() if t.startswith("<|rt_sleep_")}
    wake = {i for t, i in vocab.items() if t.startswith("<|rt_wake_")}
    arrive = {i for t, i in vocab.items() if t.startswith("<|rt_in_")}
    now = {i for t, i in vocab.items() if t.startswith("<|rt_now_")}
    return dict(r=vocab["<|rt_r|>"], t=vocab["<|rt_t|>"], end=vocab.get("<|rt_end|>"), sleep=sleep, wake=wake,
                arrive=arrive, now=now)


def context_of(prev_tok, prev_is_model, M):
    if prev_is_model:
        return "during_model_output"
    if prev_tok in M["wake"]:
        return "timer_wake"
    if prev_tok in M["now"]:
        return "now_marker"
    return "arrival"


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def row_class(row):
    p = row.get("provenance") or {}
    if p.get("branch") not in (False, None):
        return "branch"
    tp = row.get("timing_policy") or {}
    return tp.get("treatment") or "consistent"


def input_phase(row, markers):
    """Return the first trained opening and the trained input-phase counts, if there is input."""
    ids, mask = row["input_ids"], row["model"]
    opening = next((i for i, (t, m) in enumerate(zip(ids, mask)) if m and t == markers["r"]), None)
    if opening is None:
        return None
    last = next((i for i in range(opening - 1, -1, -1) if ids[i] in markers["arrive"]), None)
    if last is None:
        return None
    sleeps = sum(mask[i] for i in range(last) if ids[i] in markers["sleep"])
    thoughts = sum(mask[i] for i in range(last) if ids[i] not in markers["sleep"]
                   and ids[i] not in (markers["r"], markers["end"], markers["t"]))
    return opening, last, sleeps, thoughts


def splice_histogram(train_path, tok):
    """Count trained timers since the last input, up to the first trained [r]."""
    from analysis.exp02.mix_export import rows

    m = markers(tok)
    wake_ticks = {token: int(tok.convert_ids_to_tokens(token).rsplit("_", 1)[1][:-2]) for token in m["wake"]}
    classes = defaultdict(lambda: dict(rows=0, openings=0, sleeps=Counter(), adjacent_wakes=Counter()))
    for row in rows(train_path):
        counts = classes["chat" if row["task"].startswith("chat_") else row_class(row)]
        counts["rows"] += 1
        ids, mask = row["input_ids"], row["model"]
        opening = next((i for i, (token, trained) in enumerate(zip(ids, mask, strict=True))
                        if token == m["r"] and trained), None)
        if opening is None:
            continue
        counts["openings"] += 1
        last_input = next((i for i in range(opening - 1, -1, -1) if ids[i] in m["arrive"]), opening)
        counts["sleeps"].update(m["sleep"][ids[i]] for i in range(last_input + 1, opening)
                                if mask[i] and ids[i] in m["sleep"])
        if opening and ids[opening - 1] in wake_ticks:
            counts["adjacent_wakes"][wake_ticks[ids[opening - 1]]] += 1
    return classes


def train(S, out, tok):
    M = markers(tok)
    hazard = defaultdict(lambda: defaultdict(Counter))      # class -> bin -> {decisions, opens}
    timers, ctx, rows = defaultdict(list), defaultdict(Counter), Counter()
    with open(S / "runs/timing/b19/export/arm_S/train.jsonl") as f:
        for line in f:
            x = json.loads(line)
            ids, mask = x["input_ids"], x["model"]
            cls = row_class(x)
            try:
                o = next(i for i, (t, m) in enumerate(zip(ids, mask)) if t == M["r"] and m)
            except StopIteration:
                continue
            last_in = max((i for i in range(o) if ids[i] in M["arrive"]), default=None)
            if last_in is None:
                continue
            rows[cls] += 1
            clock, n_sleep = 0, 0
            trained = mask[o - 1] if o else 0
            for i in range(last_in + 1, o + 1):
                t = ids[i]
                is_model = bool(mask[i]) or (t == M["t"]) or (t in M["sleep"])
                if not is_model:
                    continue
                if mask[i]:
                    b = bin_of(clock)
                    hazard[cls][b]["decisions"] += 1
                    hazard[cls][b]["opens"] += t == M["r"]
                if t in M["sleep"]:
                    n_sleep += mask[i] > 0
                    clock += M["sleep"][t] * TICK + 1
                else:
                    clock += 1
            timers[cls].append(n_sleep)
            prev = o - 1
            ctx[cls][context_of(ids[prev], bool(mask[prev]) or ids[prev] == M["t"] or ids[prev] in M["sleep"], M)] += 1
    res = dict(rows=dict(rows), hazard={c: {b: dict(v, rate=round(v["opens"] / v["decisions"], 4) if v["decisions"] else None)
                                          for b, v in sorted(h.items())} for c, h in hazard.items()},
               trained_sleeps_before_r={c: dict(n=len(v), p50=pct(v, .5), p90=pct(v, .9), mean=round(statistics.mean(v), 2),
                                                share_ge1=round(sum(x >= 1 for x in v) / len(v), 3))
                                        for c, v in timers.items() if v},
               opening_context={c: dict(v) for c, v in ctx.items()})
    (out / "train.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def traces(S, arm):
    root = S / "runs/timing/b19/eval" / arm
    for f in sorted(root.glob("*/*/dump/tsample_c0_r1.0_seed*.jsonl.gz")):
        suite, seed = f.parts[-4], int(f.name.split("seed")[1].split(".")[0])
        with gzip.open(f, "rt") as stream:
            for line in stream:
                yield suite, seed, json.loads(line)


def decode(S, out, tok):
    M = markers(tok)
    report = {}
    for arm, scored in (("timing", "candidate"), ("S", "S")):
        meta = {(r["suite"], r["seed"], r["id"]): r for r in map(json.loads, open(S / f"runs/timing/b19/eval_scores/{scored}.jsonl"))}
        hazard = defaultdict(Counter)
        ctx = Counter()
        late_actions = Counter()
        late_n = Counter()
        open_delay = []
        for suite, seed, d in traces(S, arm):
            m = meta.get((suite, seed, d["spec"]["id"]))
            if m is None:
                continue
            ids, roles, clk = d["ids"], d["roles"], d["clock_at"]
            pol = [a for a in m["policy"] if a["kind"] == "open"]
            if not pol:
                continue
            p = pol[0]["step"]
            main = sorted(a[0] for a in d["arrivals"] if a[1] == 0 and a[0] <= p)
            if not main:
                continue
            start = main[-1]
            first_r = next((i for i, (t, r) in enumerate(zip(ids, roles)) if r == "model" and t == M["r"] and clk[i] >= start), None)
            stop = first_r if first_r is not None else len(ids) - 1
            for i in range(len(ids)):
                if roles[i] != "model" or clk[i] < start or i > stop:
                    continue
                b = bin_of(clk[i] - start)
                hazard[b]["decisions"] += 1
                hazard[b]["opens"] += i == first_r
            if first_r is not None:
                open_delay.append((clk[first_r] - start) / RATE)
                prev = first_r - 1
                ctx[context_of(ids[prev], roles[prev] == "model", M)] += 1
            else:
                ctx["no_opening"] += 1
            if m["too_late"] or not m["openings"]:
                kind = "no_reply" if not m["openings"] else "late"
                late_n[kind] += 1
                for i in range(len(ids)):
                    if roles[i] == "model" and p <= clk[i] and (first_r is None or i < first_r):
                        t = ids[i]
                        a = (f"sleep_{M['sleep'][t]}" if t in M["sleep"] else "think_marker" if t == M["t"]
                             else "end_marker" if t == M["end"] else "text")
                        late_actions[(kind, a)] += 1
        report[arm] = dict(
            hazard={b: dict(v, rate=round(v["opens"] / v["decisions"], 4) if v["decisions"] else None) for b, v in sorted(hazard.items())},
            opening_context=dict(ctx),
            open_delay_s=dict(n=len(open_delay), p50=pct(open_delay, .5), p90=pct(open_delay, .9)),
            late_episodes=dict(late_n),
            actions_after_policy_point={f"{k}|{a}": v for (k, a), v in sorted(late_actions.items())})
    (out / "decode.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def dolly(S, out, tok):
    ctx = {}
    for line in open(S / "runs/timing/b18/replanned/eval_context.jsonl"):
        r = json.loads(line)
        if r["dataset"] == "v2":
            ctx[r["spec"]["id"]] = r["spec"]
    rows, low = {}, []
    for arm, scored in (("timing", "candidate"), ("S", "S")):
        c = defaultdict(Counter)
        for r in map(json.loads, open(S / f"runs/timing/b19/eval_scores/{scored}.jsonl")):
            if r["suite"] != "v2" or r["k0"]:
                continue
            k = len(ctx[r["id"]].get("constraints") or [])
            path = "no_reply" if not r["openings"] else "absorbed" if r["absorbed"] else "after_full_request"
            for key in (f"k{min(k, 3)}|{path}", f"all|{path}", f"k{min(k, 3)}|replied" if r["openings"] else None):
                if key:
                    c[key]["n"] += 1
                    c[key]["strict"] += bool(r["strict"])
            if arm == "timing" and r["openings"] and not r["strict"] and r["seed"] == 0:
                low.append((r["id"], path, k))
        rows[arm] = {k: dict(v, rate=round(v["strict"] / v["n"], 3)) for k, v in sorted(c.items())}
    # 10 low-scoring timing replies (seed 0): constraints + the reply after the first opening
    want = {i for i, _, _ in low[:10]}
    samples = []
    with gzip.open(S / "runs/timing/b19/eval/timing/v2/specs/dump/tsample_c0_r1.0_seed0.jsonl.gz", "rt") as f:
        for line in f:
            d = json.loads(line)
            sid = d["spec"]["id"]
            if sid not in want:
                continue
            ids, roles = d["ids"], d["roles"]
            r_id = tok.convert_tokens_to_ids("<|rt_r|>")
            first = next(i for i, (t, ro) in enumerate(zip(ids, roles)) if ro == "model" and t == r_id)
            reply = tok.decode([t for t, ro in zip(ids[first:], roles[first:]) if ro == "model"])
            path = next(p for i, p, _ in low if i == sid)
            samples.append(dict(id=sid, path=path, constraints=[c["text"] for c in ctx[sid].get("constraints") or []],
                                request=ctx[sid]["text"][:200], reply_tail=reply[-500:], reply_len_chars=len(reply)))
    res = dict(split=rows, samples=samples)
    (out / "dolly.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(rows, indent=1))


def wakes(S, out, tok):
    """The first model decision after each timer wake, after the last main arrival: [r] / sleep_k / think / other,
    by elapsed bin. Training: the B19 export rows (trained decisions only), by row class. Decode: candidate and S
    traces, split by whether the scorer counted the episode late / no-reply."""
    M = markers(tok)

    def act(t):
        return "r" if t == M["r"] else f"sleep_{M['sleep'][t]}" if t in M["sleep"] else "think" if t == M["t"] else "other"
    res = {"train": defaultdict(lambda: defaultdict(Counter)), "decode": {}}
    sleeps_before_r = defaultdict(Counter)
    with open(S / "runs/timing/b19/export/arm_S/train.jsonl") as f:
        for line in f:
            x = json.loads(line)
            ids, mask = x["input_ids"], x["model"]
            cls = row_class(x)
            o = next((i for i, (t, m) in enumerate(zip(ids, mask)) if t == M["r"] and m), None)
            if o is None:
                continue
            last_in = max((i for i in range(o) if ids[i] in M["arrive"]), default=None)
            if last_in is None:
                continue
            clock = 0
            for i in range(last_in + 1, o + 1):
                t = ids[i]
                if t in M["wake"] and i + 1 <= o and mask[i + 1]:
                    res["train"][cls][bin_of(clock)][act(ids[i + 1])] += 1
                if mask[i] or t == M["t"] or t in M["sleep"]:
                    if t in M["sleep"] and mask[i]:
                        sleeps_before_r[cls][M["sleep"][t]] += 1
                    clock += M["sleep"][t] * TICK + 1 if t in M["sleep"] else 1
    for arm, scored in (("timing", "candidate"), ("S", "S")):
        meta = {(r["suite"], r["seed"], r["id"]): r for r in map(json.loads, open(S / f"runs/timing/b19/eval_scores/{scored}.jsonl"))}
        c = defaultdict(lambda: defaultdict(Counter))
        dsleep = Counter()
        for suite, seed, d in traces(S, arm):
            m = meta.get((suite, seed, d["spec"]["id"]))
            pol = [a for a in (m or {}).get("policy", []) if a["kind"] == "open"]
            if not pol:
                continue
            p = pol[0]["step"]
            main = sorted(a[0] for a in d["arrivals"] if a[1] == 0 and a[0] <= p)
            if not main:
                continue
            start, ids, roles, clk = main[-1], d["ids"], d["roles"], d["clock_at"]
            group = "no_reply" if not m["openings"] else "late" if m["too_late"] else "ok"
            for i in range(len(ids) - 1):
                if clk[i] < start:
                    continue
                if roles[i] == "model" and ids[i] == M["r"]:
                    break
                if roles[i] == "model" and ids[i] in M["sleep"]:
                    dsleep[M["sleep"][ids[i]]] += 1
                if roles[i] != "model" and ids[i] in M["wake"] and roles[i + 1] == "model":
                    c[group][bin_of(clk[i] - start)][act(ids[i + 1])] += 1
        res["decode"][arm] = dict(by_group={g: {b: dict(v) for b, v in sorted(h.items())} for g, h in c.items()},
                                  sleep_k=dict(sorted(dsleep.items())))
    res["train"] = {cls: {b: dict(v) for b, v in sorted(h.items())} for cls, h in res["train"].items()}
    res["train_sleep_k_before_r"] = {cls: dict(sorted(v.items())) for cls, v in sleeps_before_r.items()}
    (out / "wakes.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def arm(S, out, tok, name, scored):
    """W1 report items  for one eval arm (dump dir `name`, scorer file `scored`):
    first sleep after the R state, per-wake [r] by bin, latency p50 / p90 per suite (first opening after the last
    main arrival), and post-reply behaviour (after the model's reply ends with <rt_end>, until the next arrival of any
    input: idle sleep_k, and re-openings [r] with no new input)."""
    M = markers(tok)

    def act(t):
        return "r" if t == M["r"] else "sleep" if t in M["sleep"] else "other"
    meta = {(r["suite"], r["seed"], r["id"]): r for r in map(json.loads, open(S / "runs/timing/b19" / scored))}
    first, wake = Counter(), defaultdict(lambda: defaultdict(Counter))
    lat = defaultdict(list)
    post = Counter()
    post_sleep = Counter()
    for suite, seed, d in traces(S, name):
        m = meta.get((suite, seed, d["spec"]["id"]))
        if m is None:
            continue
        ids, roles, clk = d["ids"], d["roles"], d["clock_at"]
        arrivals = sorted(a[0] for a in d["arrivals"])
        pol = [a for a in m["policy"] if a["kind"] == "open"]
        g = "no_reply" if not m["openings"] else "late" if m["too_late"] else "ok"
        if pol:
            p = pol[0]["step"]
            main = sorted(a[0] for a in d["arrivals"] if a[1] == 0 and a[0] <= p)
            if main:
                start = main[-1]
                seen = False
                for i in range(len(ids) - 1):
                    if clk[i] < start:
                        continue
                    if roles[i] == "model" and ids[i] == M["r"]:
                        lat[suite].append((clk[i] - start) / RATE)
                        break
                    if roles[i] == "model" and ids[i] in M["sleep"] and not seen:
                        first[(g, M["sleep"][ids[i]])] += 1
                        seen = True
                    if roles[i] != "model" and ids[i] in M["wake"] and roles[i + 1] == "model":
                        wake[g][bin_of(clk[i] - start)][act(ids[i + 1])] += 1
        # post-reply: each model <rt_end> that closes a reply (an [r] came before it)
        in_reply = False
        for i, (t, r) in enumerate(zip(ids, roles)):
            if r == "model" and t == M["r"]:
                in_reply = True
            elif r == "model" and t == M["end"] and in_reply:
                in_reply = False
                post["replies_closed"] += 1
                nxt = next((a for a in arrivals if a > clk[i]), None)
                reopened = False
                for j in range(i + 1, len(ids)):
                    if nxt is not None and clk[j] >= nxt:
                        break
                    if roles[j] == "model" and ids[j] in M["sleep"]:
                        post_sleep[M["sleep"][ids[j]]] += 1
                    if roles[j] == "model" and ids[j] == M["r"]:
                        reopened = True
                        break
                post["reopened_without_input"] += reopened
    res = dict(arm=name,
               first_sleep_after_R={f"{g}|sleep_{k}": v for (g, k), v in sorted(first.items())},
               wake={g: {b: dict(v) for b, v in sorted(h.items())} for g, h in wake.items()},
               latency={s: dict(n=len(v), p50=pct(v, .5), p90=pct(v, .9)) for s, v in sorted(lat.items())},
               post_reply=dict(post, reopen_rate=round(post["reopened_without_input"] / max(1, post["replies_closed"]), 4),
                               idle_sleep_k=dict(sorted(post_sleep.items()))))
    (out / f"arm_{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["train", "decode", "dolly", "wakes", "splice", "arm"])
    ap.add_argument("--name", default="timing", help="arm: the eval dump directory under runs/timing/b19/eval")
    ap.add_argument("--scored", default="eval_scores/candidate.jsonl", help="arm: scorer file under runs/timing/b19")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=Path, help="training export for the splice histogram")
    a = ap.parse_args()
    if (a.cmd == "splice") != (a.train is not None):
        ap.error("splice requires --train")
    from analysis.exp02 import p3v3_mix_export as v3
    S = Path(rtpaths.root())
    tok = v3.load_tokenizer(S)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "splice":
        from analysis.exp02.mix_export import write_json

        write_json(a.out / "splice_histogram.json", splice_histogram(a.train, tok))
        return
    if a.cmd == "arm":
        arm(S, a.out, tok, a.name, a.scored)
    else:
        {"train": train, "decode": decode, "dolly": dolly, "wakes": wakes}[a.cmd](S, a.out, tok)


if __name__ == "__main__":
    main()
