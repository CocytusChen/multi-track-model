"""CPU extraction of archived null-eligible reads, teacher windows and mix membership."""
from rtstream import paths as rtpaths

from collections import Counter
import gzip
import json
from pathlib import Path
import os

from analysis.exp02 import p3_metrics, timing_eval as ev, timing_policy as policy
from analysis.exp02 import rl_null_mechanism as mech
from rtstream import rl_native_paired as paired

ROOT = Path(rtpaths.root()) / "runs/timing"
OUT = ROOT / "rl_n1d160/diag_null/defs"
DIAG = OUT.parent / "mechanism"
READS = {
    "BT01": "b30/read",
    "A_rqb01": "b35/A_rqb/read_restricted",
    "A_rqb23": "b35/b35h_checks/read_restricted_s23",
    "N1c01": "b38/N1c/read",
    "N1d16001": "b38/N1d160/read",
    "N1d16023": "b38/N1d160/read_exact_s23",
}


def rows(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
        yield from map(json.loads, f)


def write(name, records):
    with (OUT / name).open("w") as f:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=f)


def extract(tok, trace, panel, suite, seed, recorded, context=None, any_anchor=False):
    rl = "episode_end" in trace
    spec = (context or trace)["spec"]
    arrivals = ev.score_arrivals(trace, context) if context else trace["arrivals"]
    end = trace["episode_end"] if rl else trace["clock"]
    if context:
        end = min(end, context["clock"])
    wait = suite == "wait_a"
    if wait:
        states = list(policy.states(spec, arrivals, {}, end=end))
        windows = [(0, s.start, s.stop) for s in states if s.kind == "explicit"]
    else:
        intervals = policy.null_windows(spec, arrivals, end, post_reply_only=not any_anchor)
        windows = [(i, a, min(a + 400, b)) for i, a, b in intervals]
    result = dict(panel=panel, suite=suite, seed=seed, id=spec["id"], src=spec["src"],
                  mode=spec["kind"], remark=spec["wait_cue"] if wait else spec["event_text"],
                  category=spec["wait_cat"] if wait else spec["event_sem"],
                  placement="inside" if wait else spec["event_pos"], windows=windows,
                  recorded=recorded, openings=[])
    if not windows:
        assert not recorded
        if rl:
            assert not trace["terms"]["timing"]["terms"]["null_violation"]["positions"]
        return result
    segments = list(ev.segments(p3_metrics.derive_kinds(trace, tok), tok,
                                opening_positions=set(trace["split"]) if rl else None))
    if rl:
        assert [t for t, _ in segments] == trace["opens"]
    for t, text in segments:
        for event, start, stop in windows:
            if start <= t < stop:
                first = min(a[0] for a in arrivals if a[1] == event) if event else windows[0][1]
                # Use only spoken content before the first remark unit. A reply
                # can straddle a reply_start-anchored event.
                prefix = {k: [v for v, c in zip(trace[k], trace["clock_at"]) if c < first]
                          for k in ("ids", "roles", "clock_at", "kinds")}
                prior = [msg for _, msg in ev.segments(prefix, tok) if msg]
                closed = next((kind == "marker" for kind, role in
                               zip(reversed(prefix["kinds"]), reversed(prefix["roles"]))
                               if role == "model" and kind in ("marker", "reply")), False)
                result["openings"].append(dict(clock=t, task=spec["text"], previous=" ".join(prior),
                                               reply=text, before=first, closed=closed))
                break
    if recorded is not None:
        assert bool(result["openings"]) == recorded, result
    if rl:
        indices = trace["terms"]["timing"]["terms"]["null_violation"]["positions"]
        assert [o["clock"] for o in result["openings"]] == [trace["clock_at"][i] for i in indices]
    return result


def qualification(tok, probes):
    contexts = {(x["dataset"], x["spec"]["id"]): x for x in rows(ROOT / "eval_context.jsonl")}
    for panel, path in READS.items():
        folder = ROOT / path
        recorded = {(x["suite"], x["seed"], x["id"]): x["null_violation"]
                    for x in rows(folder / "vs_timing_w2/candidate.jsonl") if x["null_eligible"]}
        report = mech.read(folder / "vs_timing_w2/report.json")["candidate"]["null_violation"]
        assert len(recorded) == report["n"] == 2824
        assert report["rate"] == sum(recorded.values()) / len(recorded)
        print(panel, sum(recorded.values()), flush=True)
        for suite, seed in sorted({k[:2] for k in recorded}):
            dump, = (folder / "eval" / suite).glob(f"*/dump/tsample_c0_r1.0_seed{seed}.jsonl.gz")
            for trace in rows(dump):
                sid = trace["spec"]["id"]
                key = suite, seed, sid
                if key not in recorded:
                    assert suite == "wait_a" and policy.wait_rule(trace["spec"]) != "A"
                    continue
                context = contexts[suite, sid]
                for field in ("event_text", "wait_cue", "text"):
                    assert trace["spec"].get(field) == context["spec"].get(field)
                yield extract(tok, trace, panel, suite, seed, recorded.pop(key), context)
                if trace["spec"].get("event_pos") == "after_reply":
                    probes.append(extract(tok, trace, panel, suite, seed, None, context, any_anchor=True))
        assert not recorded


def holdout(tok):
    for panel, folder, archive in (("N1d160", mech.MAIN, mech.MAIN / "monitor_0"),
                                   ("ckpt_5", mech.PAIRED, mech.PAIRED)):
        episodes = paired.indexed(rows(archive / "episodes.jsonl"))
        traces = mech.holdout(folder, episodes)
        assert len(traces) == 349
        for (task, sid), x in episodes.items():
            if task == "null":
                yield extract(tok, traces[sid], panel, "RL", 0, x["null_violation"])


def repeated(tok, folder):
    """Optional independent after-reply read completed during the analysis."""
    archive = {(x["step"], x["id"], x["seed"]): x for x in rows(folder / "episodes.jsonl")}
    assert len(archive) == 2 * 86 * 4
    assert {key[2] for key in archive} == set(range(300160, 300164))
    for step, panel in ((0, "N1d160_4"), (5, "ckpt_5_4")):
        worker = folder / f"step_{step}/worker_0"
        for path in sorted(worker.glob("req_*.json")):
            request = mech.read(path)
            traces = mech.read(worker / path.name.replace("req_", "res_"))["results"]
            for trace, keys in zip(traces, request["rng_keys"], strict=True):
                seed = int(keys[0].split("/")[0])
                x = archive.pop((step, trace["spec"]["id"], seed))
                assert keys == [f"{seed}/{x['slot']}", f"{x['content_seed']}/{x['content_slot']}"]
                assert x["placement"] == "after_reply" and x["remark"] == trace["spec"]["event_text"]
                record = extract(tok, trace, panel, "after_reply_4", seed, x["null_violation"])
                assert [(o["clock"], o["reply"]) for o in record["openings"]] == [
                    (o["clock"], o["reply"]) for o in x["openings"]]
                yield record
    assert not archive


def teachers(tok):
    from smodel.joint_head_data import teacher_positions, reconstruct_parents
    source = ROOT / "b30/export_bt4/arm_S"
    examples = [x for x in rows(source / "train.jsonl") if x["task"] == "null"]
    audit = {x["id"]: x for x in mech.read(DIAG / "teacher.json")
             if x["kind"] == "streaming" and x["position"] == "after_reply"}
    bt, records = {}, []
    parents = [x for x in examples if "branch" not in x]
    for sid, trace in teacher_positions(source, parents, tok, mech.Ids.of(tok), lambda t: t):
        spec = trace["spec"]
        bt[sid] = spec["event_text"]
        if sid in audit:
            x = audit.pop(sid)
            result = extract(tok, trace, "teacher", "B30", 0, x["reopened"], any_anchor=True)
            assert x["remark"] == bt[sid]
            assert [o["clock"] for o in result["openings"]] == [h[1] for h in x["hits"] if h[2] < 400]
            records.append(result)
    missing = {x["id"].split("#")[0] for x in examples} - bt.keys()
    fixed = Path(mech.read(source / "manifest.json")["timing_policy"]["source"])
    additional = {sid: raw["spec"]["event_text"]
                  for sid, _, _, raw in reconstruct_parents(fixed, missing, tok)}
    by_parent = {**bt, **additional}
    bt = {x["id"]: by_parent[x["id"].split("#")[0]] for x in examples}
    assert len(bt) == len(examples) == 3573 and not audit
    write("teacher_windows.jsonl", records)
    (OUT / "bt_remarks.json").write_text(json.dumps(bt, ensure_ascii=False))


def mixes():
    bt = mech.read(OUT / "bt_remarks.json")
    roll = {s["id"]: s["event_text"] for s in rows(ROOT / "b31/slice/specs_bt.jsonl") if s["task"] == "null"}
    assert not any(s["task"] == "null" for s in rows(ROOT / "b35/roll/slice/specs_jh.jsonl"))
    mixes = {"BT": Counter(bt.values())}
    for name, file in [("rq_base", "b35/rq_data/base.jsonl.gz"), ("N1d", "b38/N1d/mix.jsonl.gz")]:
        counts, members = Counter(), set()
        prefix = Counter()
        for index, batch in enumerate(rows(ROOT / file)):
            for x in batch if isinstance(batch, list) else [batch]:
                if x["item"].startswith("null/"):
                    members.add((x["kind"], x["id"]))
                    remark = (roll if x["kind"] == "rollout" else bt)[x["id"]]
                    counts[remark] += 1
                    if index < 8 * 160:
                        prefix[remark] += 1
        if name == "rq_base":
            rq = members
        else:
            assert members == rq
            mixes["N1d160"] = prefix
        mixes[name] = counts
    (OUT / "mixes.json").write_text(json.dumps(mixes, indent=2, ensure_ascii=False))


def main():
    if not os.environ.get("RTSTREAM_ROOT"):
        raise ValueError("Set RTSTREAM_ROOT")
    OUT.mkdir(exist_ok=True)
    tok = mech.load_tokenizer(str(ROOT / "b38/N1d160/final"))
    write("holdout.jsonl", holdout(tok))
    probes = []
    write("qualification.jsonl", qualification(tok, probes))
    write("placement_probe.jsonl", probes)
    teachers(tok)
    mixes()
    extra = OUT.parent / "after_reply_cd10687"
    if (extra / "null_seeds.json").is_file():
        write("repeated.jsonl", repeated(tok, extra))


if __name__ == "__main__":
    main()
