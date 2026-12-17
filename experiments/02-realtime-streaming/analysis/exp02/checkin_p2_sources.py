"""Rejoin the read-only frozen epochs to their original clocks, units and user text."""
from rtstream import paths as rtpaths

import os
from pathlib import Path

from analysis.exp02 import decision_head as h0, timing_dagger as td
from analysis.exp02.rl_eot_calibration import rows
from analysis.exp02.mix_export_eval import chat_question
from smodel import joint_head_data as data, joint_head_restricted as rq


def replay_sources(timing, tok, markers, collection):
    path = timing / "b38/N1d/mix.jsonl.gz"
    keys = {(r["kind"], r["id"]) for b in rows(path) for r in b}
    chats = {r["id"]: r for r in rows(timing / "b30/export_bt4/arm_S/chat.jsonl") if ("chat", r["id"]) in keys}
    for key, task, trace in data.source_traces(timing, keys.copy(), tok, markers, collection):
        keys.remove(key)
        if trace is None:
            ex = chats[key[1]]
            trace = dict(ids=ex["input_ids"], spec=dict(id=key[1], task=task, text=chat_question(ex, tok)))
        else:
            trace = {k: trace[k] for k in ("spec", "ids", "roles", "clock_at", "clock", "prompt_len", "arrivals")}
        yield key, trace
    if keys:
        raise ValueError(f"Missing {len(keys)} N1d sources")


def wait_sources(timing, tok, markers):
    source = timing / "b36/export_bt4w/arm_S"
    ids = set(h0.read_json(source / "manifest.json")["timing_policy"]["added"])
    for sid, ex, receipt, raw in data.reconstruct_parents(source, ids, tok):
        tokens, arrivals, end = td.export_tokens(ex, receipt, raw, markers)
        trace = data.make_trace(raw["spec"], ex["prompt_len"], tokens, arrivals, end)
        if sid != trace["spec"]["id"] or ex["provenance"]["source"] != "p3_wait":
            raise ValueError(sid)
        yield trace, data.teacher_row(ex, []), ex["timing_policy"]["checkin"]


def prepare(timing):
    scratch = timing / "checkin_p2/build/scratch"
    tok, markers, _, _, collection = rq.position_inputs(timing)
    h0.save_positions_manifest(scratch / "wait.jsonl.gz", wait_sources(timing, tok, markers))
    print("Rejoined B36", flush=True)
    h0.save_positions_manifest(scratch / "sources.jsonl.gz", replay_sources(timing, tok, markers, collection))
    print("Rejoined N1d", flush=True)


if __name__ == "__main__":
    prepare(Path(rtpaths.root()) / "runs/timing")
