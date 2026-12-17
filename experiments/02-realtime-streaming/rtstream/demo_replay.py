"""Replay a scripted user on the released streaming model's simulated clock.

Run `python -m rtstream.demo_replay --model DIR_OR_HUB_ID --script FILE.json
--seed 0` with the release's vLLM and Transformers environment. Time is
measured in simulated seconds at 50 steps/s. A timer tick is 0.2 s.

A script is a JSON list of arriving units, for example
`[{"t": 0.3, "text": "Um,"}, {"t": 1.16, "text": " what is seven plus five?"}]`.
Times are nonnegative and nondecreasing. Text is concatenated verbatim,
including spaces. A unit may be a word, a fragment or a whole phrase. The
last unit ends the turn. Gaps between times represent silence.

For reply-relative user speech, append events after the main units. These
use the episode machine's event fields, with text units in place of IDs:
`{"kind": "backchannel", "anchor": "reply_start", "offset_s": 0.4,
"units": [{"t": 0, "text": "Mm-hmm."}]}`. Each event has its own unit clock.
Anchors are reply_start, input_end and reply_end. A follow-up can set
`"response_needed": true` to use the gate's follow-up termination rules.
A single P2 evaluation spec object from threshold_eval also works directly
with the gate's normal arrival data and Punkt setup.

The demo uses the B3 final wait_c/check-in gate protocol (native tsample,
exact_r, greedy content). The timeline shows the actual insertions and model
segments. --out writes one raw episode record with token IDs, roles and steps.
--dry-run prints settings, prompt IDs and all planned unit IDs. Event steps
are relative until the model reaches their anchor. Dry runs skip --out.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import groupby
import json
import math
import os
from pathlib import Path

from . import arrival
from .checkpoint import check_rope_theta, checkpoint_options
from .decode_mode import requested_mode
from .drivers.common import Plan, plan_arrivals, plan_event
from .drivers.event import engine_options
from .format import BASE_VOCAB, ENV, Ids, MARKERS, SPELLING
from .machine import _ceil_step, make_event, schedule
from .paths import hf_kwargs
from .stable_tok import StableTokenizer, StableTokenizerError


# scripts/build3_candidate_read.sh: read_env and the wait_c/checkin decode calls.
DECODE_ENV = {
    "RT_SENT": "punkt",
    "RT_NOW_THINK": "1",
    "RT_STEP_TOPK": "20",
    "RT_CONTENT_T": "0",
    "RT_EXACT_R": "1",
}
RULE, REPLY_TEMPERATURE, GPU_MEMORY = "tsample", 1.0, 0.5


def seconds(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite nonnegative number of seconds")
    return value


def user_units(rows, label):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} must contain at least one unit")
    units = []
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.keys() != {"t", "text"}:
            raise ValueError(f"{label} unit {i} must have t and text fields")
        t = seconds(row["t"], f"{label} unit {i} t")
        txt = row["text"]
        if not isinstance(txt, str) or not txt:
            raise ValueError(f"{label} unit {i} text must be a nonempty string")
        if units and t < units[-1][0]:
            raise ValueError(f"{label} times must be nondecreasing (unit {i})")
        units.append((t, txt, arrival.sentence_final(txt)))
    return arrival.finalize_units(units, round_times=False)


def parse_script(data):
    if not isinstance(data, list):
        raise ValueError("the script must be a list of user units and optional events, or one P2 spec")
    main, events = [], []
    for row in data:
        if isinstance(row, dict) and "anchor" in row:
            events.append(row)
        elif events:
            raise ValueError("place the main user units before reply-relative events")
        else:
            main.append(row)
    units = user_units(main, "main input")
    parsed = []
    for i, event in enumerate(events, 1):
        if not {"kind", "anchor", "offset_s", "units"} <= event.keys() <= {
            "kind", "label", "anchor", "offset_s", "units", "response_needed"
        }:
            raise ValueError(f"event {i} requires kind, anchor, offset_s and units")
        anchor, kind = event["anchor"], event["kind"]
        if anchor not in ("reply_start", "input_end", "reply_end"):
            raise ValueError(f"event {i} has an invalid anchor")
        label = event.get("label", kind)
        if not all(isinstance(s, str) and s for s in (kind, label)):
            raise ValueError(f"event {i} kind and label must be nonempty strings")
        response_needed = event.get("response_needed", False)
        if type(response_needed) is not bool:
            raise ValueError(f"event {i} response_needed must be a boolean")
        offset = seconds(event["offset_s"], f"event {i} offset_s")
        parsed.append((kind, label, anchor, offset, user_units(event["units"], f"event {i}"), response_needed))
    return units, parsed


def build_plan(data, tok, ids):
    from .p2_build import DEFAULT_HORIZON_S, PROMPT, R

    stok = StableTokenizer(tok)
    if isinstance(data, dict):
        from .eval.threshold_eval import plans_for

        try:
            return plans_for([data], tok, ids, stok)[0]
        except KeyError as exc:
            raise ValueError(f"invalid P2 spec field or value: {exc}") from exc

    units, events = parse_script(data)
    arrivals = schedule(units, stok, R)
    planned_events = []
    for kind, label, anchor, offset, event_units, response_needed in events:
        event = make_event(kind, label, anchor, offset, event_units, stok)
        event.response_needed = response_needed
        planned_events.append(plan_event(event))
    return Plan(prompt=tok.encode(PROMPT, add_special_tokens=False), arrivals=plan_arrivals(arrivals),
                t_max=int((units[-1].t + DEFAULT_HORIZON_S) * R), events=planned_events, r=R)


def load_model_files(model):
    from transformers import AutoConfig, AutoTokenizer

    options = hf_kwargs(model)
    config = AutoConfig.from_pretrained(model, **options, **checkpoint_options(model))
    rope_theta = check_rope_theta(model, config, **options)
    if rope_theta is None:
        raise ValueError("the checkpoint must declare a verifiable RoPE base")
    tok = AutoTokenizer.from_pretrained(model, use_fast=True, **options, **checkpoint_options(model, tokenizer=True))
    if not tok.is_fast:
        raise ValueError("the checkpoint must provide a fast tokenizer")
    vocab = tok.get_vocab()
    if [vocab.get(marker) for marker in MARKERS] != list(range(BASE_VOCAB, BASE_VOCAB + len(MARKERS))):
        raise ValueError("the checkpoint tokenizer must contain the release's streaming markers")
    ids = Ids.of(tok)
    if ids.ts_cont is not None or ids.ts_end is not None:
        raise ValueError("the B3 final release uses a tokenizer without turn-state markers")
    return tok, ids, rope_theta


def settings_for(model, seed, ids, rope_theta, plan):
    from .drivers.steprule import content_temperature, score_options

    return dict(model=model, decode_mode=requested_mode(), content_draw=os.environ.get("RT_CONTENT_DRAW", "topk_redraw"),
                rule=RULE, reply_temperature=REPLY_TEMPERATURE,
                content_temperature=content_temperature(), rule_seed=seed, seed_slot=0,
                engine=engine_options(ids, gpu_mem=GPU_MEMORY, seed=seed), rope_theta=rope_theta,
                now_think=plan.machine(ids).now_think, **score_options())


def print_plan(plan, tok, settings):
    print("Settings", json.dumps(settings, ensure_ascii=False))
    print(f"Clock {plan.r:g} steps/s, horizon {plan.t_max / plan.r:.2f} s (step {plan.t_max})")
    print(f"Prompt step=0 ids={plan.prompt}")

    def show(step, token_ids, end, onset, *, relative=""):
        text = json.dumps(tok.decode(token_ids), ensure_ascii=False)
        print(f"{relative}{step / plan.r:6.2f} s  user  step={step} onset={onset} "
              f"ids={token_ids} turn_end={end} text={text}")

    for row in plan.arrivals:
        show(*row[:4])
    for i, event in enumerate(plan.events, 1):
        offset = _ceil_step(event["offset_s"], plan.r)
        print(f"Event {i} {event['kind']} at {event['anchor']} + {offset} steps "
              f"({offset / plan.r:.2f} s), units relative to event start")
        for t, token_ids, end, onset in event["units"]:
            show(_ceil_step(t, plan.r), token_ids, end, _ceil_step(onset, plan.r), relative="  +")


def timeline_rows(machine, tok):
    """Group contiguous content while keeping each mode change and clock cue visible."""
    ids, tl = machine.ids, machine.tl
    markers = dict(zip(tok.convert_tokens_to_ids(MARKERS), map(SPELLING.__getitem__, MARKERS)))
    sleep = {ids.sleep, *ids.sleep_k.values()}
    wake, now, incoming = (set(d.values()) for d in (ids.wake_k, ids.now_s, ids.in_d))
    mode = "think"

    def stream_tokens():
        nonlocal mode
        for pos in range(tl.prompt_len, len(tl.ids)):
            tid, role = tl.ids[pos], tl.roles[pos]
            if role == ENV:
                stream = "wake" if tid in wake else "now" if tid in now else "user"
            else:
                if tid == ids.r:
                    mode = "reply"
                elif tid == ids.t:
                    mode = "think"
                stream = "sleep" if tid in sleep else mode
                if tid in sleep or tid == ids.end:
                    mode = "think"
            yield (stream, pos if tid in markers else None), pos, tid

    for (stream, marker_pos), entries in groupby(stream_tokens(), key=lambda entry: entry[0]):
        group = list(entries)
        token_ids = [entry[2] for entry in group]
        if marker_pos is not None and token_ids[0] in incoming:
            continue
        text = tok.decode(token_ids) if marker_pos is None else markers[token_ids[0]]
        yield tl.clock_at[group[0][1]] / machine.r, stream, text


def raw_record(result, settings):
    m, tl = result.machine, result.machine.tl
    return dict(settings=settings, ids=tl.ids, roles=tl.roles, clock_at=tl.clock_at, events=tl.events,
                clock=tl.clock, prompt_len=tl.prompt_len, input_end=m.input_end, done=m.done, fired=m.fired,
                arrivals=[asdict(a) for a in m.arrivals], rule_log=result.rule_log)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="released model directory or Hub ID")
    ap.add_argument("--script", required=True, type=Path, help="JSON arrival script")
    ap.add_argument("--seed", type=int, default=0, help="engine and opening seed (default: 0)")
    ap.add_argument("--out", type=Path, help="optional raw episode JSONL (new file)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and settings without loading weights")
    args = ap.parse_args(argv)

    # Match the gate's clean RT environment without changing the caller's device selection or cache locations.
    for key in list(os.environ):
        if key.startswith("RT_"):
            del os.environ[key]
    os.environ.update(DECODE_ENV)
    os.environ.setdefault("VLLM_LOGGING_STREAM", "ext://sys.stderr")

    try:
        data = json.loads(args.script.read_text(encoding="utf-8"))
        tok, ids, rope_theta = load_model_files(args.model)
        plan = build_plan(data, tok, ids)
        settings = settings_for(args.model, args.seed, ids, rope_theta, plan)
        if args.dry_run:
            print_plan(plan, tok, settings)
            return

        if args.out and (args.out.exists() or args.out.is_symlink()):
            raise FileExistsError(f"output already exists: {args.out}")
        from .drivers.steprule import StepRuleDriver

        driver = StepRuleDriver(args.model, tok, ids, gpu_mem=GPU_MEMORY, seed=args.seed)
        result, = driver.run([plan], RULE, REPLY_TEMPERATURE, seed=args.seed)
        for t, stream, text in timeline_rows(result.machine, tok):
            text = text.rstrip().replace("\n", "\n" + " " * 17)
            print(f"{t:6.2f} s  {stream:5}  {text}")
        if args.out:
            with args.out.open("x", encoding="utf-8") as file:
                file.write(json.dumps(raw_record(result, settings), ensure_ascii=False) + "\n")
    except (OSError, ValueError, OverflowError, StableTokenizerError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
