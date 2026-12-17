"""Threshold decoding evaluation (prepared for P3): run a model on P2 specs with greedy decoding and
with threshold decoding at tau in {0.1, 0.2, 0.3, 0.5} (rtstream.drivers.threshold), and report per task:
  no_reply      share of episodes in which the model never opens
  interrupted   share in which a reply starts before the main input has ended
  latency       first reply token after the main input's true end, minus that end (s; median / p90)
  decisions     decision points and the share that opened
Specs and episode plans are p2_build's (same arrival model and prompt), so P2 data and evaluation share one setup.
Usage (vLLM venv, one GPU): PYTHONPATH=. python -m rtstream.eval.threshold_eval --model DIR [--per_task 25]
    [--taus none,0.1,0.2,0.3,0.5] [--seed 101] [--out OUT.json]
    P3 (held-out): --specs runs/rt_p3/eval_specs/specs.jsonl [--sweep] [--items N] [--dump DIR]
"""

from __future__ import annotations

from rtstream import paths as rtpaths

import argparse
import json
import os
from pathlib import Path
import random
import statistics

S = rtpaths.root()
TASKS = ("gsm8k", "corr", "null", "dolly")


def plans_for(specs, tok, I, stok, pause_windows=None, *, prepared_specs=None, max_model_tokens=0,
              export_records=None):
    from ..arrival import sentence_final
    from ..drivers.common import Plan, plan_arrivals, plan_event
    from ..p2_build import episode
    out = []
    for sp in specs:
        e = episode(sp, tok, I, stok)
        m = e.m
        spec, arrivals, t_max = e.spec, plan_arrivals(m.arrivals), m.t_max
        if export_records is not None:
            record = export_records[sp["id"]]
            arrivals = record["arrivals"]
            recorded = record["spec"]
            units = recorded["units"]
            spec = dict(spec, units=units, main_input_text="".join(u[1] for u in units))
            for key in ("text", "asr_noise", "input_s"):
                if key in recorded:
                    spec[key] = recorded[key]
                else:
                    spec.pop(key, None)
            if "wait_window" in recorded:
                spec["wait_window"] = recorded["wait_window"]
            t_max += arrivals[-1][0] - m.main_last
        if pause_windows is not None and spec.get("pause_probe_window"):
            pause_windows[sp["id"]] = spec["pause_probe_window"]
        if prepared_specs is not None:
            prepared_specs.append(spec)
        out.append(Plan(prompt=list(m.tl.ids[:m.tl.prompt_len]), arrivals=arrivals, t_max=t_max,
                        events=[plan_event(ev) for ev in m.events], r=m.r, max_model_tokens=max_model_tokens,
                        sentence_final_units=tuple(i for i, unit in enumerate(spec["units"]) if sentence_final(unit[1]))))
    return out


def recorded_main(machine):
    return [(a.step, a.ids, a.turn_end, a.onset, a.idx) for a in machine.arrivals if a.utt == 0]


def ood_seed_slots(specs):
    """Keep the per-episode opening RNG index of the original baseline batch."""
    if not any("ood_probe" in sp for sp in specs):
        return None
    if any("ood_probe" not in sp for sp in specs):
        raise ValueError("Run OOD probes separately from unperturbed specs")
    root = os.path.join(S, "runs", "rt_p3")
    base_inputs = {
        "null": "null_remarks_checked/specs_null_heldout.jsonl",
        "sweep": "eval_specs/specs.jsonl",
    }
    slots = {}
    for group, path in base_inputs.items():
        with open(os.path.join(root, path)) as stream:
            rows = [json.loads(line) for line in stream]
        paired = rows if group == "null" else [sp for sp in rows if sp.get("sweep")]
        slots.update({sp["id"]: j for j, sp in enumerate(paired)})
    return [slots[sp["id"]] for sp in specs]


def q(v, f):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(f * (len(v) - 1)))], 2) if v else None


def summarize(specs, results, I):
    by = {t: [] for t in TASKS}
    for sp, r in zip(specs, results):
        m = r.machine
        main_last = max(a.step for a in m.arrivals if a.utt == 0)
        replies = [c for t, role, c in zip(m.tl.ids, m.tl.roles, m.tl.clock_at) if role == "model" and t == I.r]
        first_after = next((c for c in replies if m.input_end is not None and c >= m.input_end), None)
        by.setdefault(sp["task"], []).append(dict(no_reply=not replies, interrupted=bool(replies) and replies[0] < main_last,
                                   latency=(first_after - m.input_end) / m.r if first_after is not None else None,
                                   decisions=len(getattr(r, "decisions", [])),
                                   opened=sum(1 for _, _, o in getattr(r, "decisions", []) if o)))
    out = {}
    for t, xs in by.items():
        if not xs:
            continue
        lat = [x["latency"] for x in xs if x["latency"] is not None]
        dec = sum(x["decisions"] for x in xs)
        out[t] = dict(n=len(xs), no_reply_pct=round(100 * statistics.mean(x["no_reply"] for x in xs), 1),
                      interrupted_pct=round(100 * statistics.mean(x["interrupted"] for x in xs), 1),
                      latency_median_s=q(lat, .5), latency_p90_s=q(lat, .9), decision_points=dec,
                      opened_share=round(sum(x["opened"] for x in xs) / dec, 3) if dec else None)
    return out


def rule_name(rule, tau, seed):
    if rule == "tsample":
        return f"tsample_c{os.environ.get('RT_CONTENT_T', '1.0')}_r{tau}_seed{seed}"
    return f"{rule}{tau}" + (f"_seed{seed}" if rule == "sample" else "")


def main(*, progress=None):
    from transformers import AutoTokenizer

    from ..drivers.threshold import ThresholdDriver
    from ..format import Ids, extend_tokenizer, extend_tokenizer_ts, has_turnstate_tokenizer
    from ..p2_build import make_spec, sources
    from ..stable_tok import StableTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--per_task", type=int, default=25)
    ap.add_argument("--taus", default="none,0.1,0.2,0.3,0.5")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--rule_max_model_len", type=int, help="Override the step-rule driver context length")
    ap.add_argument("--gpu_mem", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--specs", default=None, help="P3: held-out specs (rtstream.p3_eval_specs); replaces --per_task")
    ap.add_argument("--arrivals-from-export", type=Path, metavar="EXPORT_DIR", action="extend", nargs="+",
                    help="use recorded main input from exactly one eligible export row per spec")
    ap.add_argument("--items", type=int, default=None, help="with --specs: at most this many items per task")
    ap.add_argument("--sweep", action="store_true", help="with --specs: only the sweep items (first 100 per task)")
    ap.add_argument("--dump", default=None, help="write every episode (DIR/<run>.jsonl) for offline metrics")
    ap.add_argument("--rule", default=None, choices=["anystep", "sample", "hazard", "hazard_act", "window", "timenorm", "tsample"],
                    help="P3 : an opening rule checked at every step (rtstream.drivers.steprule); "
                         "--taus then lists the rule's parameter values")
    ap.add_argument("--rule_seed", type=int, default=0)
    ap.add_argument("--sample_t", type=float, default=None,
                    help="P4 step-0 check: full sampling at this temperature for every token (the RL rollout policy; "
                         "the event driver, no rule); --taus is ignored, one run per --seed")
    ap.add_argument("--tasks", default=None, help="with --specs: only these tasks (comma list)")
    a = ap.parse_args()
    if a.arrivals_from_export is not None and not a.specs:
        ap.error("--arrivals-from-export requires --specs")
    # Native callers outside the checkpoint launcher can also switch decode modes.
    protect = a.rule is not None and a.sample_t is None
    if protect:
        targets = [Path(a.out)] if a.out else []
        if a.dump:
            for tv in a.taus.split(","):
                name = rule_name(a.rule, None if tv == "none" else float(tv), a.rule_seed)
                targets.append(Path(a.dump) / f"{name}.jsonl.gz")
        for path in targets:
            if path.exists() or path.is_symlink():
                ap.error(f"Refusing to overwrite existing decode output {path}")
    tok = extend_tokenizer(AutoTokenizer.from_pretrained(os.environ.get("RT_MODEL", f"{S}/runs/rt_base_markers")))
    # Eval wrappers can pin the legacy tokenizer for prompt rendering. Read the checkpoint's marker registration.
    if has_turnstate_tokenizer(a.model):
        extend_tokenizer_ts(tok)
    I = Ids.of(tok)
    stok = StableTokenizer(tok)
    if a.specs:
        specs = [json.loads(l) for l in open(a.specs)]
        if a.sweep:
            specs = [sp for sp in specs if sp.get("sweep")]
        if a.items is not None:
            specs = [sp for sp in specs if int(sp["id"].split("/")[1]) < a.items]
        if a.tasks:
            specs = [sp for sp in specs if sp["task"] in a.tasks.split(",")]
    else:
        src = sources(a.seed)
        rng = random.Random(a.seed)
        specs = [make_spec(t, src[t][k], rng, k) for t in TASKS for k in range(a.per_task)]
    ood_slots = ood_seed_slots(specs)
    if ood_slots is not None and a.rule != "tsample":
        ap.error("OOD specs require the paired tsample rule")
    seed_slots = ood_slots
    if a.rule == "tsample" and any("tsample_seed_slot" in sp for sp in specs):
        if ood_slots is not None or not all("tsample_seed_slot" in sp for sp in specs):
            ap.error("tsample_seed_slot must be set on every spec in a non-OOD run")
        seed_slots = [sp["tsample_seed_slot"] for sp in specs]
    pause_windows = {}
    export_records, prepared = None, None
    if a.arrivals_from_export is not None:
        from analysis.exp02.timing_dagger import resolve_export_records

        if not specs:
            ap.error("no specs selected for export arrival resolution")
        export_records = resolve_export_records(a.arrivals_from_export, {sp["id"] for sp in specs}, I, tok=tok)
        prepared = []
    plans = plans_for(specs, tok, I, stok, pause_windows if ood_slots is not None else None,
                      prepared_specs=prepared, export_records=export_records)
    if a.sample_t is not None:
        from ..drivers.event import EventDriver
        drv = EventDriver(a.model, tok, I, gpu_mem=a.gpu_mem, seed=a.seed)
        a.taus = "none"
    elif a.rule:
        from ..drivers.steprule import StepRuleDriver
        kwargs = dict(max_model_len=a.rule_max_model_len) if a.rule_max_model_len else {}
        drv = StepRuleDriver(a.model, tok, I, gpu_mem=a.gpu_mem, seed=a.seed, **kwargs)
    else:
        drv = ThresholdDriver(a.model, tok, I, gpu_mem=a.gpu_mem, seed=a.seed)
    out = dict(model=a.model, per_task=a.per_task, seed=a.seed, runs={})
    if export_records is not None:
        paths = list(map(str, a.arrivals_from_export))
        out.update(arrivals_from_export=paths[0] if len(paths) == 1 else paths, arrival_export_skipped={})
    for tv in a.taus.split(","):
        tau = None if tv == "none" else float(tv)
        if a.sample_t is not None:
            res = drv.run(plans, temperature=a.sample_t)
            name = f"sampleT{a.sample_t}_seed{a.seed}"
        elif a.rule:
            res = drv.run(plans, a.rule, tau, seed=a.rule_seed, seed_slots=seed_slots,
                          **({"progress": progress} if progress else {}))
            name = rule_name(a.rule, tau, a.rule_seed)
        else:
            res = drv.run(plans, temperature=0.0, tau=tau)
            name = "greedy" if tau is None else f"tau{tau}"
        out["runs"][name] = summarize(specs, res, I)
        if a.rule:
            out["runs"][name]["rule_steps"] = sum(r.rule_log["steps"] for r in res)
            out["runs"][name]["rule_misses"] = sum(r.rule_log["misses"] for r in res)
        if a.dump:
            os.makedirs(a.dump, exist_ok=True)
            import gzip                                   # dumps compressed (disk)
            with gzip.open(os.path.join(a.dump, f"{name}.jsonl.gz"), "xt" if protect else "wt") as fo:
                for i, (sp, r) in enumerate(zip(specs, res)):
                    m = r.machine
                    row = dict(
                        spec=sp, ids=m.tl.ids, roles=m.tl.roles, clock_at=m.tl.clock_at, events=m.tl.events,
                        clock=m.tl.clock, prompt_len=m.tl.prompt_len, input_end=m.input_end, done=m.done,
                        arrivals=[(x.step, x.utt, x.idx, len(x.ids), x.onset) for x in m.arrivals],
                        barge_in=m.barge_in_tokens(), barge_in_onset=m.barge_in_tokens(onset=True),
                        decisions=getattr(r, "decisions", []), rule_log=getattr(r, "rule_log", None))
                    if I.judgements:
                        row.update(judgements=m.judgements, ts_greedy=a.rule == "tsample"
                                   and os.environ.get("RT_TS_GREEDY") == "1")
                    if prepared is not None:
                        row.update(spec=prepared[i], fired=m.fired, main_arrivals=recorded_main(m))
                    if ood_slots is not None:
                        row["ood_eval"] = dict(model=a.model, rule=a.rule, rule_param=tau, rule_seed=a.rule_seed,
                                               content_temperature=os.environ.get("RT_CONTENT_T", "1.0"),
                                               seed_slot=seed_slots[i])
                        if sp["id"] in pause_windows:
                            from ..ood_pause import window_steps

                            window = pause_windows[sp["id"]]
                            start, end = window_steps(row["arrivals"], window["unit_indices"])
                            row["pause_probe_window"] = dict(window, start_step=start, end_step=end)
                    fo.write(json.dumps(row) + "\n")
        print(name, json.dumps(out["runs"][name]), flush=True)
    if a.out:
        with open(a.out, "x" if protect else "w") as summary:
            json.dump(out, summary, indent=1)


if __name__ == "__main__":
    main()
