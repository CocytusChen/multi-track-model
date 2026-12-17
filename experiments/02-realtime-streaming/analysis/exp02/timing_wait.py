"""Select P3 wait episodes and prepare CPU manifests for wait regeneration."""

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_vllm

import argparse
from collections import Counter, defaultdict, deque
import json
import math
import os
from pathlib import Path
import random

from analysis.exp02 import mix_export as mix, timing_policy as policy
from analysis.exp02.mix_export_eval import load_accepted, question, source_ids
from analysis.exp02.p3v3_mix_gate import REKEYS, REVIEWS, build_eval_index, contamination_hits, load_rekeys
from analysis.exp02.timing_prepare import label_cache, render
from rtstream.p3_wait_pilot import REGISTER_BAD, blocked, checkin_ok, scale_specs
from rtstream.p4_sem import _setup


def valid_wait(ep, rule, *, exact=False):
    window = policy.wait_window(ep["spec"])
    if window is None:
        return False
    start, stop = window
    offsets = [step - start for step in policy.opening_clocks(ep) if start <= step < stop]
    if rule == "A":
        return not offsets
    if len(offsets) != 1 or not ep.get("wait", {}).get("checkin_step"):
        return False
    return (8 * policy.RATE <= offsets[0] <= 10 * policy.RATE
            and (not exact or offsets[0] == ep["spec"].get("timing_checkin_delay")))


def write_sem_labels(specs_path, strict_path, choice_path, output):
    from rtstream.p4_sem import prefixes

    specs = json.loads(specs_path.read_bytes())
    threshold = json.loads(choice_path.read_bytes())["threshold"]
    strict, _ = label_cache(None, [strict_path], threshold=threshold)
    setup = _setup()
    texts, finals = set(), set()
    for spec in specs:
        rendered = prefixes(spec, *setup)
        if not rendered:
            raise ValueError(f"{spec['id']}: wait spec has no input prefixes")
        texts.update(rendered)
        finals.add(rendered[-1])
    labels = {text: text in finals or strict.get(text, -1) >= threshold for text in sorted(texts)}
    output.write_text(json.dumps(labels, ensure_ascii=False) + "\n")
    written = json.loads(output.read_bytes())
    if any(written.get(text) is not True for text in finals):
        raise ValueError(f"{output}: a final wait prefix is missing or false")
    print(json.dumps(dict(specs=len(specs), final_prefixes=len(finals), prefixes=len(written))), flush=True)


def supplement(storage, rt, scale, picks, size, seed, *, checkin_only=False):
    from datasets import Dataset

    pattern = "openai___gsm8k/main/*/*/gsm8k-train.arrow"
    arrows = {p.resolve() for p in rtpaths.datasets_cache(storage).glob(pattern)}
    if len(arrows) != 1:
        raise ValueError(f"Expected one local GSM8K training Arrow file, got {arrows}")
    gsm = [(i, r["question"], r["answer"].rsplit("####", 1)[-1].strip().replace(",", ""))
           for i, r in enumerate(Dataset.from_file(str(arrows.pop())))]
    dolly = list(mix.rows(storage / "data/stage_b/general_train.jsonl"))
    excluded = {r["src"] for r in picks.values()}
    excluded.update(r["src"] for path in (rt / "final_tests").glob("specs_wait*.jsonl") for r in mix.rows(path))
    cues = json.loads((scale / "train_cues.json").read_bytes())
    prefix = "timing_wait_extra" if checkin_only else "timing_wait"
    return scale_specs(dict(gsm8k=gsm, dolly=dolly), cues, excluded, size, seed, prefix, 14,
                       checkin_only=checkin_only)


def select(storage, prep, out, *, extra=(), target=None, seed=policy.SEED, supplement_size=0, additional_checkins=None):
    out.mkdir(parents=True, exist_ok=True)
    rt = storage / "runs/rt_p3"
    scale = rt / "wait_scale2"
    report = json.loads((prep / "train_report.json").read_bytes())
    # If two supplements each have size x, x / (base + 2x) = 0.05.
    base = (report["totals"]["policy_openings"] + report["existing_chat"]
            + sum(row["counts"].get(kind, 0) for row in report.get("branches", [])
                  for kind in ("open_at_branch", "retime_later")))
    target = target if target is not None else round(base / 18)
    threshold = report.get("threshold")
    labels, _ = label_cache(storage, [Path(p) for p in report["updates"]], threshold=threshold)
    setup = _setup()
    index, _ = build_eval_index(storage)
    reviews = load_accepted(REVIEWS)
    rekeys = load_rekeys(REKEYS, reviews)

    def specs(path):
        return json.loads(path.read_bytes())

    picks = {}
    if additional_checkins is not None:
        prior = {row["id"]: row["spec"] for row in mix.rows(additional_checkins / "wait_selection.jsonl")}
        extra_rows = supplement(storage, rt, scale, prior, supplement_size, seed, checkin_only=True)
        mix.write_json(out / "supplement_specs.json", extra_rows)
        picks = {sp["id"]: sp for sp in extra_rows}
    else:
        for path in (scale / "specs_all.json", scale / "specs_B_final.json", *extra):
            for sp in specs(path):
                picks[sp["id"]] = sp
    if supplement_size and additional_checkins is None:
        extra_rows = supplement(storage, rt, scale, picks, supplement_size, seed)
        mix.write_json(out / "supplement_specs.json", extra_rows)
        picks.update((sp["id"], sp) for sp in extra_rows)
    # Prefer the final reader-approved B text. Fill from the earlier P3
    # candidate pool only if its wording passes the same register filter.
    denied = blocked(scale)
    for sid, spec in sorted(picks.items()):
        if policy.wait_rule(spec) == "B" and not spec.get("checkin_text"):
            heard = (spec.get("heard") or "") + " " + (spec.get("wait_cue") or "")
            text = next((t for t in spec.get("checkin_cands", ())
                         if t not in denied and not REGISTER_BAD.search(t) and checkin_ok(t, heard, []) is None), None)
            picks[sid] = dict(spec, checkin_text=text)

    existing = {}
    reuse_paths = sorted(rt.glob("wait_gen_*/kept.jsonl")) + sorted(rt.glob("wait_pilot*/kept.jsonl"))
    for path in reuse_paths if additional_checkins is None else ():
        for ep in mix.rows(path):
            sp = ep["spec"]
            sid, rule = sp["id"], policy.wait_rule(sp)
            if sid not in picks and path.parent.name.startswith("wait_pilot"):
                picks[sid] = sp
            if (sid in picks and sp.get("checkin_text") == picks[sid].get("checkin_text")
                    and valid_wait(ep, rule)):
                existing.setdefault(sid, (path, sp.get("round", 0), sp.get("cand", 0)))

    rng = random.Random(f"timing/wait-select/{seed}")
    order = sorted(picks)
    rng.shuffle(order)
    selected, to_generate, reused, missing_labels = [], [], [], []
    counts, rejected = Counter(), Counter()
    used_sources = set()
    for sid in sorted(order, key=lambda x: (x not in existing, x.startswith("timing_wait_"))):
        spec = picks[sid]
        rule = policy.wait_rule(spec)
        if rule not in ("A", "B"):
            continue
        fresh = sid.startswith("timing_wait_")
        spec = {k: v for k, v in spec.items() if not k.startswith("checkin_cands")}
        if rule == "B" and not fresh and not spec.get("checkin_text"):
            rejected["no_clean_checkin_text"] += 1
            continue
        hits = contamination_hits(index, reviews, sid, "streaming", [question(spec)], source_ids(spec, training=True),
                                  rekeys=rekeys)
        if any(not hit["accepted"] for hit in hits):
            rejected["contamination"] += 1
            continue
        rendered, arrivals, _ = render(spec, setup)
        window = policy.wait_window(rendered)
        if window is None:
            rejected["no_wait_window"] += 1
            continue
        start, stop = window
        if additional_checkins is not None and sentence_type(wait_prefix(rendered, arrivals, start)) is None:
            rejected["unpunctuated_wait_prefix"] += 1
            continue
        target_action = next((a for a in policy.timeline(rendered, arrivals, labels, seed=seed, threshold=threshold)
                              if start <= a.step < stop and a.kind == "checkin"), None)
        if rule == "B":
            state = next((s for s in policy.states(rendered, arrivals, labels, threshold=threshold)
                          if s.start == start and s.stop == stop), None)
            if state is not None and not state.labelled:
                prefix = list(policy.prefixes(rendered["units"]))[state.index]
                missing_labels.append(dict(dataset="wait_train", id=sid, prefix_index=state.index, prefix=prefix))
        if rule == "B" and (target_action is None or stop - target_action.step <= 100):
            rejected["B_respondable_or_silence_too_short"] += 1
            continue
        if counts[rule] >= target or (rule, spec["src"]) in used_sources:
            continue
        used_sources.add((rule, spec["src"]))
        if sid in existing:
            path, rnd, cand = existing[sid]
            reused.append(dict(id=sid, input=str(path), round=rnd, cand=cand))
        else:
            if target_action is not None:
                spec["timing_checkin_delay"] = target_action.step - start
            # Re-render; teacher also records wait_window from its own arrivals.
            to_generate.append({k: v for k, v in spec.items()
                                if k not in ("wait_window", "units", "input_s", "round", "cand")})
        counts[rule] += 1
        selected.append(dict(id=sid, rule=rule, src=spec["src"], reuse=sid in existing,
                             spec=spec, checkin_step=target_action.step if target_action else None))

    mix.write_rows(out / "wait_selection.jsonl", selected)
    mix.write_rows(out / "wait_reuse.jsonl", reused)
    mix.write_json(out / "wait_generate.json", to_generate)
    mix.write_rows(out / "wait_relabel_prefixes.jsonl", missing_labels)
    result = dict(target_each=target, base=base, selected=dict(counts), reused=len(reused), to_generate=len(to_generate),
                  needs_checkin_wording=sum(policy.wait_rule(sp) == "B" and not sp.get("checkin_text") for sp in to_generate),
                  unlabelled_wait_prefixes=len(missing_labels),
                  by_rule={rule: dict(selected=counts[rule], reused=sum(x["rule"] == rule and x["reuse"] for x in selected),
                                      shortfall=target - counts[rule], share=counts[rule] / (base + counts.total()))
                           for rule in ("A", "B")}, rejected=rejected)
    if additional_checkins is not None:
        result.update(prior_selection=str(additional_checkins), supplement_candidates=len(picks))
    mix.write_json(out / "wait_report.json", result)
    print(json.dumps(result), flush=True)


def add_wording(source, out):
    """Run the P3 check-in wording prompt on selected specs before episode generation."""
    from transformers import AutoTokenizer
    from vllm import LLM

    from rtstream.p3_wait_pilot import T8, checkin_candidates

    out.mkdir(parents=True)
    specs = json.loads((source / "wait_generate.json").read_bytes())
    need = [sp for sp in specs if policy.wait_rule(sp) == "B" and not sp.get("checkin_text")]
    if need:
        tok = AutoTokenizer.from_pretrained(T8, **rtpaths.hf_kwargs(T8))
        llm = load_vllm(LLM, T8, gpu_memory_utilization=0.5, max_model_len=4096, seed=1)

        def chat(message):
            return tok.apply_chat_template([dict(role="user", content=message)], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)

        checkin_candidates(llm, chat, need)
    chosen = [sp["checkin_text"] for sp in specs if sp.get("checkin_text")]
    text_by_id = {}
    for sp in need:
        heard = sp["heard"] + " " + (sp.get("wait_cue") or "")
        for text in sp.pop("checkin_cands"):
            if not REGISTER_BAD.search(text) and checkin_ok(text, heard, chosen) is None:
                sp["checkin_text"] = text_by_id[sp["id"]] = text
                chosen.append(text)
                break
    failed = {sp["id"] for sp in need if sp["id"] not in text_by_id}
    selections = list(mix.rows(source / "wait_selection.jsonl"))
    for row in selections:
        if row["id"] in text_by_id:
            row["spec"]["checkin_text"] = text_by_id[row["id"]]
    mix.write_rows(out / "wait_selection.jsonl", (r for r in selections if r["id"] not in failed))
    mix.write_rows(out / "wait_reuse.jsonl", mix.rows(source / "wait_reuse.jsonl"))
    mix.write_json(out / "wait_generate.json", [sp for sp in specs if sp["id"] not in failed])
    mix.write_json(out / "wait_wording_report.json", dict(requested=len(need), failed=sorted(failed)))


def sentence_type(text):
    ending = text.rstrip().rstrip("\"'”’»)]}").rstrip()
    if ending.endswith("?"):
        return "question"
    if ending.endswith((".", "!")):
        return "statement"
    return None


def wait_prefix(spec, arrivals, start):
    index = max(a[2] for a in policy.main_arrivals(arrivals) if a[0] <= start)
    return list(policy.prefixes(spec["units"]))[index]


def pair_contrasts(waits, controls, *, seed=policy.SEED):
    """Use each eligible control once per stratum before reusing controls."""
    pools = defaultdict(list)
    for row in sorted(controls, key=lambda row: row["id"]):
        if row["sentence"] is not None:
            pools[row["task"], row["sentence"]].append(row["id"])
    rng = random.Random(f"timing/wait-contrasts/{seed}")
    for pool in pools.values():
        rng.shuffle(pool)
    pools = {key: deque(pool) for key, pool in pools.items()}
    matched, totals = Counter(), Counter()
    pairs = []
    for row in sorted(waits, key=lambda row: row["id"]):
        key = row["task"], row["sentence"]
        rule = row["rule"]
        totals[rule] += 1
        pool = pools.get(key)
        if pool:
            matched[rule] += 1
            pairs.append(dict(row, contrast_id=pool[0]))
            pool.rotate(-1)
        else:
            pairs.append(dict(row, contrast_id=None, reason="unpunctuated" if key[1] is None else "no_control"))
    return pairs, {rule: dict(total=totals[rule], matched=matched[rule],
                              coverage=matched[rule] / totals[rule] if totals[rule] else None)
                   for rule in ("A", "B")}


def checkin_projection(total, kept, specs, cleaned=None):
    """Estimate added specs when accepted check-ins also grow the mix denominator."""
    extra_rows = max(0, math.ceil((total - 20 * kept) / 19))
    extra_specs = math.ceil(extra_rows * specs / kept)
    cost = extra_specs * 1.25 / 1459
    expected_clean = extra_specs * cleaned / specs if cleaned is not None else None
    return dict(additional_checkins=extra_rows, additional_specs=extra_specs, yield_rate=kept / specs,
                expected_cleaned=expected_clean, gpu_hours=cost * cleaned / specs if cleaned is not None else cost,
                gpu_hours_if_all_clean=cost)


def build_contrasts(export, prep, out, *, seed=policy.SEED, checkin_specs=1460, cleaned_checkins=590):
    """Pair the actual wait rows and actual trained single sleep_5 controls in an export."""
    from analysis.exp02.rl_eot_calibration import rows

    plan = {row["id"]: row for row in mix.rows(prep / "train_plan.jsonl") if row["treatment"] == "retime_later"}
    manifest = json.loads((export / "manifest.json").read_bytes())
    splice = manifest["timing_policy"].get("splice", {})
    variant = splice.get("variant", "earliest")
    mode, share = policy.parse_splice(variant)
    if mode != "sleep5_mix":
        raise ValueError("Matched contrasts require a sleep5_mix export")

    refs = defaultdict(dict)
    for row in mix.rows(export / "selection_ids.jsonl"):
        timing = row.get("timing_policy", {})
        treatment = timing.get("treatment")
        wait = treatment in ("checkin", "explicit_wait")
        sid = row["id"]
        control = (sid in plan and treatment == "retime_later" and timing.get("timers") == [5]
                   and policy.splice_draw(sid, splice["seed"]) < share)
        if not (wait or control):
            continue
        p = row["provenance"]
        path = Path(plan[sid]["input"] if control else row["input"])
        refs[path][p["spec_id"], p["round"], p["cand"]] = sid, treatment

    waits, controls = [], []
    for path, wanted in refs.items():
        for episode in rows(path):
            sp = episode["spec"]
            ref = wanted.pop((sp["id"], sp.get("round", 0), sp.get("cand", 0)), None)
            if ref is None:
                continue
            sid, treatment = ref
            texts = list(policy.prefixes(sp["units"]))
            if treatment == "retime_later":
                if plan[sid]["prefix_index"] == len(texts) - 1:
                    controls.append(dict(id=sid, task=sp["task"], sentence=sentence_type(texts[-1])))
            else:
                start, _ = policy.wait_window(sp)
                waits.append(dict(id=sid, task=sp["task"], rule=policy.wait_rule(sp),
                                  sentence=sentence_type(wait_prefix(sp, episode["arrivals"], start))))
            if not wanted:
                break
        if wanted:
            raise ValueError(f"{path}: missing {len(wanted)} contrast source episodes")
    pairs, coverage = pair_contrasts(waits, controls, seed=seed)
    counts = Counter((row["task"], row["sentence"] or "unpunctuated") for row in controls)
    checkins = coverage["B"]["total"]
    result = dict(variant=variant, seed=seed, coverage=coverage,
                  distinct_controls_used=len({row["contrast_id"] for row in pairs if row["contrast_id"] is not None}),
                  control_strata=[dict(task=task, sentence=sentence, count=n)
                                  for (task, sentence), n in sorted(counts.items())],
                  checkin_projection=checkin_projection(manifest["totals"]["examples"], checkins,
                                                        checkin_specs, cleaned_checkins)
                  if checkins else None)
    out.mkdir(parents=True, exist_ok=True)
    mix.write_rows(out / "wait_contrasts.jsonl", pairs)
    mix.write_json(out / "wait_contrast_report.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prep", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extra-specs", type=Path, action="append", default=[])
    parser.add_argument("--target-each", type=int)
    parser.add_argument("--supplement", type=int, default=0, help="size of CPU P3 wait spec supplement")
    parser.add_argument("--wording-from", type=Path, help="generate missing check-in wording (GPU)")
    parser.add_argument("--contrast-export", type=Path, help="Arm S directory of a sleep5_mix export")
    parser.add_argument("--checkin-specs", type=int, default=1460, help="rule B specs behind the observed yield")
    parser.add_argument("--cleaned-checkins", type=int, default=590,
                        help="rule B episodes counted as cleaned in the measured run")
    parser.add_argument("--additional-checkins-from", type=Path, help="prior wait plan whose sources are excluded")
    args = parser.parse_args()
    if args.contrast_export:
        if (args.prep is None or args.wording_from or args.checkin_specs <= 0
                or not 0 <= args.cleaned_checkins <= args.checkin_specs):
            parser.error("--contrast-export requires --prep and valid rule B spec and cleaned counts")
        build_contrasts(args.contrast_export, args.prep, args.out, checkin_specs=args.checkin_specs,
                        cleaned_checkins=args.cleaned_checkins)
    elif args.wording_from:
        add_wording(args.wording_from, args.out)
    elif args.prep:
        if args.additional_checkins_from and (args.supplement <= 0 or not args.target_each or args.extra_specs):
            parser.error("--additional-checkins-from requires --supplement and --target-each")
        select(Path(rtpaths.root()), args.prep, args.out, extra=args.extra_specs,
               target=args.target_each, supplement_size=args.supplement, additional_checkins=args.additional_checkins_from)
    else:
        parser.error("--prep or --wording-from is required")


if __name__ == "__main__":
    main()
