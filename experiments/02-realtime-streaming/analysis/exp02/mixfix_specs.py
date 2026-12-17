"""Rebuild a seeded, form-stratified share of arm S's general Dolly specs on CPU."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import random

from analysis.exp02 import mix_export as mix, rl_eot_calibration as cal
from rtstream.dolly_eval_v2_specs import split_rounds
from rtstream.p2_build import dolly_fields, spec_flags

SEED = 20261205
FORMS = ("speech", "paste", "typing")
SHARE = 72
# Rendered fields and A3 edits are specific to the original input and rollout.
RUNTIME = {"ref_think", "ref_closed", "input_s", "units", "round", "cand", "asr_noise"}


def quotas(sizes):
    """Round the total to 72% and apportion the residual by largest remainder."""
    numerators = {kind: SHARE * sizes[kind] for kind in FORMS}
    counts = {kind: numerator // 100 for kind, numerator in numerators.items()}
    total = (sum(numerators.values()) + 50) // 100
    priority = sorted(FORMS, key=lambda kind: numerators[kind] % 100, reverse=True)
    for kind in priority[:total - sum(counts.values())]:
        counts[kind] += 1
    return counts


def select(by_kind, seed):
    counts = quotas({kind: len(by_kind[kind]) for kind in FORMS})
    return {kind: random.Random(f"mixfix/specs/{kind}/{seed}").sample(sorted(by_kind[kind]), counts[kind])
            for kind in FORMS}


def rebuild(original, item, request_rounds=None):
    """Replay make_spec's Dolly fields and flags while keeping the original draw."""
    spec = {key: value for key, value in original.items() if key not in RUNTIME}
    if request_rounds is not None:
        item = dict(item, rounds=request_rounds, constraints=[])
    spec.update(dolly_fields(item))
    spec.update(spec_flags(spec, v4=True, v46=True, fmt=False))
    if request_rounds is not None:
        spec.update(rounds=request_rounds, mixfix_from=original["id"])
    return spec


def run(source, general_path, out, seed):
    general = {item["id"]: item for item in mix.rows(general_path)}
    wanted, _, _, _ = cal.episode_sources(source / "train.jsonl", only_tasks={"dolly"})
    all_forms, exclusions, details = Counter(), Counter(), []
    by_kind = defaultdict(dict)
    seen = set()
    for sid, episode, _ in cal.selected_episodes(wanted):
        spec = episode["spec"]
        src = spec.get("src") or ""
        if not src.startswith("general/"):
            exclusions["other_source"] += 1
            continue
        if spec["id"] in seen or sid != spec["id"]:
            raise ValueError(f"Ambiguous source spec for {sid}: {spec['id']}")
        seen.add(spec["id"])
        kind = spec["kind"]
        all_forms[kind] += 1
        item = general.get(src)
        split = split_rounds(item) if item else None
        reason = None
        if not item:
            reason = "missing_general_train_item"
        elif not spec["constraints"]:
            reason = "already_bare"
        elif split is None:
            reason = "unmatched_constraint_rounds"
        if reason:
            exclusions[reason] += 1
            details.append(dict(id=sid, kind=kind, reason=reason))
            continue
        pristine = {key: value for key, value in spec.items() if key not in RUNTIME}
        if rebuild(spec, item) != pristine:
            raise ValueError(f"{sid}: reconstruction with constraints disagrees with the original spec")
        by_kind[kind][sid] = rebuild(spec, item, split[0])
    selected = select(by_kind, seed)
    out.mkdir(parents=True)
    forms = {}
    for kind, ids in selected.items():
        path = out / f"{kind}.jsonl"
        mix.write_rows(path, (by_kind[kind][sid] for sid in ids))
        forms[kind] = dict(source=all_forms[kind], eligible=len(by_kind[kind]), selected=len(ids),
                           share=len(ids) / all_forms[kind] if all_forms[kind] else None,
                           path=str(path), sha256=mix.sha256(path))
    report = dict(source=str(source), general_train=str(general_path), seed=seed, target_share=SHARE / 100,
                  forms=forms, exclusions=dict(exclusions), excluded_general=details,
                  parity=dict(checked=sum(map(len, by_kind.values())), mismatches=0,
                              scope="original spec fields before teacher or ASR rendering"))
    mix.write_json(out / "report.json", report)
    return report


def main():
    storage = Path(rtpaths.root())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=storage / "runs/p3v3/mix_v3/final/arm_S")
    parser.add_argument("--general-train", type=Path, default=storage / "data/stage_b/general_train.jsonl")
    parser.add_argument("--out", type=Path, default=storage / "runs/mixfix/specs")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    report = run(args.source, args.general_train, args.out, args.seed)
    for kind, form in report["forms"].items():
        print(f"{kind}: {form['selected']}/{form['source']}", flush=True)
    print(f"Parity: {report['parity']['checked']} matched, {report['parity']['mismatches']} mismatches")


if __name__ == "__main__":
    main()
