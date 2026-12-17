"""Extract on-policy rollout specs from the timing mix's source export."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from analysis.exp02.rl_eot_calibration import episode_sources, selected_episodes
from analysis.exp02.timing_prepare import eval_paths

from .p5_pool import Heldout, Item, SFT_EXPORT, clean_spec_question, read_heldout, rows, source_ids

FAMILIES = ("dolly_k0", "dolly_k1plus", "gsm8k", "corr", "null")
SPEC_FIELDS = ("id task kind tier case seed events text gold gold_orig gold_old N N2 event_sem event_pos "
               "event_text event_char src src_item alloc_src base_pool dataset dataset_id source_id gsm8k_idx "
               "constraints filler_until_word detail_text asr_noise asr_probe m_a afterthought_chars horizon_s "
               "null_remark incomplete_request noise_level noise_applied").split()
EVENT_FIELDS = ("kind", "label", "anchor", "offset_s", "text", "response_needed")


def family(spec):
    task = spec["task"]
    if task == "dolly":
        return "dolly_k1plus" if spec.get("constraints") else "dolly_k0"
    return task


def item_for(spec):
    return Item(spec["id"], clean_spec_question(spec), "timing_mix",
                aliases=source_ids(spec, training=True))


def build_pool(specs, heldout, timing_eval):
    pool, excluded, counts = [], Counter(), Counter()
    seen = set()
    for spec in specs:
        key = family(spec)
        if key not in FAMILIES or any(k in spec for k in ("long_wait", "wait_rule", "wait_window", "wait_cat")):
            continue
        if spec.get("incomplete_request") or any(e["label"] in ("checkin", "wait") for e in spec["events"]):
            continue
        if spec["id"] in seen:
            continue
        seen.add(spec["id"])
        matches = heldout.matches(item_for(spec))
        if matches:
            excluded.update(matches)
            continue
        row = {k: spec[k] for k in SPEC_FIELDS if k in spec}
        row["events"] = [{k: e[k] for k in EVENT_FIELDS if k in e} for e in spec["events"]]
        if key == "null" and spec.get("event_pos") == "after_reply":
            # Legacy specs approximate this placement with a delay from reply start.
            # A null-policy window starts after the reply and the remark have both arrived.
            for event in row["events"]:
                if event["anchor"] == "reply_start":
                    event["anchor"] = "reply_end"
        row.update(pool_id=row["id"], pool_cell=key)
        pool.append(row)
        counts[key, row["kind"]] += 1
    pool.sort(key=lambda sp: sp["id"])
    contamination = Counter(suite for row in pool for suite in timing_eval.matches(item_for(row)))
    if contamination:
        raise ValueError(f"Pool overlaps timing eval: {dict(contamination)}")
    by_family = {key: {form: counts[key, form] for form in ("speech", "typing", "paste")} for key in FAMILIES}
    for key, forms in by_family.items():
        if not all(forms.values()) or forms["speech"] <= forms["typing"] + forms["paste"]:
            raise ValueError(f"Timing family {key} needs all forms with a speech majority: {forms}")
    return pool, dict(n_specs=len(pool), counts_by_family=by_family, excluded_by_source=dict(excluded),
                      eval_overlap={name: contamination[name] for name in timing_eval.counts})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(rtpaths.root())
    parser.add_argument("--out", type=Path, default=root / "runs/timing/b22/timing_mix")
    parser.add_argument("--source", type=Path, default=(root / SFT_EXPORT).with_name("train.jsonl"))
    args = parser.parse_args()
    paths = {f"timing_{key}": [path] for key, path in eval_paths(root).items()}
    heldout = read_heldout(root, extra_paths=paths)
    eval_index = Heldout({name: rows(files[0]) for name, files in paths.items()})
    wanted, _, _, _ = episode_sources(args.source, only_tasks={"dolly", "gsm8k", "corr", "null"})
    specs, info = build_pool((ep["spec"] for _, ep, _ in selected_episodes(wanted)), heldout, eval_index)
    info["source"] = str(args.source)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "pool.jsonl").open("x") as stream:
        for spec in specs:
            stream.write(json.dumps(spec, ensure_ascii=False) + "\n")
    (args.out / "pool_info.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
