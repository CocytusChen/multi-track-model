"""Audit the survival terms actually attached to recorded [r] steps in the B35d epoch."""
from rtstream import paths as rtpaths

from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np

from analysis.exp02 import decision_head as h0, decision_head_h1b as capped
from analysis.exp02.decision_head_h1 import MASKED, TARGETS, contexts
from smodel import joint_head_data as data, joint_head_native as native, joint_head_restricted as rq

MIXES = ("A_rqb", "N1/N1c")
KINDS = ("streaming", "branch", "chat", "rollout")
TASKS = ("lmath", "gsm8k", "other")
CONTEXTS = ("within", "new_input", "initial")
FIELDS = ("positions", "survive", "event", "masked", "excluded", "probes", "episodes", "open_episodes",
          "opens", "open_survive", "open_event", "open_masked", "open_excluded", "open_ce")


def effective_targets(positions):
    """Apply the training cap and weight within each original episode, before stratification."""
    groups = defaultdict(list)
    result = {}
    for pos in positions:
        if pos[2] == MASKED:
            result[pos[0]] = "masked"
        else:
            groups[pos[1]].append(pos)
    for group in groups.values():
        indices, _, target, window, elapsed = np.asarray(group, dtype=np.int64).T
        survive, windows, overdue, weight = capped.capped_targets(target, window, elapsed)
        labels = np.where(survive, "survive", "masked")
        for steps in windows:
            labels[steps] = "event"
        labels[overdue[np.broadcast_to(weight, overdue.shape) > 0]] = "event"
        result.update(zip(indices.tolist(), labels.tolist(), strict=True))
    if len(result) != len(positions):
        raise ValueError("Duplicate decision index")
    return result


def count_row(positions, lookup, labels, reply_id):
    counts = defaultdict(Counter)
    episodes, opened = defaultdict(set), defaultdict(set)
    effective = effective_targets(positions)
    for i, episode, target, _, _ in positions:
        ctx, probe, expected, _ = lookup[i]
        if expected != episode:
            raise ValueError(f"Wrong episode at {i}")
        episodes[ctx].add(episode)
        c = counts[ctx]
        c["positions"] += 1
        c[effective[i]] += 1
        c["raw_" + TARGETS[target]] += 1
        c["probes"] += probe
    for i, (ctx, _, episode, opening) in lookup.items():
        c = counts[ctx]
        if i not in effective:
            c["excluded"] += 1
        if opening:
            opened[ctx].add(episode)
            c["opens"] += 1
            c["open_" + effective.get(i, "excluded")] += 1
            c["open_ce"] += labels[i - 1] == reply_id
    for ctx, c in counts.items():
        c["episodes"] = len(episodes[ctx])
        c["open_episodes"] = len(opened[ctx])
    return counts


def audit(timing):
    tok, markers, _, positions_for, collection = rq.position_inputs(timing)
    if h0.sha256(timing / "b34/positions.jsonl.gz") != collection["manifest_sha256"]:
        raise ValueError("B34 manifest changed")
    restricted, _, ref = native.checked_mix(timing, "A_rqb")
    full, _, stats = native.checked_mix(timing, "A_mixu")
    pending, repeats = {}, Counter()
    for rb, fb in zip(restricted, full, strict=True):
        for r, f in zip(rb, fb, strict=True):
            key = r["kind"], r["id"]
            if key != (f["kind"], f["id"]):
                raise ValueError("Mix order mismatch")
            # replace_halves reuses the same row for repeated draws.
            if key in pending and pending[key][1] is not f:
                raise ValueError(f"Unexpected repeat for {key}")
            pending[key] = r, f
            repeats[key] += 1
    counts = {name: {f"{k}/{t}": dict(rows=0, **{c: Counter() for c in CONTEXTS})
                     for k in KINDS for t in TASKS} for name in MIXES}
    print("Reconstructing teacher and rollout traces", flush=True)
    for key, task, trace in data.source_traces(timing, set(pending), tok, markers, collection):
        r, f = pending.pop(key)
        group = key[0] + "/" + (task if task in TASKS else "other")
        lookup = {}
        if trace is not None:
            points = positions_for(trace)
            if (trace["ids"] != r["input_ids"] or trace["ids"] != f["input_ids"]
                    or rq.restricted_positions(points) != list(map(tuple, r["positions"]))
                    or [tuple(p[k] for k in data.POSITION_FIELDS) for p in points] != list(map(tuple, f["positions"]))):
                raise ValueError(f"Source decisions differ from prepared mixes at {key}")
            lookup = contexts(trace, markers, points)
            f["positions"], _ = native.convert_n1(f["positions"], [p["position_type"] for p in points])
        for name, row in zip(MIXES, (r, f), strict=True):
            record = counts[name][group]
            record["rows"] += repeats[key]
            for ctx, values in count_row(row["positions"], lookup, row["labels"], markers.r).items():
                record[ctx].update({k: v * repeats[key] for k, v in values.items()})
    if pending:
        raise ValueError(f"Missing {len(pending)} traces")
    digest = native.position_digest(full)
    for arm in ("N1", "N1c"):
        info = h0.read_json(timing / f"b38/{arm}/run_info.json")
        if digest != info["positions_sha256"] or stats["data_sha256"] != info["data_sha256"]:
            raise ValueError(f"Position digest mismatch for {arm}")
    totals = {}
    for name, reference in zip(MIXES, (ref, stats), strict=True):
        groups = counts[name]
        totals[name] = {ctx: sum((g[ctx] for g in groups.values()), Counter()) for ctx in CONTEXTS}
        for kind in KINDS:
            n = sum(groups[f"{kind}/{t}"][ctx]["positions"] for t in TASKS for ctx in CONTEXTS)
            if n != reference["decisions"][kind]:
                raise ValueError(f"Decision total mismatch for {name}/{kind}")
    return dict(b34_sha256=collection["manifest_sha256"], native_positions_sha256=digest,
                restricted_positions_sha256=native.position_digest(restricted),
                rollouts=ref["rollout_composition"], counts=counts, totals=totals)


def markdown(result):
    lines = ["# R1e survival label audit", "",
             "Counts use the fixed epoch, including repeated rollout draws and excluding the held-out guard. "
             "Tasks come from the export or rollout spec. Chat has no survival positions.",
             "", "Within means a previous opening and no later arrival through the current step. New input means "
             "an arrival strictly after a previous opening. Initial covers all positions before and including "
             "the first opening. An episode can span both within and new input. Episodes count once per context.",
             "", "Positions = SURVIVE + EVENT + masked. EVENT includes window members and positively weighted "
             "overdue steps. Masked means no survival term after capping. Excluded counts dropped query steps "
             "outside the position total. Probes are synthetic positions after reply end and count in SURVIVE.",
             "", "Open counts recorded listening-mode [r] tokens, including empty replies. Open S/E/M/X gives "
             "SURVIVE, EVENT, masked (no label) and excluded. Open CE counts independent token-level [r] "
             "targets. Rows are epoch draws in the family and task, repeated across contexts.", ""]
    return "\n".join([*lines, *tables(result)])


def tables(result, *, raw=False):
    lines = []
    fields = (*FIELDS, "raw_survive", "raw_window", "raw_overdue", "raw_masked") if raw else FIELDS
    extra = " Raw S | Raw W | Raw O | Raw M |" if raw else ""
    for name, groups in result["counts"].items():
        for ctx in CONTEXTS:
            lines += [f"## {name} · {ctx}", "",
                      "| Family/task | Rows | Positions | SURVIVE | EVENT | Masked | Excluded | Probes | Episodes "
                      "| Episodes with open | Open | Open S | Open E | Open M | Open X | Open CE |" + extra,
                      "|---|" + "---:|" * (len(fields) + 1)]
            for group, record in [*groups.items(), ("Total", dict(result["totals"][name],
                                                                  rows=sum(g["rows"] for g in groups.values())))]:
                values = [record["rows"], *(record[ctx][k] for k in fields)]
                lines.append(f"| {group} | " + " | ".join(f"{n:,}" for n in values) + " |")
            lines.append("")
    return lines


def write_result(dest, result):
    for name, expected in zip(MIXES, (1011591, 4728220), strict=True):
        totals = result["totals"][name]
        if sum(totals[c]["positions"] for c in CONTEXTS) != expected:
            raise ValueError(f"Unexpected epoch size for {name}")
        for group in [*result["counts"][name].values(), totals]:
            for ctx in CONTEXTS:
                c = group[ctx]
                for field in (*FIELDS, "raw_window", "raw_overdue", "raw_survive"):
                    c.setdefault(field, 0)
                if (c["positions"] != c["survive"] + c["event"] + c["masked"]
                        or c["opens"] != c["open_survive"] + c["open_event"] + c["open_masked"] + c["open_excluded"]):
                    raise ValueError(f"Incomplete label accounting for {name}/{ctx}")
        print(name, totals["within"])
    h0.save_json(dest / "label_audit.json", result)
    (dest / "label_audit.md").write_text(markdown(result))


if __name__ == "__main__":
    root = Path(rtpaths.root()) / "runs/timing"
    write_result(root / "r1e", audit(root))
