"""Option B uses the first build's frozen trace joins and per-source exclusions."""
from rtstream import paths as rtpaths

from collections import Counter, defaultdict
import os
from pathlib import Path
import random

from analysis.exp02 import decision_head as h0, decision_head_h1 as h1
from analysis.exp02.rl_eot_calibration import rows
from rtstream.timing_rl_pool import family
from smodel import joint_head_data as data, joint_head_restricted as rq

SIZE = 204 * 64


def source_info(root, markers, positions):
    for key, tr in rows(root / "scratch/sources.jsonl.gz"):
        spec = tr["spec"]
        context = "none"
        if key[0] == "chat":
            indices = None  # Chat targets are supplied by the existing CE mask.
        else:
            lookup = h1.contexts(tr, markers, positions(tr))
            context = "+".join(sorted({v[0] for v in lookup.values()})) or "none"
            indices = [i - 1 for i, role in enumerate(tr["roles"]) if i >= tr["prompt_len"] and i and role == "model"]
        yield dict(key=key, family="/".join([key[0], family(spec), context]), kl_indices=indices)


def prepare(timing):
    root = timing / "checkin_p2/build"
    out = timing / "checkin_p2/build_b"
    (out / "scratch").mkdir(parents=True, exist_ok=True)
    files = h0.read_json(root / "manifest.json")["files"]
    for name in ("scratch/sources.jsonl.gz", "scratch/wait.jsonl.gz", "scratch/replay_audit.jsonl.gz",
                 "baseline.json"):
        path = root / name
        if h0.sha256(path) != files[str(path.relative_to(timing))]:
            raise ValueError(f"First build input changed at {path}")
    _, markers, _, positions, _ = rq.position_inputs(timing, checkin_tail=12)
    h0.save_positions_manifest(out / "scratch/families.jsonl.gz", source_info(root, markers, positions))


def stratify(groups, excluded, count, rng):
    """Largest remainders against pre-D2 slot counts. Cycle only inside a short stratum."""
    totals = Counter({k: len(v) for k, v in groups.items()}) + excluded
    n = totals.total()
    quota = {k: count * v // n for k, v in totals.items()}
    ranked = sorted(totals, key=lambda k: (-(totals[k] * count % n), k))
    for k in ranked[:count - sum(quota.values())]:
        quota[k] += 1
    table, draw = {}, []
    for k in sorted(totals):
        pool = groups[k]
        if not pool:
            raise ValueError(f"No D2-clean replay for {k}")
        left = quota[k]
        while left:
            take = min(len(pool), left)
            draw.extend(rng.sample(pool, take))
            left -= take
        table[k] = dict(epoch=totals[k], excluded=excluded[k], available=len(pool),
                        replay=quota[k], repeats=max(0, quota[k] - len(pool)),
                        epoch_share=totals[k] / n, replay_share=quota[k] / count)
    return draw, table


def assemble(root, pairs, negatives, replay, receipts, audit):
    rng = random.Random(0)
    info = {tuple(r["key"]): r for r in rows(root / "scratch/families.jsonl.gz")}
    excluded = Counter(info[k]["family"] for k, r in receipts.items() if r["d2"])
    groups = defaultdict(list)
    for row in replay:
        meta = info[row["kind"], row["id"]]
        indices = meta["kl_indices"]
        if indices is None:
            indices = [i for i, t in enumerate(row["labels"]) if t != -100]
        if not indices or indices[-1] >= len(row["input_ids"]) - 1:
            raise ValueError(f"Invalid model-token mask for {row['id']}")
        row.update(kl_indices=indices, replay_family=meta["family"])
        groups[meta["family"]].append(row)
    paired = [[dict(r, pair=f"{r['item']}/{draw}") for r in pair] for draw in range(2) for pair in pairs]
    replay, table = stratify(groups, excluded, SIZE - 2 * len(paired) - len(negatives), rng)
    if excluded.total() != 891 or sum(r["epoch"] for r in table.values()) != 13754:
        raise ValueError("Unexpected N1d exclusions")
    audit.update(replay_families=table, max_share_error=max(abs(r["epoch_share"] - r["replay_share"])
                                                           for r in table.values()))
    # Spread pairs, single contrasts and CE teachers evenly across length-ordered batches.
    n = SIZE // 8
    teachers = [r for r in replay if r["kind"] != "rollout"]
    rollouts = [r for r in replay if r["kind"] == "rollout"]
    batches = [[] for _ in range(n)]
    for pool in (paired, [[r] for r in negatives], [[r] for r in teachers]):
        rng.shuffle(pool)
        pool.sort(key=lambda group: len(group[0]["input_ids"]))
        for i, group in enumerate(pool):
            batches[(2 * i + 1) * n // (2 * len(pool))].extend(group)
    rollouts.sort(key=lambda r: len(r["input_ids"]), reverse=True)
    for batch in batches:
        while len(batch) < 8:
            batch.append(rollouts.pop())
        if len(batch) != 8 or not any(any(t != -100 for t in r["labels"]) for r in batch):
            raise ValueError("Invalid option B batch")
        rng.shuffle(batch)
        data.check_pairs(batch)
    if rollouts:
        raise ValueError("Unused replay rows")
    rng.shuffle(batches)
    return batches


def account(stats, batches, root, source):
    for name in ("case6_cues.json", "heldout_cues.json", "twin_diffs.json"):
        if h0.sha256(root / name) != h0.sha256(source / name):
            raise ValueError(f"Contrast split drift in {name}")
    # Replay strata and KL source indices describe the original option B draws.
    families = "checkin_p2/build_b/scratch/families.jsonl.gz"
    stats["files"][families] = h0.sha256(root.parents[1] / families)
    stats["positions"] = sum(stats["targets"].values(), Counter())
    stats["kl_tokens"] = sum(len(r["kl_indices"]) for b in batches for r in b if "part" not in r)
    wait = sum(map(Counter, stats["audit"]["families"].values()), Counter())
    decisions = Counter({k: 2 * wait[k] for k in ("wait_window", "wait_overdue", "post_survive", "pre_survive")})
    for batch in batches:
        for r in batch:
            if "silence_indices" in r:
                decisions[r["part"] + "_survive"] += len(r["silence_indices"])
    active = stats["positions"].total() - stats["positions"]["masked"]
    targets = sum((stats["targets"][k] for k in ("rollout", "branch", "streaming", "chat")), Counter())
    decisions.update(replay_R=targets["window"] + targets["overdue"], replay_survive=targets["survive"])
    decisions["other_added"] = active - decisions.total()
    if min(decisions.values()) < 0:
        raise ValueError("Invalid decision partition")
    ce = sum(stats["ce_tokens"].values())
    stats.update(active_decisions=active, decision_classes=decisions,
                 decision_shares={k: v / active for k, v in decisions.items()},
                 ce_shares={k: v["ce"] / ce for k, v in stats["parts"].items()})


if __name__ == "__main__":
    prepare(Path(rtpaths.root()) / "runs/timing")
