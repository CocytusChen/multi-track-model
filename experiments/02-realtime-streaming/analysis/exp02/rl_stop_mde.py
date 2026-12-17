"""CPU-only arm-2 stop audit. Pass the rl_n1d160 directory as the sole argument."""
import json
import sys
from pathlib import Path

import numpy as np

N = 10000
SEED = 20261213


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sample(tasks, rng, draws=N):
    labels = np.asarray(tasks)
    out = np.empty((draws, len(labels)), dtype=np.int32)
    for task in np.unique(labels):
        group = np.flatnonzero(labels == task)
        out[:, group] = rng.choice(group, (draws, len(group)))
    return out


def mde(noise):
    # Smallest additive shift (infimum for strict tests) at an empirical 5% cutoff.
    lo, hi = np.quantile(noise, [.20, .95], method="higher")
    return float(hi - lo)


def p95(x):
    k = int(np.ceil(.95 * x.shape[-1])) - 1
    return np.partition(x, k, axis=-1)[..., k]


def weights(index):
    n = index.shape[1]
    bank = np.stack([np.bincount(i, minlength=n) for i in index])
    assert bank.max() < 256 and n < 65536
    return np.ascontiguousarray(bank.T, dtype=np.uint8)


def tail(x, bank):
    """Nearest-rank p95 for every column of paired item multiplicities."""
    order = np.argsort(x)[::-1]
    rank = len(x) - int(np.ceil(.95 * len(x))) + 1
    remaining = np.full(bank.shape[1], rank, dtype=np.int32)
    position = np.zeros_like(remaining)
    for i in order:
        remaining -= bank[i]
        position += remaining > 0
        if remaining.max() <= 0:
            return x[order[position]]
    raise ValueError("Missing bootstrap mass")


def length_null(tasks, x, a, b):
    # Reuse the same inner draws for every outer trial, as in full_stops.
    bank = weights(sample(tasks, np.random.default_rng(SEED)))
    base, now = p95(x[a]), p95(x[b])
    lower = np.empty(N)
    for j in range(N):
        d = tail(x[b[j]], bank) - tail(x[a[j]], bank)
        lower[j] = np.quantile(d, .05)
    return dict(lb_stop=float(np.mean(lower > 0)), lb_mde=mde(lower),
                lb_cut=float(np.quantile(lower, .95)), cap=float(np.mean(now > 1.10 * base)),
                combined=float(np.mean((lower > 0) | (now > 1.10 * base))))


def panel(paths, name):
    records = [rows(p / (name + ".jsonl")) for p in paths]
    maps = [{(r["task"], r["id"]): r for r in rr} for rr in records]
    keys = sorted(maps[0])
    assert all(len(rr) == len(keys) and sorted(m) == keys for m, rr in zip(maps, records))
    return [t for t, _ in keys], [[m[k] for k in keys] for m in maps]


def paths(root):
    a, b = root / "main_v2_amend", root / "main_v2_resume"
    return [a / "monitor_0", a / "monitor_10", b / "monitor_10"]


def lengths(root):
    tasks, data = panel(paths(root), "episodes")
    rng = np.random.default_rng(SEED)
    a, b = sample(tasks, rng), sample(tasks, rng)
    for key in ("chars", "seconds"):
        x = np.array([[r[key] for r in group] for group in data], float)
        print(json.dumps({key: length_null(tasks, x[0], a, b)}), flush=True)


def swap_indices(idx):
    # Exchange the two continuations independently for each resampled item.
    flip = np.random.default_rng(np.random.SeedSequence(SEED).spawn(1)[0]).integers(2, size=idx.shape, dtype=np.int32)
    return idx + flip * idx.shape[1], idx + (1 - flip) * idx.shape[1]


def paired_lengths(root):
    tasks, data = panel(paths(root), "episodes")
    idx = sample(tasks, np.random.default_rng(SEED))
    a, b = swap_indices(idx)
    for key in ("chars", "seconds"):
        x = np.array([r[key] for group in data[1:] for r in group], float)
        print(json.dumps({key: length_null(tasks, x, a, b)}), flush=True)


def pressure(root):
    """Reconstruct signed group contributions from archived pre-update workers."""
    from rtstream import p4_grpo, rl_native_reward, rl_v2_reward as reward

    run = paths(root)[0].parent
    tok = p4_grpo.load_tokenizer(json.loads((run / "run_info.json").read_text())["args"]["init"])
    updates = [r for r in rows(run / "rl_log.jsonl") if r["event"] == "update"]
    tasks, values = [], []
    for j in range(2):
        data = json.loads((run / f"worker_0/res_{j}.json").read_bytes())["results"]
        for row in data:
            reward.score(row, tok)
        rl_native_reward.assign(data, reward.timing_policy.R_ID, dict(A=1., B=1., C=1.), 8)
        for start in range(0, len(data), 8):
            group = data[start:start + 8]
            spec = group[0]["spec"]
            if spec["streams"] == "A":
                tasks.append(spec["task"])
                p = reward.push(group)
                values.append([p["null_window"], p["ended"]])
        assert np.allclose(list(reward.push(data).values()), list(updates[j]["push"].values()))
    assert len(tasks) == 70
    values = np.asarray(values)
    w, e = values[sample(tasks, np.random.default_rng(SEED))].sum(1).T
    ratio = np.divide(abs(w), e, out=np.zeros_like(e), where=e > 0)
    point = reward.pooled([r["push"] for r in updates[:2]])["ratio"]
    print(json.dumps(dict(point=point, stop=float(np.mean(ratio < .05)), mde=mde(-ratio),
                          ci=np.quantile(ratio, [.025, .975]).tolist())))


def summarize(delta, stop, actual, check):
    return dict(mde=mde(delta), false_pct=float(100 * stop.mean()), points=actual.tolist(),
                diff10=float(actual[2] - actual[1]), ci10=np.quantile(check, [.025, .975]).tolist(),
                paired_mde10=mde(check), normal_mde=2.486475 * float(delta.std(ddof=1)))


def full(root):
    results = {}
    for name in ("episodes", "greedy", "verdicts"):
        tasks, data = panel(paths(root), name)
        if name == "verdicts":
            for group in data:
                for r in group:
                    r["gap"] = (r["judge_verdict"] == "CORRECT") != r["scorer"]
        keys = dict(episodes=["chars", "seconds", "heavy", "horizon", "answer_s"],
                    greedy=["G"], verdicts=["gap"])[name]
        for key in keys:
            keep = np.array([key in r for r in data[0]])
            x = np.asarray([[r.get(key) for r in group] for group in data], float)[:, keep]
            labels = np.asarray(tasks)[keep]
            rng = np.random.default_rng(SEED)
            a, b = sample(labels, rng), sample(labels, rng)
            if key in ("chars", "seconds"):
                estimate = p95
            elif key == "answer_s":
                def estimate(v):
                    return np.nanmedian(v, axis=-1)
            else:
                def estimate(v):
                    return 100 * v.mean(axis=-1)
            base, now = estimate(x[0, a]), estimate(x[0, b])
            delta = now - base
            actual = estimate(x)
            check = estimate(x[2, a]) - estimate(x[1, a])
            stop = now > base
            if key in ("horizon", "answer_s"):
                stop = (now > 1.25 * base) | ~np.isfinite(delta)
                if key == "horizon":
                    stop = x[0, b].mean(1) > 1.25 * x[0, a].mean(1)
            if key == "G":
                # Integer counts avoid rounding at the inclusive thresholds.
                delta = 100 * (x[0, a].sum(1) - x[0, b].sum(1)) / len(labels)
                prior = base - estimate(x[0, sample(labels, rng)])
                twice = np.minimum(delta, prior)
                results["twice"] = dict(mde=mde(twice), false_pct=100 * (twice >= 3).mean(),
                                        first_pct=100 * (delta >= 3).mean(),
                                        union_pct=100 * ((twice >= 3) | (delta >= 6)).mean())
                stop = delta >= 6
            results[key] = summarize(delta, stop, actual, check)
            i, j = swap_indices(a)
            pooled = x[1:].ravel()
            first, second = estimate(pooled[i]), estimate(pooled[j])
            change = second - first
            if key == "G":
                change = first - second
                hit = change >= 6
            elif key in ("horizon", "answer_s"):
                hit = second > 1.25 * first
                if key == "horizon":
                    hit = pooled[j].mean(1) > 1.25 * pooled[i].mean(1)
            else:
                hit = change > 0
            results[key].update(swap_mde=mde(change), swap_pct=float(100 * hit.mean()))
    return results


def paired_stop(diff, limit, rng):
    """Bootstrap the empirical item-difference histogram only on limit crossings."""
    failed = 100 * diff.mean(1) > limit
    for i in np.flatnonzero(failed):
        values, counts = np.unique(diff[i], return_counts=True)
        totals = rng.multinomial(diff.shape[1], counts / diff.shape[1], size=N) @ values
        failed[i] = np.quantile(totals, .025) > 0
    return failed


def seed_differences(x, idx, rng):
    # Independent ordered pairs of distinct seeds within item. Each difference
    # has second moment 2*s_i^2, avoiding the 3/4 plug-in variance shrinkage.
    k = x.shape[1]
    result = np.zeros(idx.shape)
    for _ in range(k):
        left = rng.integers(k, size=idx.shape)
        right = (left + rng.integers(1, k, size=idx.shape)) % k
        result += x[idx, right] - x[idx, left]
    return result / k


def paired(root):
    folders = paths(root)
    plans = json.loads((folders[0].parent / "prereg_limits.json").read_text())["looks"]
    draws = [json.loads((f / "draws.json").read_bytes()) for f in folders]
    tasks = {r["id"]: r["task"] for r in rows(folders[0] / "episodes.jsonl")}
    for path in sorted((folders[0] / "worker_0").glob("req_*.json")):
        for s in json.loads(path.read_bytes())["specs"]:
            if s["id"].startswith("wait_A/"):
                tasks[s["id"]] = s["task"]
    results = {}
    for key, plan in plans["10"].items():
        assert all(m[key] == plan for m in plans.values())
        group, field = (key, "v2") if plan["seeds"] > 1 else ("timing_0", key)
        ids = sorted(draws[0][group])
        labels = [tasks[s] for s in ids]
        def matrix(d):
            assert sorted(d[group]) == ids
            for s in ids:
                assert [v["keys"] for v in d[group][s]] == [v["keys"] for v in draws[0][group][s]]
            return np.array([[v[field] for v in d[group][s]] for s in ids], float)
        x, y, z = map(matrix, draws)
        assert x.shape == (plan["n"], plan["seeds"]) and np.isclose(x.mean(), plan["rate"])
        rng = np.random.default_rng(SEED)
        idx = sample(labels, rng)
        if x.shape[1] > 1:
            diff = seed_differences(x, idx, rng)
        else:
            diff = x[sample(labels, rng), 0] - x[idx, 0]
        delta = 100 * diff.mean(1)
        limit = plan["limit_pp"]
        stop = paired_stop(diff, limit, rng)
        check = 100 * (z - y).mean(1)[idx].mean(1)
        actual = np.array([v.mean() * 100 for v in (x, y, z)])
        i, j = swap_indices(idx)
        pooled = np.concatenate((y, z)).mean(1)
        swap = pooled[j] - pooled[i]
        results[key] = dict(summarize(delta, stop, actual, check), limit=limit,
                            swap_mde=mde(100 * swap.mean(1)),
                            swap_pct=float(100 * paired_stop(swap, limit, rng).mean()),
                            raw_pct=100 * (delta > limit).mean())
    return results


def parity(root):
    """Absolute numerical tolerances. Preserve all tokens of each sampled rollout."""
    run = paths(root)[0].parent
    stored = json.loads((root / "train_code10/locate.json").read_bytes())
    limits = json.loads((run / "run_info.json").read_bytes())["tolerances"]
    log = next(r for r in rows(run / "rl_log.jsonl") if r["event"] == "monitor")
    idx = np.random.default_rng(SEED).integers(8, size=(N, 8))
    original, amended = np.zeros((2, N), bool)
    for term, records in stored["distribution"].items():
        values = [np.array([r["abs_delta"] for r in records if r["rollout"] == i]) for i in range(8)]
        summary = log["parity"]["stats"][term]
        sums = np.asarray(summary["rollout_abs_sum"])

        def measure(index):
            x = np.concatenate([values[i] for i in index])
            return [x.mean(), np.quantile(x, .999), x.max(), (x > .05).mean(),
                    sums[index].max(), (x > 1.4).sum()]

        keys = ["mean", "p999", "max", "share_gt_005", "max_rollout_abs_sum", "n_gt_1p4"]
        assert np.allclose(measure(np.arange(8)), [summary[k] for k in keys])
        array = np.array([measure(i) for i in idx])
        for k, v in zip(keys, array.T):
            hit = v > limits[term].get(k, 1)
            if k != "n_gt_1p4":
                original |= hit
            amended |= (v > 3 if k == "max" else hit)
            print(term, k, summary[k], mde(v), 100 * hit.mean())
    print("either term, original and amended", 100 * original.mean(), 100 * amended.mean())


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) == 2:
        print(json.dumps(full(root) | paired(root), indent=2))
    else:
        {"parity": parity, "lengths": lengths, "paired_lengths": paired_lengths, "pressure": pressure}[sys.argv[2]](root)
