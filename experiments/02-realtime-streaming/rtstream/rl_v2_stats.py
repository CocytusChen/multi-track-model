"""Item-paired binary reads, in percentage points."""
import math
from statistics import NormalDist

import numpy as np

from . import rl_native_paired as paired


def matrix(items):
    values = np.asarray(list(items.values()), dtype=float)
    if (values.ndim != 2 or len(values) < 2 or values.shape[1] < 1
            or not np.isin(values, [0., 1.]).all()):
        raise ValueError("Incomplete or nonbinary panel")
    return values


def planning(items, looks):
    # repro.json: only 19/62 identical. Shared keys provide item pairing,
    # never assume draw-level covariance or a common-random-number discount.
    values = matrix(items)
    n, k = values.shape
    # Conditional on the fixed panel, estimate draw variance within each item.
    # With one seed use marginal variance (includes item heterogeneity).
    variance = float(values.var(1, ddof=1).mean() if k > 1 else values.var(ddof=1))
    se = 100 * math.sqrt(2 * variance / (k * n))
    z = NormalDist().inv_cdf

    def mde(count):
        return se * (z(1 - .025 / count) + z(.8))

    return dict(n=n, seeds=k, rate=float(values.mean()), variance=variance, se_pp=se,
                mde_pp=mde(1), bonferroni_mde_pp=mde(looks), looks=looks)


def paired_read(before, after, plan):
    if before.keys() != after.keys():
        raise ValueError("Unpaired IDs")
    a, b = matrix(before), matrix({k: after[k] for k in before})
    if a.shape != b.shape or a.shape != (plan["n"], plan["seeds"]):
        raise ValueError("Mismatched seed count or preregistration")
    pairs = [({"hit": x}, {"hit": y}) for x, y in zip(a.mean(1), b.mean(1), strict=True)]
    return paired.estimate(pairs, "hit")


def compare(before, after, plan, *, require_ci=True):
    result = paired_read(before, after, plan)
    failed = result["delta_pp"] > plan["limit_pp"] and (not require_ci or result["ci95_pp"][0] > 0)
    return dict(**result, prereg=plan, failed=failed)
