from collections import Counter
import json

import numpy as np
import pytest

from analysis.exp02.loopflag_replylen import distribution
from analysis.exp02 import rl_p95_bootstrap as boot


def rows(shift=0):
    return [dict(task=task, id=i, chars=i + 1 + shift, seconds=i * .4 + 1 + shift)
            for task, n in (("x", 41), ("y", 19)) for i in range(n)]


@pytest.mark.parametrize("n", [1, 19, 20, 21, 1459])
def test_monitor_rank(n):
    data = np.random.default_rng(42).integers(0, 100, (n, 2)) * .4
    expected = [distribution(col.tolist())[1] for col in data.T]
    np.testing.assert_array_equal(boot.p95(data), expected)


def test_invalid_pairs():
    with pytest.raises(ValueError, match="mismatched"):
        boot.pair(rows(), rows()[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        boot.pair(rows() + rows()[:1], rows())


def test_log_mismatch(tmp_path):
    _, values = boot.pair(rows(), rows())
    log = tmp_path / "rl_log.jsonl"
    log.write_text(json.dumps(dict(event="monitor", step=0, p95_chars=0, p95_seconds=0)))
    with pytest.raises(ValueError, match="step 0"):
        boot.reproduce(values, log)


def test_task_counts():
    tasks = [r["task"] for r in rows()][:: -1]
    samples = list(boot.resamples(tasks, True, np.random.default_rng(12), 100))
    assert len(samples) == 100
    for sample in samples:
        assert Counter(tasks[i] for i in sample) == Counter(tasks)


def simulate(shift, stratified):
    tasks, values = boot.pair(rows(), reversed(rows(shift)))
    points = np.array([boot.p95(x) for x in values])
    return boot.bootstrap(tasks, values, points, stratified, np.random.default_rng(13), 100)


@pytest.mark.parametrize("stratified", [True, False])
@pytest.mark.parametrize("shift, branch", [(0, "A"), (100, "B")])
def test_paired_shift(shift, branch, stratified):
    result = simulate(shift, stratified)
    assert boot.branch(result) == branch
    for metric in boot.METRICS:
        assert result[metric]["delta"] == pytest.approx(shift)
        assert result[metric]["ci95"] == pytest.approx([shift, shift])


def test_fixed_seed():
    assert simulate(0, True) == simulate(0, True)


def test_one_exclusion_suffices():
    assert boot.branch({"chars": {"ci95": [-1, 0]}, "seconds": {"ci95": [-2, -1]}}) == "B"
