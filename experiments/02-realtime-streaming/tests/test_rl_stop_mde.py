import numpy as np

from analysis.exp02 import rl_stop_mde as audit


def test_sized_null_and_shift_on_independent_draws():
    rng = np.random.default_rng(audit.SEED)
    values = rng.normal(size=160)
    labels = np.repeat(["a", "b"], 80)

    def simulate():
        a = values[audit.sample(labels, rng)].mean(1)
        b = values[audit.sample(labels, rng)].mean(1)
        return b - a

    calibration, test = simulate(), simulate()
    cutoff = np.quantile(calibration, .95)
    assert .04 < np.mean(test > cutoff) < .06
    shift = audit.mde(calibration)
    assert abs(shift / test.std() - 2.486) < .1
    assert .78 < np.mean(test + shift > cutoff) < .82


def test_nested_quantile_and_task_counts():
    rng = np.random.default_rng(audit.SEED)
    labels = np.repeat([1, 2, 3], [30, 20, 10])
    idx = audit.sample(labels, rng, 500)
    assert np.all(labels[idx] == labels)
    x = rng.integers(30, size=len(labels))
    expected = np.sort(x[idx], axis=1)[:, 56]
    np.testing.assert_array_equal(audit.tail(x, audit.weights(idx)), expected)
    np.testing.assert_array_equal(audit.p95(x[idx]), expected)


def test_paired_ci_veto_and_strict_limit():
    diff = np.array([[1.] + [0.] * 9, [.25] * 10, [.5] * 10])
    rng = np.random.default_rng(audit.SEED)
    assert audit.paired_stop(diff, 5, rng).tolist() == [False, True, True]
    assert audit.paired_stop(diff, 25, rng).tolist() == [False, False, True]


def test_within_item_seed_variance():
    rng = np.random.default_rng(audit.SEED)
    x = np.array([[1., 0., 0., 0.], [1., 1., 1., 1.]])
    diff = audit.seed_differences(x, audit.sample([0, 1], rng), rng)
    assert np.all(diff[:, 1] == 0)
    assert abs(diff[:, 0].mean()) < .01
    assert abs(diff[:, 0].var() - 2 * x[0].var(ddof=1) / 4) < .005
