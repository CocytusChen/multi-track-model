"""Build 3 step 3 MDE pass. Fast synthetic tests; B3_SLOW=1 adds the regression on the real N1d160 dumps."""
import json
import math
import os

import numpy as np
import pytest

from analysis.exp02 import build3_mde as m

SLOW = pytest.mark.skipif(os.environ.get("B3_SLOW") != "1", reason="set B3_SLOW=1 for real-dump regressions")


def binary_rows(p, units, seeds, rng, *, spread=0.):
    """Units with propensity p (optionally beta-spread), `seeds` Bernoulli draws each."""
    rows = []
    for u in range(units):
        q = min(1., max(0., p + spread * rng.standard_normal())) if spread else p
        for s in range(seeds):
            rows.append(dict(unit=f"u{u}", src=f"s{u // 3}", seed=s, hit=int(rng.random() < q)))
    return rows


def test_bootstrap_deterministic_under_seed():
    rows = binary_rows(.3, 200, 2, np.random.default_rng(1))
    a, b = m.Stat(rows, draws=2000), m.Stat(rows, draws=2000)
    np.testing.assert_array_equal(a.boot, b.boot)
    np.testing.assert_array_equal(a.boot2, b.boot2)
    assert a.se == b.se
    c = m.Stat(rows, draws=2000, seed=161)
    assert not np.array_equal(a.boot, c.boot)
    # Chunking does not change the draws' law but the stream must be reproducible.
    assert m.relative(a, .02) == m.relative(b, .02)


def test_stratified_bootstrap_keeps_stratum_sizes():
    rng = np.random.default_rng(m.SEED)
    hits = np.r_[np.ones(10), np.zeros(30)]
    n = np.ones(40)
    strata = np.r_[np.zeros(10, int), np.ones(30, int)]
    # Every draw keeps 10 units of the all-hit stratum: the ratio is exactly 0.25.
    np.testing.assert_allclose(m.bootstrap(hits, n, rng, strata=strata, draws=500), .25)


def test_hand_case_mde_and_false_fail():
    # Plan §5 table: ask_wait SE 0.91 pt -> MDE 2.6 pt, P(false fail at +2 pt) 1.4%; B1 0.73 -> 8.4% at +1.
    assert abs(m.mde(.0091)["two_sided"] - .0255) < 1e-4
    assert abs(m.mde(1.)["two_sided"] - 2.801585) < 1e-6
    assert abs(m.mde(1.)["one_sided"] - 2.486475) < 1e-6        # rl_stop_mde normal_mde factor
    assert abs(m.false_fail_normal(.02, .0091) - .01398) < 1e-4
    assert abs(m.false_fail_normal(.01, .0073) - .0854) < 5e-4
    assert abs(m.false_fail_normal(m.Z90, 1.) - .10) < 1e-12
    assert m.false_fail_normal(0., 1.) == .5
    assert m.false_fail_normal(.01, 0.) == 0. and m.false_fail_normal(-.01, 0.) == 1.
    # Absolute bar: margin, side and the 10% bar.
    rows = [dict(unit=i, seed=0, hit=int(i < 30)) for i in range(100)]
    st = m.Stat(rows, draws=2000)
    a = m.absolute(st, .25, ">=")
    assert abs(a["margin"] - .05) < 1e-12
    assert abs(a["false_fail_normal"] - m.false_fail_normal(.05, st.se)) < 1e-12
    assert abs(a["bar_for_10pct"] - (.30 - a["needed"]["proposal"])) < 1e-12
    assert a["needed"]["proposal"] >= m.Z90 * st.se


def test_simulation_agrees_with_normal_on_mid_rate():
    rng = np.random.default_rng(7)
    rows = binary_rows(.30, 600, 2, rng, spread=.15)
    st = m.Stat(rows, draws=10000)
    assert not st.low
    # Margins sit between lattice points (multiples of 1/n), so ties do not bias the strict comparison.
    for k in (12, 24, 36):
        margin = (k + .5) / st.n
        r = m.relative(st, margin)
        assert abs(r["false_fail_sim"] - r["false_fail_normal"]) < .02, (margin, r)
        a = m.absolute(st, st.value + margin, "<=")
        assert abs(a["false_fail_sim"] - a["false_fail_normal"]) < .02, (margin, a)
    # The simulated 10% margin matches z_.90 SE.
    r = m.relative(st, .02)
    assert abs(r["needed"]["simulation"] / r["needed"]["normal"] - 1) < .05


def test_seed_components_and_paired_se():
    # Identical seeds: no within-unit variance; the paired (decode-only) SE is 0.
    same = [dict(unit=u, seed=s, hit=u % 2) for u in range(100) for s in range(2)]
    comp = m.seed_components(same)
    assert comp["within"] == 0 and comp["between"] > 0
    assert m.paired_se(same) == 0
    assert m.seeds_needed(.01, comp, .005) is None              # seeds cannot remove between-unit variance
    # Hand case for the paired SE: one discordant unit out of four, two seeds.
    rows = [dict(unit=u, seed=s, hit=int(u == 0 and s == 0)) for u in range(4) for s in range(2)]
    # s_0^2 = 0.5, Var(rate) = (1/4)^2 * 0.5 / 2; paired SE = sqrt(2 * that).
    assert abs(m.paired_se(rows) - math.sqrt(2 * (1 / 16) * .5 / 2)) < 1e-12
    # Pure seed noise: k seeds scale the SE by sqrt(2 / k).
    noise = binary_rows(.5, 2000, 2, np.random.default_rng(3))
    comp = m.seed_components(noise)
    assert comp["within_share"] > .8
    assert abs(m.se_with_seeds(1., dict(comp, between=0.), 8) - .5) < 1e-12


def test_nearest_rank_p90_matches_gate_rule():
    v = np.arange(1, 21, dtype=float)                           # n = 20: rank (9n + 9) // 10 = 18
    assert m.nquantile(v, .9) == 18.
    assert m.nquantile(np.arange(1, 11, dtype=float), .9) == 9.  # n = 10: rank 9


def test_wilson_interval():
    lo, hi = m.wilson(48, 60)
    assert abs(lo - .6823) < 1e-3 and abs(hi - .8817) < 1e-3   # fallback estimates' new-question Wilson CI


@SLOW
def test_real_dumps_regression(tmp_path):
    """Extraction reproduces the registered numbers on N1d160's own dumps."""
    keep, vals = m.keep_rows(tmp_path)
    assert {k: len(v) for k, v in keep.items()}["dolly"] == 300
    assert abs(100 * sum(r["hit"] for r in keep["mid_sentence"]) / 6134 - 5.004890772742093) < 1e-12
    wait = m.extract_wait_c(tmp_path)
    s = wait["summary"]
    assert (s["ask_wait"]["hits"], s["ask_wait"]["n"]) == (287, 882)
    assert (s["will_continue"]["hits"], s["will_continue"]["n"]) == (29, 800)
    assert (s["dont_respond"]["hits"], s["dont_respond"]["n"]) == (113, 600)
    official = m.TIMING / "build3/mde/wait_c_windows.jsonl"
    if official.exists():
        assert (tmp_path / "wait_c_windows_full.jsonl").read_bytes() == official.read_bytes()


def test_gap_null_false_fail_near_nominal():
    import random
    from analysis.exp02 import build3_mde as m
    rnd = random.Random(3)
    lex, held = [], []
    for i in range(64):
        p = rnd.random()
        for s in range(4):
            lex.append(dict(src=f"s{i}", seed=s, stop_20=rnd.random() < p))
            held.append(dict(src=f"s{i}", seed=s, stop_20=rnd.random() < p))
    out = m.gap_null_false_fail(lex, held, sims=400, draws=1000)
    assert out["pairs"] == 256 and out["items"] == 64
    assert .01 <= out["false_fail"] <= .11
