"""rtstream.feature_stats and analysis/exp02/pilot_features.py (no silent no-op of a feature flag)."""
import importlib.util
import os

from rtstream import feature_stats as FS

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pf_", os.path.join(HERE, "..", "analysis", "exp02", "pilot_features.py"))
PF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PF)


def snap(stage, n, enabled, counts):
    return dict(stage=stage, n_episodes=n, enabled=enabled, counts=counts)


def test_hit_snapshot(monkeypatch):
    FS.reset()
    monkeypatch.setenv("RT_STRIP_BOX", "1")
    FS.hit("strip_box", ("gsm8k/1", 0, 0, None))
    FS.hit("strip_box", ("gsm8k/1", 0, 0, None))
    FS.hit("strip_box", None, "unspeakable")
    s = FS.snapshot("clean", 5)
    assert s["enabled"]["strip_box"] and s["counts"]["strip_box"] == dict(applied=2, unspeakable=1, episodes=1)
    FS.reset()


def test_expected_off_fails():
    snaps = dict(clean=snap("clean", 50, dict(strip_box=False, clean5=True), dict(clean5=dict(applied=9, episodes=9))))
    rows, fails, warns = PF.table(snaps, {"strip_box", "clean5"})
    assert any("strip_box: expected by the cell but OFF" in f for f in fails) and len(fails) == 1


def test_on_but_never_applied_fails():
    snaps = dict(build=snap("build", 40, dict(say_resample=True), {}))
    _, fails, _ = PF.table(snaps, set())
    assert fails == ["say_resample: ON but applied 0 times over 40 episodes"]
    _, fails, _ = PF.table(dict(build=snap("build", 12, dict(say_resample=True), {})), set())
    assert fails == []                                   # fewer than 20 episodes: no verdict


def test_rare_warns_and_ungated_gate():
    snaps = dict(build=snap("build", 40, dict(say_noskip=True), {}),
                 filter=snap("filter", 40, dict(latex_gate_lmath_v2=True), {}))
    _, fails, warns = PF.table(snaps, set())
    assert fails == [] and warns == ["say_noskip: ON but applied 0 times over 40 episodes"]
    _, fails, _ = PF.table(snaps, {"latex_gate_lmath_v2"})
    assert fails == ["latex_gate_lmath_v2: ON but applied 0 times over 40 episodes"]


def test_missing_stage_counters_fail_when_expected():
    _, fails, _ = PF.table({}, {"strip_box"})
    assert fails and "recorded no feature counters" in fails[0]
