"""CPU checks for null resampling, the IPC seed path and mechanism replay."""
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest

from analysis.exp02 import rl_null_mechanism as mechanism
from rtstream import rl_native_null_seeds as null, rl_native as rl, rl_native_paired as paired
from rtstream.drivers.common import Plan
from rtstream.drivers.steprule import StepRuleDriver
from tests.test_decision_head_h1 import MARKERS
from tests.rl_native_helpers import Fake, Tokens, prepared, spec
from tests.driver_helpers import completion, fake_vllm, toy_driver


def test_archived_rng_slots():
    runs = Path(os.environ.get("RTSTREAM_ROOT", ".")) / "runs/timing/rl_n1d160"
    main = runs / "main_ab28365/main"
    if not (main / "worker_0").is_dir():
        pytest.skip("Needs main IPC")
    args, panel, base = paired.inputs(main, runs / "train_code4/lock", paired.LOCK)
    plan = null.schedule(panel, args, "monitor0")
    content, used = {}, set()
    for path in main.glob("worker_*/req_*.json"):
        q = json.loads(path.read_bytes())
        used.update((q["seed"], q["content_seed"]))
        if q["tag"] == "holdout":
            for i, s in enumerate(q["specs"]):
                if s["task"] == "null":
                    content[s["id"]] = f"{q['content_seed']}/{i}"
    assert list(plan) == [s["id"] for s in panel if s["task"] == "null"]
    assert len(plan) == len(content) == 349
    fresh = null.schedule(panel, args)
    content_seeds = {d["content_seed"] for draws in fresh.values() for d in draws}
    assert content_seeds == set(range(400160, 400164))
    assert used.isdisjoint(null.SEEDS) and used.isdisjoint(content_seeds)
    assert content_seeds.isdisjoint(null.SEEDS)
    non_b = [s for s in panel if "B" not in s["streams"]]
    for i, s in enumerate(non_b):
        if s["task"] == "null":
            sid = s["id"]
            for j in range(4):
                split = f"{300160 + j}/{i}"
                assert null.keys(fresh[sid][j]) == [split, f"{400160 + j}/{i}"]
                assert null.keys(plan[sid][j]) == [split, content[sid]]
    assert len({null.keys(d)[0] for draws in plan.values() for d in draws}) == 1396
    assert len({null.keys(d)[1] for draws in fresh.values() for d in draws}) == 1396

    # Repeating the original pair four times must preserve the single-seed CI exactly.
    paired_run = runs / "paired_step5c"
    current = list(paired.data.rows(paired_run / "episodes.jsonl"))
    specs = [s for s in panel if s["task"] == "null"]
    after = null.select_specs(panel, "after_reply")
    reference = json.loads((runs / "diag_null/mechanism/holdout.json").read_text())
    ids = [s["id"] for s in after]
    assert len(ids) == 86 and ids == [r["id"] for r in reference if r["position"] == "after_reply"]
    violations = {r["id"] for r in current if r["task"] == "null" and r["null_violation"]}
    assert len(violations) == 12 and violations == null.STEP5_VIOLATIONS <= set(ids)
    assert null.select_specs(panel, "all") == specs
    kinds = {s["id"]: s["kind"] for s in specs}
    items = [dict(r, step=step, kind=kinds[r["id"]], **d)
             for step, rows in [(0, base), (5, current)] for r in rows if r["task"] == "null"
             for d in plan[r["id"]]]
    overall = null.compare(items, specs, plan)["overall"]
    expected = json.loads((paired_run / "paired.json").read_text())["metrics"]["null_violation"]
    assert expected.items() <= overall.items()
    assert overall["step_5"]["violations"] == 48


def test_after_reply_guard():
    violations = null.STEP5_VIOLATIONS
    after = [dict(id=sid, task="null", event_pos="after_reply")
             for sid in [*sorted(violations), *map(str, range(74))]]
    assert null.select_specs([dict(task="null", event_pos="inside"), *after], "after_reply") == after
    with pytest.raises(ValueError, match="Expected 86"):
        null.select_specs(after[:-1], "after_reply")
    with pytest.raises(ValueError, match="missing violations"):
        null.select_specs([dict(s, id="replacement") if s["id"] in violations else s for s in after], "after_reply")


@pytest.mark.usefixtures("fake_vllm")
def test_driver_consumes_distinct_keys(monkeypatch):
    monkeypatch.setenv("RT_EXACT_R", "1")
    monkeypatch.setenv("RT_CONTENT_T", "0.3")
    keys = [["300160/6", "100160/6"], ["300161/6", "100160/6"]]
    draws = [random.Random(k[0]).random() for k in keys]
    p = sum(draws) / 2

    def generate(prompts, params, **kwargs):
        assert [x.seed for x in params] == [random.Random("100160/6").randrange(1 << 32)] * 2
        return [completion([7], [{7: -.2, MARKERS.r: math.log(p)}]) for _ in prompts]

    driver = toy_driver(StepRuleDriver, MARKERS, generate)
    result = driver.run([Plan([70], [], 1)] * 2, "tsample", 1., seed=1, content_seed=2, rng_keys=keys)
    assert [r.machine.tl.ids[-1] == MARKERS.r for r in result] == [u < p for u in draws]


def test_bootstrap_and_components():
    # Four of eight items differ on every seed. Independent draws give a much narrower CI.
    x = np.zeros((2, 8, 4))
    x[1, :4] = 1
    result = null.estimate(x)
    assert result["delta_pp"] == 50 and result["step_5"]["icc"] == 1
    assert result["step_0"]["icc"] is None
    samples = np.random.default_rng(160).integers(0, 8, (10000, 8))
    assert result["ci95_pp"] == np.quantile((samples < 4).mean(axis=1)*100, [.025, .975]).tolist()
    assert result["ci95_pp"] == [12.5, 87.5]
    assert null.components(np.array([[0, 1], [1, 0]])) == dict(within=.5, between_raw=-.25, between=0., icc=0.)
    assert null.components(np.array([[0, 0], [1, 0], [1, 1]]))["icc"] == pytest.approx(.5)
    assert null.mde(100, .01, .04) == pytest.approx(
        {str(k): 28.0158522 * math.sqrt(.01 + .04/k) for k in (1, 2, 4, 8)})
    assert null.estimate(np.stack([x[1], x[1]]))["mde_pp"]["1"] == 0


@pytest.fixture
def job(prepared, tmp_path, monkeypatch):
    run = prepared
    run.args.eval_batch = 8
    run.args.init = tmp_path / "runs/timing/b38/N1d160/final"
    panel = [dict(spec(i, "A", "null"), kind=mode, event_text="Thanks!", event_sem="backchannel",
                  event_pos="inside") for i, mode in enumerate(["speech", "paste", "typing"] * 2)]
    out = tmp_path / "result"
    ckpt = tmp_path / "runs/timing/rl_n1d160/main_ab28365/main/ckpt_5"
    ckpt.mkdir(parents=True)
    rl.write(ckpt / "DONE", dict(step=5))
    monkeypatch.setenv("RT_EXACT_R", "1")
    monkeypatch.setattr(null, "N_ITEMS", 6)
    monkeypatch.setattr(paired, "inputs", lambda *_: (run.args, panel, []))
    monkeypatch.setattr(paired, "identity", lambda *_: {})
    monkeypatch.setattr(rl.p4_grpo, "load_tokenizer", lambda *_: run.tok)
    engines = []

    class Replay(Fake):
        startup_s = 0.
        closed = False

        def __init__(self, args):
            assert not engines or engines[-1].closed
            super().__init__(run.policy, run.tok)
            self.args = args
            engines.append(self)

        def run(self, *args, **kwargs):
            assert kwargs["rng_keys"] == self.req["rng_keys"]
            results = super().run(*args, **kwargs)
            marker = self.tok.convert_tokens_to_ids("<|rt_r|>")
            for result in results:
                tl = result.machine.tl
                result.rule_log["opens"] = [(tl.clock_at[i],) for i in result.split if tl.ids[i] == marker]
            return results

        def close(self):
            self.closed = True

    monkeypatch.setattr(rl, "Engine", Replay)
    return out, panel, engines, lambda **kw: null.execute(tmp_path, out, 880., .25, **kw)


@pytest.mark.parametrize("mode", ["fresh", "monitor0"])
def test_paired_workers(job, mode):
    out, panel, engines, launch = job
    assert launch(content_keys=mode) == 0
    assert len(engines) == 2 and all(e.closed for e in engines)
    left, right = [e.requests for e in engines]
    assert len(left) == len(right) == 3
    assert all(a["weights"] != b["weights"] and a["rng_keys"] == b["rng_keys"] for a, b in zip(left, right))
    result = json.loads((out / "null_seeds.json").read_text())
    assert result["overall"]["draws_per_checkpoint"] == 24
    assert set(result["families"]) == {"paste", "typing", "speech"}
    items = list(paired.data.rows(out / "episodes.jsonl"))
    assert [r["id"] for r in items] == [s["id"] for s in panel for _ in range(4)] * 2
    assert result["seed_scheme"]["content_keys"] == mode
    assert all(r["remark"] == "Thanks!" and r["previous"] == "" and r["windows"] == r["openings"] == []
               for r in items)
    assert all(r["content_keys"] == mode for r in items)
    assert [null.keys(r) for r in items] == [k for req in left + right for k in req["rng_keys"]]
    plan = null.schedule(panel, engines[0].args, mode)
    assert null.compare(items[::-1], panel, plan)["overall"] == result["overall"]
    for bad in [items[:-1], [*items[:-1], items[0]], [*items[:-1], dict(items[-1], seed=0)]]:
        with pytest.raises(ValueError):
            null.compare(bad, panel, plan)


def test_window_text():
    tok = Tokens()
    tok.pieces[8] = "long reply " * 40 + "end"
    s = dict(event_text="Thanks!", event_pos="after_reply", event_sem="backchannel", text="Question",
             events=[dict(anchor="after_reply", label="backchannel")])
    row = dict(spec=s, arrivals=[[50, 1, 0], [60, 1, 1]], episode_end=500,
               ids=[4, 7, 6, 4, 8, 6, 4, 6, 4, 7], roles=["model"] * 10,
               clock_at=[1, 2, 3, 60, 61, 62, 459, 459, 460, 461],
               split=[0, 3, 6, 8], opens=[1, 60, 459, 460])
    saved = null.episode_text(row, tok)
    assert saved["windows"] == [[1, 60, 460]]
    assert saved["previous"] == tok.pieces[7]
    assert saved["openings"] == [
        dict(clock=t, task="Question", previous=tok.pieces[7], before=50, reply=reply)
        for t, reply in [(60, tok.pieces[8]), (459, "")]]


@pytest.mark.parametrize("stop", [0, 5])
def test_projection_stops(job, monkeypatch, stop):
    out, _, engines, launch = job
    assert null.project(60, 55, 25, 100, 1400, 0)["projected_s"] == 895
    assert null.project(600, 55, 25, 100, 1400, 5)["projected_s"] == 990
    monkeypatch.setattr(null, "project", lambda *a: dict(projected_s=881 if a[-1] == stop else 800))
    assert launch() == 124
    assert len(engines) == (1 if stop == 0 else 2)
    assert engines[-1].closed and len(engines[-1].requests) == 1
    assert (out / "STOP").is_file() and not (out / "null_seeds.json").exists()


def test_missing_result(job, monkeypatch):
    write = rl.write
    monkeypatch.setattr(rl, "write", lambda p, x: write(p, x) if p.name != "null_seeds.json" else None)
    with pytest.raises(RuntimeError, match="Missing"):
        job[-1]()


def test_module_help():
    p = subprocess.run([sys.executable, "-m", "rtstream.rl_native_null_seeds", "--help"],
                       capture_output=True, text=True)
    assert p.returncode == 0 and "--max_wall_s" in p.stdout


def test_default_and_max_cap(monkeypatch):
    monkeypatch.setenv("RTSTREAM_ROOT", ".")
    monkeypatch.setattr(sys, "argv", ["test", "--out", "never", "--max_wall_s", "1800", "--cap_gpu_h", ".5"])
    monkeypatch.setattr(null, "execute", lambda *args: args)
    assert null.main() == (Path.cwd(), Path("never"), 1800., .5, "fresh", "all")
    sys.argv.extend(["--placement", "after_reply"])
    assert null.main()[-1] == "after_reply"


@pytest.mark.parametrize("wall,cap", [(901, .25), (900, .51), (1801, .5), (900, .2), (0, .25), (800, "nan")])
def test_cap(wall, cap, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["test", "--out", "never", "--max_wall_s", str(wall), "--cap_gpu_h", str(cap)])
    with pytest.raises(SystemExit) as exc:
        null.main()
    assert exc.value.code == 2


def test_step_recovery_and_precedence():
    row = dict(spec=dict(units=["Hi.", " Still", " coming"]), arrivals=[[1, 0, 0], [5, 0, 1], [9, 0, 2]],
               main_last=9, clock_at=[0, 2, 5, 9, 10], split=[1, 2, 3, 4], exact_r=True, content_draw="full",
               ids=[1, 1, 1, 1, mechanism.R_ID], roles=["env"]+["model"]*4, split_p=[0., .2, .5, .3],
               policy_terms=[(math.log1p(-1e-10), 0), (math.log(.8), 0), (math.log(.5), 0), (math.log(.3), None)],
               split_adv=[1., 2., 3., -1.], blocked=[], terms=dict(timing=dict(classes=dict(null_window=[4]))))
    steps = list(mechanism.contexts(row))
    assert [s[0] for s in steps] == ["finished", "mid", "ended", "null_window"]
    assert [a*(opened-p) for _, _, opened, p, a in steps] == pytest.approx([-1e-10, -.4, -1.5, -.7])


def test_mix_keeps_null_timing_rewards():
    groups = [dict(step=1, stream="A", family="null", position="after_reply", lateness=.2, penalty=-.5),
              dict(step=1, stream="A", family="null", position="inside", lateness=.3, penalty=0.),
              dict(step=1, stream="A", family="corr", lateness=.1, penalty=0.),
              dict(step=1, stream="C", family="dolly")]
    mix = mechanism.mix(groups)
    assert mix["observed"]["lateness"] == pytest.approx(.2)
    assert mix["fixed"]["lateness"] == pytest.approx((29*.1 + 6*.25)/35)
    assert mix["fixed"]["penalty"] == pytest.approx(-1.5/35)
    assert mix["fixed_after_reply"]["penalty"] == pytest.approx(-3/35)


def test_template_and_exact_matching():
    a = dict(id="a", src="ev/1", remark="Yes, 4 is right.", position="after_reply")
    b = dict(a, id="b", src="ev/2", remark="Yes, 10 is right.")
    result = mechanism.similarity([a, b], [a.copy()])
    assert result["verbatim"] == result["same_src_id"] == result["same_id"] == 1
    assert result["template_source_position"] == 2
    assert result["mean_max_word_jaccard"] == pytest.approx(.8)
