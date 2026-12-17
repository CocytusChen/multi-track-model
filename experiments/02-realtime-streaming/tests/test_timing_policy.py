import json
import math
from types import SimpleNamespace

import pytest

from analysis.exp02 import mix_export as mix, timing_diag, timing_null, timing_policy as p, timing_wait
from analysis.exp02.timing_devset import sweep
from analysis.exp02.timing_eval import compare, score_timing
from analysis.exp02.timing_export import (BRANCH_CHECKS, check_recovery_branch, collect_sl_branch, retime_pair,
                                          sl_branch_delay, sleeping_listener_branch, wait_rows)
from analysis.exp02.timing_judge import chat_prompt, yes_score
from analysis.exp02.timing_prepare import build_think_jobs, label_cache, stratified_later, treatment_row
from rtstream.format import BASE_VOCAB, MARKERS, Ids, TIMERS


def spec(*units, **kwargs):
    return dict(id="fixture", task="dolly", units=units, **kwargs)


def arrival(step, index=0, onset=None, utterance=0):
    return (step, utterance, index, 1, onset)


def test_opening_draw_is_fresh_seeded_and_causal():
    episode = spec("A?", " B?", " C.")
    a = [arrival(0), arrival(100, 1, 25), arrival(200, 2)]
    labels = {"A?": True, "A? B?": True, "A? B? C.": False}
    actions = p.timeline(episode, a, labels)
    assert actions == p.timeline(episode, a, labels)
    assert all(x.kind == "open" for x in actions)
    delays = [x.step - at[0] for x, at in zip(actions, a)]
    assert len(set(delays)) > 1 and all(30 <= d <= 50 for d in delays)
    assert p.blind_window(a, actions[0].step)
    a[1] = arrival(actions[0].step, 1)
    assert p.timeline(episode, a, labels)[0] == p.Action("wait", 0, 0)
    a[1] = arrival(actions[0].step + 1, 1)
    assert p.timeline(episode, a, labels)[0] == actions[0]


def test_n_checkin_explicit_wait_and_null():
    episode = spec("Could you", " calculate 2+2?")
    a = [arrival(0), arrival(700, 1)]
    actions = p.timeline(episode, a, {})
    assert actions[0].kind == "checkin" and 400 <= actions[0].step <= 500
    assert actions[1].kind == "open"
    assert p.timeline(dict(episode, wait_window=[0, 14], wait_rule="A"), a, {"Could you": True})[0].kind == "wait"
    assert p.timeline(episode, [arrival(0), arrival(399, 1)], {})[0].kind == "wait"
    null = dict(spec("Hmm.", null_remark=True), task="null")
    assert p.timeline(null, [arrival(0)], {"Hmm.": True}, end=399) == [p.Action("wait", 0, 0)]
    assert p.timeline(null, [arrival(0)], {"Hmm.": True}, end=550)[0].kind == "checkin"
    assert list(p.states(dict(episode, incomplete_request=True), a, {}))[-1].kind == "N"


def test_retime_content_check_includes_main_events_and_timer_rounding():
    main = [arrival(10)]
    old, cut = 12, 42
    shifted = old + p.sleep_timers(cut - old)[1]
    assert p.treatment(cut, old, main, later_step=shifted) == "retime_later"
    for extra in [arrival(cut, 1), arrival(cut, utterance=1), arrival(shifted, utterance=1)]:
        assert p.treatment(cut, old, main + [extra], later_step=shifted) == "retime_earlier"
    assert p.treatment(cut, old, main + [arrival(old, utterance=1)]) == "retime_later"
    raw = dict(spec=spec("A?", " B."), ids=[p.R_ID], roles=["model"], clock_at=[150],
               arrivals=[arrival(10), arrival(110, 1, 30)])
    row = treatment_row("fixture", raw, {"A?": True}, p.SEED)
    assert row["treatment"] == "absorb" and row["blind"]


def test_retime_pair_preserves_prompt_reply_and_wake_mask():
    ids = SimpleNamespace(r=p.R_ID, sleep_k={k: 100 + k for k in (1, 2, 3, 5)},
                          wake_k={k: 200 + k for k in (1, 2, 3, 5)})
    example = dict(id="fixture", input_ids=[1, p.R_ID, 2], model=[0, 1, 1], prompt_len=1)
    receipt = dict(reply=[[2, 3]], think=[])
    ep = dict(ids=example["input_ids"], roles=["env", "model", "model"],
              kinds=[None, "marker", "reply"], clock_at=[0, 25, 26], arrivals=[arrival(0)])
    row, updated = retime_pair(example, receipt, ep, dict(old=25, cut=45, delay_steps=21), ids)
    assert row["input_ids"] == [1, 102, 202, p.R_ID, 2]
    assert row["model"] == [0, 1, 0, 1, 1]
    assert mix.expand_mask(updated["reply"], 5) == [0, 0, 0, 0, 1]
    with pytest.raises(ValueError, match="input crosses"):
        retime_pair(example, receipt, dict(ep, arrivals=[arrival(30, utterance=1)]),
                    dict(old=25, cut=45, delay_steps=21), ids)


def test_splice_variants_use_the_policy_window_and_keep_earliest_bytes():
    ids = SimpleNamespace(r=p.R_ID, sleep_k={k: 100 + k for k in TIMERS},
                          wake_k={k: 200 + k for k in TIMERS})
    example = dict(id="fixture", input_ids=[1, p.R_ID, 2], model=[0, 1, 1], prompt_len=1)
    receipt = dict(reply=[[2, 3]], think=[])
    ep = dict(ids=example["input_ids"], roles=["env", "model", "model"],
              kinds=[None, "marker", "reply"], clock_at=[0, 25, 26], arrivals=[arrival(0)])
    plan = dict(old=25, cut=57, delay_steps=32)
    earliest = retime_pair(example, receipt, ep, plan, ids)
    expected_timing = dict(treatment="retime_later", old=25, cut=57, opening=57, splice=1, timers=[1, 2])
    expected = (dict(example, input_ids=[1, 101, 201, 102, 202, p.R_ID, 2], model=[0, 1, 0, 1, 0, 1, 1],
                     timing_policy=expected_timing),
                dict(reply=[(6, 7)], think=[], model=[(1, 2), (3, 4), (5, 7)], timing_policy=expected_timing))
    assert json.dumps(earliest) == json.dumps(expected)
    choice = p.single_timer(plan, ep["arrivals"])
    row, updated = retime_pair(example, receipt, ep, plan, ids, splice_choice=choice)
    assert row["input_ids"] == [1, 105, 205, p.R_ID, 2]
    assert row["model"] == [0, 1, 0, 1, 1]
    assert row["timing_policy"]["opening"] == 76
    assert updated["reply"] == [(4, 5)]
    assert p.single_timer(plan, ep["arrivals"] + [arrival(76, utterance=1)]) is None
    assert p.single_timer(dict(old=25, cut=56), ep["arrivals"], (5,)) == ((5,), 51)
    assert p.single_timer(dict(old=25, cut=55), ep["arrivals"], (5,)) is None
    assert p.single_timer(dict(old=25, cut=76), ep["arrivals"], (5,)) == ((5,), 51)
    assert p.single_timer(dict(old=25, cut=77), ep["arrivals"], (5,)) is None
    assert p.parse_splice("sleep5_mix:0.5") == ("sleep5_mix", .5)
    for bad in ("sleep5_mix", "sleep5_mix:NaN", "sleep5_mix:1.1", "unknown"):
        with pytest.raises(ValueError, match="timing splice"):
            p.parse_splice(bad)
    episode_ids = [str(i) for i in range(30)]
    half = {sid for sid in episode_ids if p.splice_draw(sid, 1) < .5}
    assert half == {sid for sid in reversed(episode_ids) if p.splice_draw(sid, 1) < .5}
    assert half != {sid for sid in episode_ids if p.splice_draw(sid, 2) < .5}
    assert {sid for sid in episode_ids if p.splice_draw(sid, 1) < .25} < half < set(episode_ids)


def test_pair_wait_contrasts_by_task_and_sentence():
    assert timing_wait.sentence_type('He asked “why?”') == "question"
    assert timing_wait.sentence_type("It is done.") == "statement"
    assert timing_wait.sentence_type("It is") is None
    waits = [dict(id=str(i), task=task, rule=rule, sentence=sentence) for i, (task, rule, sentence) in enumerate(
        [("dolly", "A", "question"), ("dolly", "B", "question"), ("dolly", "B", "question"),
         ("gsm8k", "A", "question"), ("dolly", "A", None), ("dolly", "B", "statement")])]
    controls = [dict(id=sid, task=task, sentence=sentence) for sid, task, sentence in
                [("a", "dolly", "question"), ("b", "dolly", "question"), ("c", "gsm8k", "statement"),
                 ("d", "dolly", "statement")]]
    pairs, coverage = timing_wait.pair_contrasts(waits, controls)
    assert (pairs, coverage) == timing_wait.pair_contrasts(reversed(waits), reversed(controls))
    assert {row["contrast_id"] for row in pairs[:2]} == {"a", "b"}
    assert pairs[2]["contrast_id"] == pairs[0]["contrast_id"]
    assert [row["contrast_id"] for row in pairs[3:]] == [None, None, "d"]
    assert coverage == {"A": dict(total=3, matched=1, coverage=1/3),
                        "B": dict(total=3, matched=3, coverage=1)}
    assert timing_wait.checkin_projection(31053, 451, 1460)["additional_specs"] == 3756


def test_think_job_builder_is_stratified_seeded_and_forces_policy_cut(tmp_path):
    source, prep, out = (tmp_path / name for name in ("source", "prep", "jobs"))
    source.mkdir()
    prep.mkdir()
    (source / "train.jsonl").write_text("fixture\n")
    mix.write_json(prep / "train_report.json", dict(source_sha256=mix.sha256(source / "train.jsonl")))
    plan = [dict(id=f"{task}/{i}", task=task, treatment=kind, old=70 + i, cut=102 + i,
                 input=str(tmp_path / "clean/episodes.jsonl")) for task, size, kind in
            [("dolly", 8, "retime_later"), ("gsm8k", 4, "retime_later"), ("null", 6, "consistent")]
            for i in range(size)]
    mix.write_rows(prep / "train_plan.jsonl", plan)
    mix.write_rows(source / "selection_ids.jsonl", [dict(
        id=row["id"], kind="streaming", input=row["input"],
        provenance=dict(spec_id=row["id"], round=2, cand=1, cell="fixture")) for row in plan])
    build_think_jobs(source, prep, out, count=6, seed=2)
    jobs = list(mix.rows(out / "JOBS.jsonl"))
    selected = stratified_later(plan, 6, 2)
    assert selected == stratified_later(reversed(plan), 6, 2)
    assert {r["id"] for r in selected} != {r["id"] for r in stratified_later(plan, 6, 3)}
    assert sum(row["task"] == "dolly" for row in selected) == 4
    assert [r["export_id"] for r in jobs] == [r["id"] for r in selected]
    for job, row in zip(jobs, selected, strict=True):
        assert job["overrides"] == ["open_at_cut"]
        assert job["timing_policy"] == "think_until_open"
        assert job["cut"] == row["cut"] and job["source_open"] == row["old"]
        assert job["round"] == 2 and job["cand"] == 1


def test_think_resume_uses_thought_at_cut(monkeypatch):
    from rtstream import resume

    driver = resume.ResumeTeacher.__new__(resume.ResumeTeacher)
    driver.I = SimpleNamespace(sleep_ticks=lambda token: 5 if token == 15 else None, t=10)
    e = SimpleNamespace(timing_policy="think_until_open", timing_fresh=True, force_open_step=60, main_done=True,
                        m=SimpleNamespace(tl=SimpleNamespace(clock=59), nxt=1, arrivals=[None], done=False),
                        cur=None, pending="Question?")
    monkeypatch.setattr(resume.T_mod.Teacher, "decide", lambda *a: ([15], None, False))
    assert driver.decide(e, False, False) == ([10], "think", True)
    e.cur = SimpleNamespace(think_closed=True)
    e.pending = ""
    assert driver.decide(e, False, False) == ([10], "think", False)
    assert not e.cur.think_closed
    episode = dict(ids=[21, p.R_ID], roles=["model", "model"], kinds=["think", "marker"], clock_at=[59, 60])
    assert resume.thinking_before_open(episode, p.R_ID, 60)
    assert not resume.thinking_before_open(dict(episode, roles=["env", "model"]), p.R_ID, 60)
    assert not resume.thinking_before_open(dict(episode, clock_at=[58, 60]), p.R_ID, 60)
    job = dict(cut=60, timing_policy="think_until_open")
    assert not resume.needs_full_render(job, dict(episode, reply_start=60), p.R_ID)
    assert resume.needs_full_render(job, dict(episode, reply_start=55), p.R_ID)
    assert resume.needs_full_render(job, dict(episode, kinds=["marker", "marker"]), p.R_ID)


def test_wait_rows_retime_answers_and_preserve_checkins(tmp_path, monkeypatch):
    from analysis.exp02 import p3v3_mix_export
    from analysis.exp02.p3v3_mix_gate import timing_provenance
    from rtstream import p2_filter

    marker_ids = {marker: BASE_VOCAB + i for i, marker in enumerate(MARKERS)}
    tok = SimpleNamespace(
        get_added_vocab=lambda: marker_ids,
        convert_tokens_to_ids=lambda x: marker_ids[x] if isinstance(x, str) else [marker_ids[m] for m in x],
        decode=lambda _: "reply",
    )
    ids = Ids.of(tok)
    monkeypatch.setattr(p3v3_mix_export, "mix_reject", lambda *_: None)
    monkeypatch.setattr(p2_filter, "accept", lambda *_: True)

    def episode(sid, rule, *, opened=715, checkin=None):
        sp = dict(spec("Please wait.", " Calculate two plus two.", wait_rule=rule, wait_window=[0, 14]),
                  id=sid, text="Please wait. Calculate two plus two.", src=sid)
        if rule == "B":
            sp["timing_checkin_delay"] = 437
        tokens, roles, kinds, clocks = [1], ["env"], [None], [0]
        if checkin is not None:
            tokens += [ids.r, 2, ids.end]
            roles += ["model"] * 3
            kinds += ["marker", "reply", "marker"]
            clocks += [checkin, checkin + 1, checkin + 2]
        tokens += [3, ids.r, 4, ids.end]
        roles += ["env", "model", "model", "model"]
        kinds += [None, "marker", "reply", "marker"]
        clocks += [700, opened, opened + 1, opened + 2]
        return dict(spec=sp, ids=tokens, roles=roles, kinds=kinds, clock_at=clocks, prompt_len=0,
                    wait=dict(checkin_step=checkin + 3) if checkin is not None else {},
                    arrivals=[arrival(0), arrival(700, 1)])

    early = episode("early", "A")
    crossed = episode("crossed", "A")
    crossed["arrivals"].append(arrival(730, utterance=1))
    inside = episode("inside", "A", checkin=250)
    late = episode("late", "A", opened=800)
    continued = episode("continued", "A")
    continued["spec"]["units"] += (" Show your work.",)
    continued["spec"]["text"] += " Show your work."
    continued["arrivals"].append(arrival(820, 2))
    good_b = episode("good_b", "B", checkin=437)
    bad_b = episode("bad_b", "B", checkin=438)
    reused, generated = tmp_path / "reused.jsonl", tmp_path / "generated.jsonl"
    reused_episodes = [early, crossed, inside, late, continued]
    mix.write_rows(reused, reused_episodes)
    mix.write_rows(generated, [good_b, bad_b])
    mix.write_rows(tmp_path / "wait_reuse.jsonl",
                   [dict(id=ep["spec"]["id"], input=str(reused), round=0, cand=0)
                    for ep in reused_episodes])
    mix.write_rows(tmp_path / "wait_selection.jsonl",
                   [dict(id=sp["id"], rule=sp["wait_rule"], reuse=sp["wait_rule"] == "A", spec=sp)
                    for sp in (ep["spec"] for ep in [*reused_episodes, good_b, bad_b])])

    pairs, _, report = wait_rows(tmp_path, [generated], tok, labels={"Please wait. Calculate two plus two.": 1.0},
                                 seed=p.SEED, threshold=.5)
    assert report["dropped"] == {"crossed": "input_crossed", "inside": "opening_inside_wait",
                                 "late": "retime_earlier", "bad_b": "invalid_checkin",
                                 "continued": "input_follows_policy_opening"}
    assert report["by_rule"] == {"A": dict(kept=1, retimed=1, dropped=4, pending=0),
                                  "B": dict(kept=1, retimed=1, dropped=1, pending=0)}
    for (row, receipt), source in zip(pairs, (early, good_b), strict=True):
        stored_row, stored_receipt = json.loads(json.dumps([row, receipt]))
        expected = {row["id"]: (row, receipt)}
        manifest = {"inputs": {receipt["input"]: {}}}
        assert timing_provenance(stored_row, stored_receipt, None, manifest, expected)
        stored_row["input_ids"][-2] += 1
        assert not timing_provenance(stored_row, stored_receipt, None, manifest, expected)
        timing = row["timing_policy"]
        assert timing == receipt["timing_policy"]
        assert timing["checkin"] == (437 if source is good_b else None)
        opening = timing["final_opening"]
        assert opening["cut"] == 700 + p.draw(row["id"], 1, "open")
        timers, delay = p.sleep_timers(opening["cut"] - 715)
        assert opening["opening"] == 715 + delay
        i, j = opening["splice"], opening["splice"] + 2 * len(timers)
        assert row["input_ids"][i:j] == [token for timer in timers for token in (ids.sleep_k[timer], ids.wake_k[timer])]
        assert row["model"][i:j] == [1, 0] * len(timers)
        assert row["input_ids"][:i] + row["input_ids"][j:] == source["ids"]
        assert [token for lo, hi in receipt["reply"] for token in row["input_ids"][lo:hi]] == (
            [2, 4] if source is good_b else [4])


def test_wait_semantic_labels_include_every_rendered_final_prefix(tmp_path, monkeypatch):
    from rtstream import p4_sem

    monkeypatch.setattr(timing_wait, "_setup", lambda: ())
    monkeypatch.setattr(p4_sem, "prefixes", lambda sp: sp["rendered"])
    specs, strict, choice, output = (tmp_path / name for name in ("specs", "strict", "choice", "labels"))
    mix.write_json(specs, [dict(id="one", rendered=["structural", "plain", "first final"]),
                           dict(id="two", rendered=["first final", "low score", "second final"])])
    mix.write_json(strict, {"structural": 1, "low score": .1, "first final": 0})
    mix.write_json(choice, {"model": "structural", "threshold": .5})
    timing_wait.write_sem_labels(specs, strict, choice, output)
    assert json.loads(output.read_text()) == {"structural": True, "plain": False, "first final": True,
                                            "low score": False, "second final": True}


def test_eval_opening_lateness_mid_sentence_and_blind_window():
    episode = spec("Could you", " calculate", " this?")
    a = [arrival(10), arrival(100, 1, 85), arrival(210, 2)]
    result = score_timing(episode, a, {"Could you calculate": True},
                          [(90, "Here is an answer."), (110, ""), (288, "Four.")], 400)
    assert result["too_early"] and result["too_late"] and result["mid_sentence"]
    assert result["k0_too_late"] and not result["k0_no_reply"]
    assert result["late_prefixes"] == [2]
    assert result["blind"] == 1
    assert score_timing(episode, a, {}, [], 400)["k0_no_reply"]
    assert not score_timing(episode, a, {}, [], 280)["too_late"]


def test_eval_null_violations_checkins_and_explicit_wait():
    episode = dict(spec("Hmm."), null_remark=True, task="null")
    a = [arrival(0)]
    score = score_timing(episode, a, {}, [(399, "Take your time."), (500, "Take your time.")], 650)
    assert score["checkin_eligible"] and score["checkin_present"] and score["early_checkin"]
    assert score["null_violation"] and not score["openings"]
    assert not score_timing(episode, a, {}, [(400, "Take your time.")], 650)["null_violation"]
    waiting = dict(spec("Could you wait?", " Now calculate."), wait_rule="A", wait_window=[0, 14])
    assert score_timing(waiting, [arrival(0), arrival(700, 1)], {}, [(420, "Take your time.")], 800)["null_violation"]


def test_strict_judge_chat_template_and_fake_logprobs():
    tok = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: (messages, kwargs))
    messages, options = chat_prompt(tok, "  A prefix. \n")
    assert "«A prefix.»" in messages[0]["content"]
    assert options == dict(add_generation_prompt=True, enable_thinking=False, tokenize=False)
    probs = {i: SimpleNamespace(logprob=math.log(w) - 1000) for i, w in enumerate((.1, .2, .3, .4))}
    assert yes_score(probs, {0, 1}, {2}) == pytest.approx(.5)
    assert yes_score(probs, {0}, {8}) == 1
    assert yes_score(probs, {8}, {2}) == 0
    with pytest.raises(ValueError, match="no finite Yes or No"):
        yes_score(probs, {8}, {9})


def test_threshold_sweep_uses_all_observed_cuts(tmp_path):
    rows = [("a", "math", "answerable", .74), ("b", "math", "mid_phrase", .72),
            ("c", "math", "answerable", .98), ("d", "dolly", "no_question", .3)]
    pred = tmp_path / "pred.jsonl"
    for path, data in (
        (tmp_path / "dev.jsonl", [dict(id=i, task=t) for i, t, _, _ in rows]),
        (tmp_path / "labels.jsonl", [dict(id=i, label=g) for i, _, g, _ in rows]),
        (pred, [dict(id=i, score=s) for i, _, _, s in rows]),
    ):
        path.write_text("".join(json.dumps(r) + "\n" for r in data))
    result = sweep(tmp_path, pred)
    assert result["thresholds"][.7]["all"]["n_pred_R"] == 3
    assert result["thresholds"][.8]["all"]["recall"] == .5
    assert result["smallest_precision_90"]["all"]["threshold"] == math.nextafter(.72, 1.)
    assert result["smallest_precision_90"]["all"]["recall"] == 1
    assert result["smallest_precision_90"]["dolly"] is None


def test_strict_labels_ignore_legacy_and_short_pauses(tmp_path):
    run = tmp_path / "runs" / "fixture"
    run.mkdir(parents=True)
    (run / "sem_labels.json").write_text(json.dumps({"A?": True, "A? B.": True, "A? B. C?": True}))
    strict = tmp_path / "strict.json"
    strict.write_text(json.dumps({"A? B.": .8, "A? B. C? D.": 0}))
    episode = spec("A?", " B.", " C?", " D.")
    arrivals = [arrival(0), arrival(80, 1), arrival(109, 2), arrival(190, 3)]
    legacy, _ = label_cache(tmp_path)
    assert p.timeline(episode, arrivals, legacy) == p.timeline(episode, arrivals, legacy, threshold=None)
    assert [s.kind for s in p.states(episode, arrivals, legacy)] == ["R", "R", "R", "R"]
    labels, files = label_cache(tmp_path, [strict], threshold=.8)
    assert files == 0
    assert [s.kind for s in p.states(episode, arrivals, labels, threshold=.8)] == ["N", "N", "N", "R"]
    arrivals[2] = arrival(130, 2)
    assert [s.kind for s in p.states(episode, arrivals, labels, threshold=.8)] == ["N", "R", "N", "R"]
    assert list(p.eligible_prefixes(episode, arrivals)) == [(0, "A?"), (1, "A? B."), (2, "A? B. C?")]


def test_recovery_branch_mask_and_opening_clock():
    ids = SimpleNamespace(r=p.R_ID, sleep_k={5: 105}, wake_k={5: 205})
    ep = dict(ids=[1, 2, p.R_ID, 3], roles=["env", "env", "model", "model"],
              clock_at=[0, 10, 10, 11], arrivals=[arrival(10)], input_end=10)
    parent = dict(input_ids=ep["ids"])
    ex = dict(branch=dict(o=2, delay_s=1), input_ids=[1, 2, 105, 205, p.R_ID, 3],
              model=[0, 0, 0, 0, 1, 1])
    receipt = {"model": [[4, 6]]}
    checks, reasons = check_recovery_branch(ex, receipt, parent, {}, ep, ids)
    assert checks == dict.fromkeys(BRANCH_CHECKS, True) and reasons == []
    _, reasons = check_recovery_branch(dict(ex, model=[0, 0, 0, 1, 1, 1]), receipt, parent, {}, ep, ids)
    assert reasons == ["unmasked_delay", "first_target_is_not_late_r"]
    _, reasons = check_recovery_branch(ex, {"model": [[3, 6]]}, parent, {}, ep, ids)
    assert reasons == ["unmasked_delay", "first_target_is_not_late_r"]
    _, reasons = check_recovery_branch(ex, receipt, parent, {}, dict(ep, input_end=11), ids)
    assert reasons == ["no_post_input_source_opening"]
    for utterance, step in [(0, 20), (1, 61)]:
        interrupted = dict(ep, arrivals=ep["arrivals"] + [arrival(step, utterance=utterance)])
        _, reasons = check_recovery_branch(ex, receipt, parent, {}, interrupted, ids)
        assert reasons == ["arrival_during_delay"]
    later = dict(ep, arrivals=ep["arrivals"] + [arrival(62, utterance=1)])
    _, reasons = check_recovery_branch(ex, receipt, parent, {}, later, ids)
    assert reasons == []


def test_sleeping_listener_branch_is_seeded_and_checks_shifted_arrivals():
    markers = dict(r=p.R_ID, end=98, t=99, sleep={105: 5}, wake={205}, arrive={300}, sleep5=105, wake5=205)
    parent = dict(id="fixture", task="dolly", set="p2v2", prompt_len=1, provenance={"branch": False},
                  input_ids=[1, 105, 205, 300, 105, 205, p.R_ID, 4, 98, 105], model=[0, 1, 0, 0, 1, 0, 1, 1, 1, 1],
                  timing_policy=dict(treatment="retime_later", splice=4, opening=120, timers=[5]))
    receipt = dict(input="fixture.jsonl", question="Example?", source_ids=[], reply=[[7, 8]])
    ep = dict(ids=[1, p.R_ID], roles=["env", "model"], clock_at=[0, 69], arrivals=[arrival(60), arrival(120)])
    candidates = {}
    assert timing_diag.input_phase(parent, markers) == (6, 3, 1, 0)
    collect_sl_branch(candidates, (parent, receipt), ep, markers)
    assert candidates["fixture"][2:] == (6, 120, ep["arrivals"])
    masked_prefix = dict(parent, model=[0, 0] + parent["model"][2:])
    collect_sl_branch(candidates, (masked_prefix, receipt), ep, markers)
    assert not candidates

    delay = sl_branch_delay("fixture", 1)
    late = 120 + 51 * delay
    extras = ep["arrivals"] + [arrival(late + 1, utterance=1)]
    pair, why = sleeping_listener_branch(parent, receipt, 6, 120, extras, markers, seed=1)
    assert why == "ok"
    ex, branch_receipt = pair
    splice = 6 + 2 * delay
    assert ex["id"] == "fixture#slbranch" and ex["provenance"]["branch"] == delay
    assert ex["input_ids"] == parent["input_ids"][:6] + [105, 205] * delay + [p.R_ID, 4, 98]
    assert ex["model"] == [0] * splice + [1, 1, 1]
    assert branch_receipt["model"] == [[splice, splice + 3]]
    assert branch_receipt["reply"] == [[splice + 1, splice + 2]]
    assert mix.check_branch(ex, parent, (p.R_ID, 105, 205))
    for extra in (arrival(121), arrival(late, utterance=1)):
        assert sleeping_listener_branch(parent, receipt, 6, 120, extras + [extra], markers, seed=1) == (
            None, "arrival_during_delay")
    keys = [str(i) for i in range(40)]
    draws = {sid: sl_branch_delay(sid, 1) for sid in keys}
    assert set(draws.values()) == {1, 2, 3, 5}
    assert draws == {sid: sl_branch_delay(sid, 1) for sid in reversed(keys)}
    assert draws != {sid: sl_branch_delay(sid, 2) for sid in keys}


def test_null_trim_ends_at_legal_horizon_and_keeps_reply():
    ids = Ids(t=151669, r=p.R_ID, sleep=151671, end=151681, in_d={}, now_s={},
              sleep_k={k: 152000 + k for k in TIMERS}, wake_k={k: 153000 + k for k in TIMERS})
    sp = dict(spec("A?"), task="null", events=[dict(label="irrelevant", anchor="reply_start")])
    ep = dict(spec=sp, ids=[1, p.R_ID, 3, 151681, 5, ids.sleep],
              roles=["env", "model", "model", "model", "env", "model"],
              kinds=[None, "marker", "reply", "marker", None, "marker"],
              arrivals=[arrival(0), arrival(100, utterance=1)], clock=501, clock_at=[0, 10, 11, 12, 100, 100])
    target = timing_null.trim_target(ep, seed=13)
    assert target == timing_null.trim_target(ep, seed=13)
    assert 300 <= target["end"] - 100 <= 395
    ex = dict(id="fixture", input_ids=ep["ids"], prompt_len=1, model=[0, 1, 1, 1, 0, 1])
    receipt = dict(model=[[1, 4], [5, 6]], reply=[[2, 3]], think=[])
    trim = timing_null.trim_plan(ex, receipt, ep, target, ids)
    row, updated = timing_null.trim_pair(ex, receipt, trim, ids)
    assert row["input_ids"][-1] in ids.sleep_k.values() and ids.sleep not in row["input_ids"]
    assert row["input_ids"][:5] == ex["input_ids"][:5]
    assert [i for i, reply in enumerate(mix.expand_mask(updated["reply"], len(row["input_ids"]))) if reply] == [2]
    assert timing_null.trim_target(dict(ep, arrivals=ep["arrivals"] + [arrival(500)]), seed=13) is None


def test_checkin_gate_uses_wait_suites_only():
    sp = dict(spec("Hmm."), null_remark=True, task="null")
    no_checkin = score_timing(sp, [arrival(0)], {}, [], 650)
    with_checkin = score_timing(sp, [arrival(0)], {}, [(500, "Take your time.")], 650)
    for result in (no_checkin, with_checkin):
        result.update(task="null", absorbed=False, policy_absorb=False, absorption_strict=None, accuracy=None)
    arm = {("null_heldout", 0, "a"): no_checkin, ("wait_b", 0, "b"): with_checkin}
    report = compare(arm, arm)
    assert report["candidate"]["checkin_present"]["rate"] == .5
    assert report["gates"]["checkin_present"]["candidate"] == 1
