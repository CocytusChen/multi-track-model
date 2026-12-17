import json

import pytest

from analysis.exp02 import extractor_audit2 as audit


@pytest.mark.parametrize("position", ["inside", "after", "in_reply"])
def test_corrected_problem(position):
    change = "Sorry, I meant 21 instead of 20."
    spec = dict(task="corr", text="20 plus 100?", gold="121", event_pos=position,
                event_text=change, events=[dict(text=change)])
    if position == "inside":
        spec.update(text=spec["text"]+" "+change, events=[])
    assert audit.question(spec).count(change) == 1
    spec["gold"] = "unknown"
    with pytest.raises(ValueError):
        audit.question(spec)


def test_jobs(tmp_path, monkeypatch):
    from analysis.exp02 import retention_r1_judge as judge

    pool = []
    for task, models in [("gsm8k", ["W2"]), ("corr", audit.MODELS)]:
        for m in models:
            for s in ("11", "00", "01"):
                for i in range(250):
                    k = dict(task=task, model=m, stratum=s, id=f"{s}/{i}")
                    pool.append((k, dict(problem=f"{m}/{s}/{i}", gold="4", reply="4" if i else "", replies=[])))
    audit.draw(pool, tmp_path)
    monkeypatch.setattr(judge, "generate", lambda items, **kw: ["CORRECT"]*len(items))
    seen = set()
    for name in ("w2", "corr", "corr2"):
        dest = tmp_path / name
        audit.judge(dest)
        with pytest.raises(FileExistsError):
            audit.judge(dest)
        keys = audit.judged(dest)
        assert sum(k["stratum"] == "01" for k in keys) == len(keys)//2
        for k in keys:
            ident = k["task"], k["model"], k["id"]
            assert ident not in seen
            seen.add(ident)
        if name == "corr":
            sample = audit.first.load(dest / "reader.jsonl")
            assert len(sample) == 40
            assert len({(k["model"], k["stratum"]) for k in keys if k["reader_line"]}) == 9
            audit.first.write(dest / "labels.jsonl",
                              (dict(sha256=audit.first.digest(r), verdict="CORRECT") for r in sample))
            assert audit.agreement(dest, keys)["n"] == 40
        path = dest / "judge.jsonl"
        results = audit.first.load(path)
        results[0]["raw"] = "CORRECT."
        path.write_text("".join(json.dumps(r)+"\n" for r in results))
        with pytest.raises(ValueError, match="verdict"):
            audit.judged(dest)


def test_paired_problem_and_stratification():
    frame, keys = [], []
    for model in audit.MODELS:
        for i in range(20):
            for seed in range(2):
                for suite in ("content", "wait_a"):
                    for s in ("01", "00"):
                        r = dict(task="gsm8k", model=model, suite=suite, seed=seed, id=f"{i}/{s}",
                                 problem_id=i, stratum=s, b=False, timing=s=="01", early=False)
                        frame.append(r)
                        if s == "01" or seed == 0:
                            w = 1 if s == "01" else 2
                            keys.append(dict(r, population=80, sampled=80//w, weight=w,
                                             judge=s=="01" and i < 10))
    result = audit.analyze("gsm8k", frame, keys, reps=500)
    assert result["problems"] == 20
    assert result["bar"]["point"] == 22
    r = result["models"]["A_rqb"]
    assert r["corrected"]["point"] == 25
    assert r["corrected"]["ci95"][0] < 20
    assert r["delta"]["ci95"] == [0, 0]
    assert r["corrected_pass"] and not r["old_pass"]
    assert r["fpr"]["point"] == pytest.approx(100/3)
    assert r["recall"]["point"] == 100
    with pytest.raises(ValueError, match="cell"):
        audit.analyze("gsm8k", frame, keys[:-1], reps=100)
