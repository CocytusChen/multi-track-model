from analysis.exp02 import checkin_p2_case6_forms as forms


def opening(t):
    return dict(cue_s=t, check_in_like=False, answer_reason=None,
                classification={"answer_like": None}, reopened=False, answered_after=False)


def test_half_open_bins():
    rows = [dict(id="a", opened=True, openings=list(map(opening, [7.98, 8, 9.98, 10, 11.98, 12])))]
    result = forms.summarize(rows, timing=True)
    assert [result["histogram"][str(i)]["hits"] for i in range(7, 13)] == [1, 1, 1, 1, 1, 1]
    assert result["s8_10"]["hits"] == 2
    assert result["s8_12"]["hits"] == 4


def test_terciles_keep_boundary_ties():
    distances = dict(enumerate([0, .1, .1, .1, .4, .5, .6, .7, .8]))
    assert list(forms.terciles(distances).values()) == ["low"]*4 + ["middle"]*2 + ["high"]*3


def test_seed_pairs_remain_in_item():
    rows = [dict(id=i, seed=j, opened=j, openings=[], tercile=g)
            for i, g in enumerate(["low", "low", "high", "high"]) for j in (0, 1)]
    assert forms.summarize(rows)["rate"]["ci95"] == [.5, .5]
    start = [dict(r, opened=0 if r["tercile"] == "high" else 1) for r in rows]
    assert forms.trend(start, rows)["ci95"] == [1, 1]


def test_as_n_preserves_delivered_prefix(monkeypatch):
    calls = []

    def spy(text, heard):
        calls.append((text, heard))
        return True

    monkeypatch.setitem(forms.ev.DETECTORS, "v2", spy)
    state = forms.policy.State(1, 50, 900, "explicit", False)
    spec = {"units": ["uh", " wait", " future"]}
    assert forms.as_n(spec, [], [state], [(450, "You good?")]) == [True]
    assert calls == [("You good?", "uh wait")]
    assert state.kind == "explicit"
