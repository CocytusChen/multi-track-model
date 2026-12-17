from analysis.exp02 import checkin_p2_v3_rescore as v3


def opening(t, close=32, text="You good?", detected=True):
    # Same unmasked content/closure result as forms.describe.
    result = v3.gate.classify(400, detected, close, text, "42")
    return dict(window_s=t, check_in_like=detected, answer_reason=result["answer_like"])


def window(*openings):
    return dict(family="ask_wait", openings=openings)


def test_boundary_no_upper_bound_and_strict_switch():
    assert v3.score_window(window(opening(7.99)))["first"] == "early"
    for t in (8, 15):
        row = window(opening(t))
        assert not v3.score_window(row)["violation"]
        assert v3.score_window(row)["allowed_s"] == t
        assert v3.score_window(row, allowance=False)["violation"]
    assert not v3.score_window(window())["violation"]


def test_second_opening_and_first_violation():
    first = v3.score_window(window(opening(8), opening(9)))
    assert first["first"] == "second" and first["allowed_s"] == 8
    early = v3.score_window(window(opening(7), opening(9)))
    result = v3.summarize([(1, first), (1, early)])
    assert result["window_reasons"] == dict(early=1, not_genuine=0, second=1)
    assert result["opening_reasons"] == dict(early=1, not_genuine=0, second=2)
    assert result["violation"]["hits"] == 2


def test_genuineness():
    for o in (opening(8, close=None), opening(8, close=33), opening(15, text="Still there, 42?"),
              opening(8, text="#### 7"), opening(8, detected=False)):
        assert v3.score_window(window(o))["first"] == "not_genuine"


def test_b2_unavailable():
    assert v3.case6({}, {})["B2"] == "unavailable"


def test_null_preserves_other_hits_and_nonexplicit_rows():
    item = ("wait_a", 1)
    windows = {(*item, seed): dict(window(opening(8)), opened=True, other_null=bool(seed))
               for seed in range(2)}
    events = [(item, 1), (item, 1), (("null_heldout", 2), 1)]
    data = dict(windows=windows, events=dict(null_violation=events))
    rows = v3.null_rows(data, {k: v3.score_window(r) for k, r in windows.items()})
    assert rows == [(item, 0), *events[1:]]


def test_paired_panel_retains_draws_per_item():
    keys = [(item, draw) for item in ("a", "b") for draw in range(4)]
    base = {k: dict(window(opening(7)), raw="wait") for k in keys}
    model = {k: dict(window(opening(8 if k[1] < 2 else 7)), raw="wait") for k in reversed(keys)}
    result = v3.panel_stats(model, base)
    assert result["rate"]["ci95"] == [.5, .5]
    assert result["delta"]["ci95"] == [-.5, -.5]


def test_overlapping_reasons_are_exclusive():
    row = window(opening(6, detected=False), opening(7, close=None))
    assert v3.score_window(row)["failures"] == ["early", "second"]
