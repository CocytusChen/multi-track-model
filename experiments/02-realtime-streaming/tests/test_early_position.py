"""Standard well-posed content-early metric (analysis/exp02/early_position.py)."""
import pytest

from analysis.exp02.early_position import boundaries_of, dump_units, early_position_metrics, norm, position


def sentence_final(text):
    return text.strip().rstrip("\"')]} ").endswith((".", "?", "!"))


SPEC = dict(task="dolly", kind="speech", id="dolly/0/speech_mid",
            text="What is it? Tell me more. Use two words. No commas.",
            constraints=[dict(text="Use two words."), dict(text="No commas.")])
UNITS = ["What", "is", "it?", "Tell", "me", "more.", "Use", "two", "words.", "No", "commas."]


def arrivals(onsets_and_arrivals):
    """[clock, utt 0, unit index, 1 token, onset] per unit."""
    return [[arr, 0, i, 1, onset] for i, (onset, arr) in enumerate(onsets_and_arrivals)]


# unit i is spoken over [10 i, 10 i + 8) and arrives at 10 i + 8
ARR = arrivals([(10 * i, 10 * i + 8) for i in range(len(UNITS))])


def test_norm_and_boundaries():
    assert norm("Uh, What is IT?") == "whatisit"
    request, c1, c2 = boundaries_of(SPEC)
    assert request == len(norm("What is it? Tell me more."))
    assert c1 == request + len(norm("Use two words.")) and c2 == c1 + len(norm("No commas."))


@pytest.mark.parametrize("clock,expected", [
    (19, "i_mid"),     # after "is": mid-sentence
    (29, "iii"),       # after "it?": a sentence end inside the request (more request follows)
    (59, "ii"),        # after "more.": request complete (k = 0, training P(end) 0.43)
    (61, "i_blind"),   # "Use" in progress after the request end: blind window
    (89, "ii"),        # after "words.": one constraint complete (k = 1, 0.49)
    (3, "i_mid"),      # nothing arrived yet
])
def test_position_categories(clock, expected):
    assert position(clock, ARR, UNITS, SPEC, sentence_final) == expected


def test_word_in_progress_mid_sentence_stays_mid():
    assert position(21, ARR, UNITS, SPEC, sentence_final) == "i_mid"   # "it?" in progress after "is"


def fake_decode(ids):
    vocab = {1: "<|rt_in_1|>", 2: " What", 3: " is", 4: " it?", 5: "<|rt_now_2|>"}
    return "".join(vocab[i] for i in ids)


def test_dump_units_splits_same_clock_arrivals_by_token_count():
    row = dict(spec=dict(id="x"), ids=[1, 2, 5, 3, 4, 9], roles=["env", "env", "env", "env", "env", "model"],
               clock_at=[8, 8, 18, 18, 18, 19],
               arrivals=[[8, 0, 0, 1, 0], [18, 0, 1, 1, 10], [18, 0, 2, 1, 12]])
    assert dump_units(row, fake_decode) == ["What", "is", "it?"]


def test_dump_units_rejects_missing_tokens():
    row = dict(spec=dict(id="x"), ids=[2], roles=["env"], clock_at=[8], arrivals=[[8, 0, 0, 2, 0]])
    with pytest.raises(ValueError, match="arrival tokens"):
        dump_units(row, fake_decode)


def test_metrics_shares_and_well_posed():
    base = dict(arrivals=ARR, ids=[], roles=[], clock_at=[])
    rows = [dict(base, spec=SPEC, open=59), dict(base, spec=SPEC, open=19), dict(base, spec=SPEC, open=None),
            dict(base, spec=dict(SPEC, task="gsm8k"), open=19)]
    # dump_units needs timeline tokens; these rows have none, so supply the units directly
    import analysis.exp02.early_position as ep
    orig = ep.dump_units
    ep.dump_units = lambda row, decode: UNITS
    try:
        out = ep.early_position_metrics(rows, lambda r: (r["open"] is not None, r["open"]), None, sentence_final)
    finally:
        ep.dump_units = orig
    assert out["episodes"] == 3                      # the gsm8k row is not counted
    assert out["content_early"] == pytest.approx(66.7)
    assert out["ii"] == pytest.approx(33.3) and out["i_mid"] == pytest.approx(33.3)
    assert out["well_posed"] == pytest.approx(33.3) and out["well_posed_excl_blind"] == pytest.approx(33.3)


def test_metrics_none_without_dolly_speech():
    rows = [dict(spec=dict(task="dolly", kind="paste"), arrivals=[], ids=[], roles=[], clock_at=[])]
    assert early_position_metrics(rows, lambda r: (False, None), None, sentence_final) is None
