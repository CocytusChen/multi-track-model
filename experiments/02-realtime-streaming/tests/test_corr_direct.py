"""the corr direct-address reply cue (RT_CORR_DIRECT) is prompt-only: its head, wording and example
numbers count as cue leaks; the third-person rule still catches "The user said ..."."""
import pytest

import rtstream.p2_filter as pf


@pytest.mark.parametrize("reply,leak", [
    ("Speak to the user directly: the answer is 5.", True),
    ("I won't describe the user in the third person.", True),
    ("Got it, with 28 instead of 33, that makes 9 servings.", False),
    ("Thanks for the correction! With 240 servings, each person gets 4.", False),
])
def test_cue_leak(reply, leak):
    assert pf.cue_leak(reply) is leak


def test_third_person_still_caught():
    assert pf.reply_third_person("The user said they meant 66 instead of 33, so the total is 99.")
    assert not pf.reply_third_person("You said 66 instead of 33, so the total is 99.")


def test_cue_head_registered():
    assert "speak to the user directly, with" in pf._cue_heads()


def test_cue2_per_spec_numbers():
    import rtstream.teacher as T
    cue = T.CORR_DIRECT_CUE2.format(N="14", N2="28")
    assert '"Got it, with 28 instead of 14, ..."' in cue and "{" not in cue
    assert not pf.cue_leak("Got it, with 28 instead of 14, so each box holds 7.")   # the intended form, not a leak
    assert not pf.cue_leak("Got it, with 66 instead of 33, let's redo it.")        # v1 phrase removed (v1 unused)


def test_cue3_no_example_and_leaks():
    import rtstream.teacher as T
    assert "for example" not in T.CORR_DIRECT_CUE3 and "{" not in T.CORR_DIRECT_CUE3
    assert pf.cue_leak("I'll acknowledge the corrected value in your own words: 28.")


def test_template_frame():
    import importlib.util
    import os
    sp = importlib.util.spec_from_file_location("pick", os.path.join("analysis", "exp02", "corr_cue_pick.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    for s in ("Got it, with 28 instead of 14, each box holds 7.", "Okay, so with 30 instead of 15 the total is 45.",
              "Got it, using 2 cans instead of 1, that makes 10."):
        assert m.FRAME.search(s), s
    assert not m.FRAME.search("Thanks for catching that! Twenty-eight changes things.")
    assert m.NEAR.search("Right, with 28 instead of 14 we get")
