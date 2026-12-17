"""box fragments in stripped replies (p2_clean.box_fragments) and the narrow answer-slot rule
(p2_filter.answer_slot_empty)."""
import os

import pytest

from rtstream.p2_filter import answer_slot_empty

S = os.environ.get("RTSTREAM_ROOT", "")
TOK = f"{S}/runs/rt_base_markers"


@pytest.mark.parametrize("reply", [
    "So, 4 × $10 = $40 and 3 × $5 = $15.\n\nHe earns dollars every week.",
    "Adding them: 18 + 24 = 42. \n\nThe final answer is .",
    "Answer: Talia's father is currently years old.",
    "So, Gina kept.",
    "The total cost is.",
])
def test_slot_fires(reply):
    assert answer_slot_empty(reply)


@pytest.mark.parametrize("reply", [
    "There are 65 fish in total. I'm ready to help! If you have any more questions or need further details, feel free to ask.",
    "So Alvin earns fourteen dollars in total.",
    "The answer is 322.\n\nI think that's all. If there's anything else you need help with, feel free to ask!",
    "You're welcome! Let me know if you need anything else. 😊",
    "Got it—this is for your homework! Let me know if you need help with anything else.",
    "The larger box is the better value.",
    "He spent half of his money.",
    "The final answer is \\boxed{6}.",
    "No problem, I'm here to help!",
])
def test_slot_quiet(reply):
    assert not answer_slot_empty(reply)


@pytest.fixture(scope="module")
def pc():
    if not os.path.isdir(TOK):
        pytest.skip("marker tokenizer not available")
    os.environ.setdefault("RT_STRIP_BOX", "1")
    import rtstream.p2_clean as pc
    from transformers import AutoTokenizer
    return pc, AutoTokenizer.from_pretrained(TOK)


def ep(tok, pieces):
    """pieces: [(role, kind, text)] -> a minimal episode dict."""
    ids, roles, kinds = [0], ["env"], ["prompt"]
    for role, kind, text in pieces:
        t = tok.encode(text, add_special_tokens=False)
        ids += t
        roles += [role] * len(t)
        kinds += [kind] * len(t)
    return dict(ids=ids, roles=roles, kinds=kinds, prompt_len=1)


def test_cut_off_fragment_deleted(pc):
    pc, tok = pc
    d = ep(tok, [("model", "reply", "The total number of wheels is \\boxed{"), ("env", "input", " thanks"),
                 ("model", "reply", ". You're welcome!")])
    frag, why, st = pc.box_fragments(d, tok)
    assert why is None and st["box_cut_off_by_input"] == 1
    kept = tok.decode([t for p, t in enumerate(d["ids"]) if d["roles"][p] == "model" and p not in frag])
    assert "boxed" not in kept and kept.startswith("The total number of wheels is") and "welcome" in kept


def test_split_by_input_rejected(pc):
    pc, tok = pc
    d = ep(tok, [("model", "reply", "So she has \\boxed{24"), ("env", "input", " ok"), ("model", "reply", "0} dollars.")])
    _, why, st = pc.box_fragments(d, tok)
    assert why == "box_split_by_input" and st["box_split_by_input"] == 1


def test_closed_box_untouched(pc):
    pc, tok = pc
    d = ep(tok, [("model", "reply", "The final answer is \\boxed{6}."), ("env", "input", " thanks")])
    frag, why, st = pc.box_fragments(d, tok)
    assert not frag and why is None and not st


def test_slot_of_is_narrow():
    assert not answer_slot_empty("Let me know the number of days you have in mind.")
    assert answer_slot_empty("So the total of dollars is.")
