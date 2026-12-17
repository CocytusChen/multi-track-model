"""P0 test 1: stable-prefix tokenization property test (Exp 02 plan 1.3, 2.2).

Random texts (corpus-like English, numbers, punctuation runs, contractions, whitespace and newline runs, random
Unicode including combining marks) are cut at random points and fed in pieces; the concatenation of the emitted ids
must equal `tokenizer.encode(full)`, and nothing emitted may ever change (StableTokenizer raises otherwise).
Run: TOK=<tokenizer dir> N=100000 python -m pytest -q rtstream/tests/test_stable_tok.py   (training venv)
"""

from __future__ import annotations

from rtstream import paths as rtpaths

import os
import random

import pytest

from rtstream.stable_tok import StableTokenizer, StableTokenizerError, is_combining

TOK = os.environ.get("TOK", os.path.join(rtpaths.root(), "cache/huggingface/hub/models--Qwen--Qwen3-1.7B"
                                         "/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"))
N = int(os.environ.get("N", "3000"))

WORDS = ("Tom has 5 apples and gives 3 to Amy . How many are left ? It's 12:30 , don't you think ? He'll pay $4.50 "
         "for 2.5 kg ... \"Quoted\" (parens) [brackets] e.g. U.S. 1,000,000 100% -- well ; ok ! café naïve résumé "
         "Zoë 東京 は 晴れ です 。 Привет мир 🙂 👍🏽 x²").split()
COMBINING = ["́", "̈", "̧", "̃", "⃗", "ͅ"]
SPACES = [" ", "  ", "\n", " \n", "\n\n", "\t", " \t "]


def random_text(rng: random.Random) -> str:
    parts = []
    for _ in range(rng.randint(1, 40)):
        r = rng.random()
        if r < 0.75:
            parts.append(rng.choice(WORDS))
        elif r < 0.85:
            parts.append(str(rng.randint(0, 10 ** rng.randint(1, 8))))
        elif r < 0.92:
            parts.append("".join(rng.choice("abcdefghij") for _ in range(rng.randint(1, 30))))
        else:  # random code points, with combining marks
            parts.append("".join(chr(rng.randint(0x20, 0x2FFF)) if rng.random() < 0.7 else rng.choice(COMBINING)
                                 for _ in range(rng.randint(1, 6))))
        parts.append(" " if rng.random() < 0.85 else rng.choice(SPACES))
    return "".join(parts).rstrip(" ") if rng.random() < 0.5 else "".join(parts)


def random_units(text: str, rng: random.Random) -> list[str]:
    """Cut at random positions (not only word ends)."""
    cuts = sorted(rng.sample(range(1, len(text)), k=min(len(text) - 1, rng.randint(0, 12)))) if len(text) > 1 else []
    return [text[a:b] for a, b in zip([0] + cuts, cuts + [len(text)])]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOK)


def run(tok, units, finals):
    st = StableTokenizer(tok)
    out = []
    for i, (u, f) in enumerate(zip(units, finals)):
        out += st.feed(u, unit_final=f, turn_end=(i == len(units) - 1))
    return out


def test_random_splits(tok):
    """Arbitrary cut points, no unit marked final: the strictest stability check (holds only the last chunk)."""
    rng = random.Random(0)
    bad = 0
    for _ in range(N):
        text = random_text(rng)
        units = random_units(text, rng)
        got = run(tok, units, [False] * len(units))
        want = tok.encode("".join(units), add_special_tokens=False)  # the tokenizer applies its own NFC
        if got != want:
            bad += 1
            assert got == want, (text, units)
    assert bad == 0


def test_speech_units_final(tok):
    """ASR-style units: ' word' pieces marked final (the next unit starts with one space)."""
    rng = random.Random(1)
    for _ in range(N):
        words = [rng.choice(WORDS) for _ in range(rng.randint(1, 30))]
        units = [w if i == 0 else " " + w for i, w in enumerate(words)]
        finals = [True] * len(units)
        # a unit that starts with a combining mark cannot follow a final unit: the source must hold instead
        for i in range(1, len(units)):
            if units[i] and (is_combining(units[i][0]) or not units[i].startswith(" ")):
                finals[i - 1] = False
        got = run(tok, units, finals)
        assert got == tok.encode("".join(units), add_special_tokens=False), units


def test_combining_after_final_is_rejected(tok):
    st = StableTokenizer(tok)
    st.feed("cafe", unit_final=True)
    with pytest.raises(StableTokenizerError):
        st.feed("́ au lait")


def test_nothing_emitted_before_final_changes(tok):
    """Emission is monotone: the ids emitted after each unit are a prefix of the final tokenization."""
    rng = random.Random(2)
    for _ in range(min(N, 2000)):
        text = random_text(rng)
        units = random_units(text, rng)
        st = StableTokenizer(tok)
        want = tok.encode("".join(units), add_special_tokens=False)
        for i, u in enumerate(units):
            st.feed(u, turn_end=(i == len(units) - 1))
            assert st.ids == want[:len(st.ids)]


@pytest.mark.parametrize("case", ["ontime", "delayed", "none"])
def test_speech_punctuation_cases(tok, case):
    """Speech units under each punctuation case (incl. delayed punctuation as its own unit) give the one-shot
    tokenization of their concatenation; the source's final flags never trigger a StableTokenizerError."""
    from rtstream import arrival
    rng = random.Random(3)
    texts = ["Natalia sold clips to 48 of her friends in April. Then she sold half as many clips in May. "
             "How many clips did Natalia sell altogether in April and May?",
             "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
             "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
             "Is it ok (really) to say \"hello\", then 3.5 or 2,000; or: wait!? Yes."]
    for k in range(min(N, 3000)):
        x = texts[k % len(texts)]
        units = arrival.speech(x, random.Random(k), arrival.Params(punct=case))
        st = StableTokenizer(tok)
        got = []
        for u in units:
            got += st.feed(u.text, unit_final=u.final, turn_end=u.turn_end)
        assert got == tok.encode("".join(u.text for u in units), add_special_tokens=False), [u.text for u in units]
        assert all(u.punct == case for u in units)
        if case == "none":
            assert not any(u.text.rstrip()[-1:] in ".?!" for u in units if not u.filler), [u.text for u in units]
        assert all(a.t <= b.t for a, b in zip(units, units[1:]))
