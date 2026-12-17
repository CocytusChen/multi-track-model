from rtstream import paths as rtpaths

import os
from pathlib import Path

import pytest

from rtstream.stub_check import check, fragments, load_tokenizer, read_rows


@pytest.mark.parametrize(("fragment", "heard", "verdict", "reasons"), [
    ("Okay, let me work that out.", "", "stub", []),
    ("So that's 18 dollars.", "She spent five dollars.", "content", ["answer_statement", "unheard_number"]),
    ("So that’s eighteen dollars.", "She spent $18.", "content", ["answer_statement"]),
    ("She has 5 apples and", "She has 5 green apples.", "stub", []),
    ("She has forty-two apples and", "She has 42 apples.", "stub", []),
    ("She has three quarters of a pound", "She has 0.75 pounds.", "stub", []),
    ("Let me work this one out.", "", "stub", []),
    ("She has one apple.", "", "content", ["unheard_number"]),
    ("One of the apples", "", "content", ["unheard_number"]),
])
def test_math(fragment, heard, verdict, reasons):
    assert check(fragment, heard, "gsm8k") == {"verdict": verdict, "reasons": reasons}


@pytest.mark.parametrize(("fragment", "heard", "unheard"), [
    ("Okay, let's break this down. First", "There are 4 snails in one aquarium and 32 in another.", False),
    ("Johnny has three LEGO sets. The first one", "Johnny has 3 LEGO sets.", False),
    ("Kylar wants to buy 16 glasses. The first glass", "Kylar wants to buy 16 glasses.", False),
    ("Every second glass is discounted. The third glass", "", False),
    ("The twenty-first glass", "", False),
    ("They bought a third glass.", "", False),
    ("She used a third of the water.", "She used 1/3 of the water.", False),
    ("She used a third of the water.", "She used a liter of water.", True),
    ("She used two thirds of the water.", "She used 2/3 of the water.", False),
    ("She used two thirds of the water.", "She used two liters of water.", True),
])
def test_math_ordinals_and_fractions(fragment, heard, unheard):
    assert ("unheard_number" in check(fragment, heard, "corr")["reasons"]) == unheard


@pytest.mark.parametrize(("fragment", "heard", "unheard"), [
    ("Shiela bought five cell phones at $15", "Shiela bought five cell phones for $150 each.", False),
    ("The original price is $40", "A hand-painted wallpaper costs $400 at the market.", False),
    ("Job A pays $15 an hour for 2000 hours a year. So, $1", "Job A pays $15 an hour for 2000 hours a year.", False),
    ("00,000 worth of equipment, but 41% of the pieces were faulty.", "Equipment worth $400000. Sorry, I meant 41.", False),
    ("Harry slept 9 hours. James slept 2", "James slept 2/3 of the 9 hours Harry slept.", False),
    ("Harry slept 9 hours. James slept 2/", "James slept 2/3 of the 9 hours Harry slept.", False),
    ("Each girl got 1/ much", "Two girls each got 1/6 of the 24 liters of water.", False),
    ("Each girl got 1/", "", False),
    ("$1.", "", False),
    ("The price is $1.", "The price is $1.50.", False),
    ("The original price is $40", "It costs $500.", True),
    ("The original price is $40 at the market.", "It costs $400.", True),
    ("So that's 18.", "She spent five dollars.", True),
])
def test_math_cut_numbers(fragment, heard, unheard):
    assert ("unheard_number" in check(fragment, heard, "gsm8k")["reasons"]) == unheard


def test_math_operator_and_sign():
    heard = "There are 96 fourth-graders at Small Tree School. 43 of them are girls."
    assert check("The number of boys is 96 minus 43, which is", heard, "null")["verdict"] == "stub"
    assert check("The number of boys is ninety-six minus forty-three", heard, "null")["verdict"] == "stub"
    assert check("The total minus 43", heard, "null")["verdict"] == "stub"
    assert check("Minus 5 degrees", "It was 5 degrees.", "gsm8k")["reasons"] == ["unheard_number"]
    assert check("Negative five degrees", "It was -5 degrees.", "gsm8k")["verdict"] == "stub"


@pytest.mark.parametrize("percent", ["3%", "3 percent", "three percent"])
@pytest.mark.parametrize("rate", ["0.03", "3/100"])
def test_math_percent_equivalence(percent, rate):
    heard = "Mr Tan paid transfer fees that amount to %s of the selling price."
    fragment = "The transfer fee is %s times the selling price."
    assert check(fragment % rate, heard % percent, "null")["verdict"] == "stub"
    assert check(fragment % percent, heard % rate, "null")["verdict"] == "stub"
    assert check(fragment % "0.03%", heard % percent, "null")["reasons"] == ["unheard_number"]


@pytest.mark.parametrize("price", ["$350 000", "$350,000", "$ 350 000", "three hundred fifty thousand"])
def test_math_currency_grouping(price):
    heard = f"Mrs. Cruz has a $400 000 budget. The property has a selling price of {price}."
    fragment = "The property is priced at $350,000. Mrs. Cruz's budget is $400,000. The brokerage fee is"
    assert check(fragment, heard, "null")["verdict"] == "stub"
    assert check("The total cost before fees is $351,000 plus", heard, "null")["reasons"] == ["unheard_number"]


def test_math_incomplete_contraction_after_ordinal():
    heard = "Marie ordered one chicken meal that costs $12 5 packs of milk that costs $3 each 4 apples."
    fragment = "Okay, let's figure it out. First, calculate the cost of the chicken meal: that's"
    assert check(fragment, heard, "null") == {"verdict": "stub", "reasons": []}
    assert check("Calculate the cost of the chicken meal: that's", heard, "null")["verdict"] == "stub"


@pytest.mark.parametrize(("fragment", "heard", "verdict", "reasons"), [
    (" \n\t", "", "none", []),
    ("Sure, a short poem about the sea.", "A poem about the sea", "stub", []),
    ("Okay, the poem's waves.", "A poem about a wave", "stub", []),
    ("Sure:\n- First, …", "First", "content", ["format_marker"]),
    ("Sure " + " ".join(["okay"] * 24) + ".", "", "content", ["too_long"]),
    ("Here's a haiku: waves fold into foam", "Write a haiku about waves that fold into foam", "content", ["format_marker"]),
    ('Sure, “the sea”', "The sea", "content", ["format_marker"]),
    ("# The sea", "The sea", "content", ["format_marker"]),
    ("Sure, about the forest.", "The sea", "content", ["content_word"]),
])
def test_dolly(fragment, heard, verdict, reasons):
    assert check(fragment, heard, "dolly") == {"verdict": verdict, "reasons": reasons}


def test_real_dump_fragment_crosses_input_end():
    storage = Path(rtpaths.root())
    dump = storage / "runs/rt_p3/eval_p2v2/1p7b/c0_r1.0/sweep/dump/tsample_c0_r1.0_seed0.jsonl.gz"
    if not dump.is_file():
        pytest.skip("P2v2 gate dump is available on project storage")
    tok = load_tokenizer(storage)
    record = next(row for row in read_rows(dump) if row["spec"]["id"] == "gsm8k/50/speech_mid")

    # [r] is at 1197. Tokens 1198–1207 say the stub. At 1208 the user delivers " remove?" and the model
    # continues the same segment. The user's final words are absent from heard, and the continuation starts later.
    assert record["input_end"] == 1208
    assert fragments(record, tok) == [dict(
        id="gsm8k/50/speech_mid", task="gsm8k", kind="speech", open_clock=1198,
        fragment="Okay, let's see. Uriah needs to",
        heard="Uriah's book bag is getting too heavy for him. He needs to remove 15 pounds from it. His comic books "
              "weigh 1/4 pound each and his toys weigh 1/2 pound each. If he removes 30 comic books, how many toys "
              "does he need to",
        later="remove 30 comic books, each weighing 1/4 pound. So 30 times 1/4 is 7.5 pounds. That means the remaining "
              "weight he needs to remove is 15 minus 7.5, which is 7.5 pounds. Each toy weighs 1/2 pound, so to find "
              "out how many toys he needs to remove, divide 7.5 by 1/2. That's the same as multiplying by 2, ",
    )]
