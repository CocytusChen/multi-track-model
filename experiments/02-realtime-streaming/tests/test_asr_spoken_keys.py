"""B6 key-span regressions sampled from the interrupted A2 run."""
import pytest

from analysis.exp02.asr_align import align, apply_edits
from analysis.exp02.asr_pipe import aligned_row, assignment_partition


@pytest.mark.parametrize(("written", "spoken"), [
    ("neighbouring", "neighboring"), ("emphasise", "emphasize"), ("capitalised", "capitalized"),
    ("organise", "organize"), ("theatre", "theater"), ("catalogues", "catalogs"),
    ("*", "asterisk"), ("/", "slash"), ("#", "hash"), ("&", "and"), ("&", "ampersand"),
    ("%", "percent"), ("%", "per cent"), ("+", "plus"), ("=", "equals"), ("@", "at"),
])
def test_spelling_and_symbol_equivalence(written, spoken):
    for source, target in [(written, spoken), (spoken, written)]:
        before, after = f"Read {source} here", f"read {target} here"
        result = align(before, after, constraints=[{"text": before}])
        assert result["wer"] == 0
        assert not result["key_spans"]
        assert apply_edits(before, result["edits"]) == after

        before, after = f'Use "{source}" verbatim', f"use {target} verbatim"
        result = align(before, after)
        assert result["key_garbled"]
        assert result["key_spans"][0]["key_class"] == "constraint_word"


@pytest.mark.parametrize(("source", "hypothesis", "garbled"), [
    ("Emphasise with *asterisks* around them.", "emphasize with asterisk asterisks around them", False),
    ("Separate neighbouring parts with three asterisks (***).",
     "separate neighboring parts with three asterisks asterisk", False),
    ("Travel at 7km/hr.", "travel at seven k m slash h r", False),
    ("Include the symbol *.", "include the symbol asterisk", True),
    ("Include the symbol asterisk.", "include the symbol *", True),
    ("Include the symbol *.", "include the symbol", True),
    ("Use British spelling and write colour.", "use british spelling and write color", True),
    ("Use five letters to write colour.", "use five letters to write color", True),
    ("Print the literal `50%`.", "print the literal fifty per cent", True),
    ("Print the literal `x+y`.", "print the literal x plus y", True),
    ("Keep the hash next to the handle.", "keep the math next to the handle", True),
])
def test_equivalence_in_context(source, hypothesis, garbled):
    result = align(source, hypothesis, constraints=[{"text": source}])
    assert result["key_garbled"] == garbled
    assert apply_edits(source, result["edits"]) == hypothesis


# Each pair is a protected excerpt of an A2 transcript and its ASR hypothesis.
# IDs identify the original rows in a2_20261130T210156Z/train.
A2_PAIRS = [
    ("corr/2263", "75% of her blouses", "seventy five per cent of her blouses"),
    ("corr/2263", "25% of her slacks", "twenty five per cent of her slacks"),
    ("dolly/612", "every letter lowercase;", "every letter lower case"),
    ("gsm8k/561", "a 10-pound dumbbell", "a ten pound dumbbell"),
    ("gsm8k/4141", "$.10 for every square foot", "ten cents for every square foot"),
    ("corr/791", "six 5-star reviews", "six five star reviews"),
    ("gsm8k/2348", "misses 1/4 of the field goals", "misses one four of the field goals"),
    ("gsm8k/4013", "18-month magazine subscription", "eighteen month magazine subscription"),
    ("gsm8k/4013", "$0.25 off each", "twenty five cents off each"),
    ("corr/2982", "3/5 of the mangoes", "three five of the mangoes"),
    ("formats/fr_755", "a JSON object", "a j s o n object"),
    ("null/959", "1/6 cup", "one six cup"),
    ("corr/1201", "400-ml bottles", "four hundred m l bottles"),
    ("corr/3165", "a two-day trip", "a two day trip"),
    ("dolly/5418", "introduced by P.S.", "introduced by p s"),
    ("null/38", "7 liters of milk", "seven litres of milk"),
    ("general/fr_1198", "is cool/important.", "is cool important"),
    ("general/fr_1", "February 6", "february sixth"),
    ("null/fr_1404", "3544, 3554, 3564, 3572, 3576.", "thirty five forty four thirty five fifty four "
     "thirty five sixty four thirty five seventy two thirty five seventy six"),
    ("corr/1600", "21 CDs.", "twenty one c ds"),
    ("null/fr_536", "annual gain be Rs.4500.", "annual gain be r s four thousand five hundred"),
    ("null/3338", "$0.95 and a glass", "ninety five cents and a glass"),
    ("null/3338", "$4.65 on a sandwich", "four dollars and sixty five cents on a sandwich"),
    ("gsm8k/407", "15 eBook readers", "fifteen e book readers"),
    ("lmath/fr_1699", "5x5x5 cube", "five x five x five cube"),
    ("null/146", "In 2010,", "in twenty ten"),
    ("dolly/5246", "move/sway during music", "move sway during music"),
    ("dolly/1873", "Use markdown emphasis", "use mark down emphasis"),
    ("null/3652", "3500 gold coins", "thirty five hundred gold coins"),
    ("null/3697", "$.01 a word", "one cent a word"),
    ("null/115", "One-third are blue", "one third are blue"),
    ("corr/3303", "123 pennies", "a hundred twenty three pennies"),
    ("dolly/2381", "all-caps words", "all caps words"),
    ("gsm8k/fr_438", "(-2 , -3), (4, -3) and (28, 7)", "minus two minus three four minus three and twenty eight seven"),
    ("null/2335", "2/3rds with oil", "two slash three r d s with oil"),
    ("null/2335", "1/3rd with vinegar", "one third with vinegar"),
    ("null/2335", "5 g/ml", "five g slash m l"),
]


@pytest.mark.parametrize(("item_id", "source", "hypothesis"), A2_PAIRS)
def test_a2_spoken_equivalents(item_id, source, hypothesis):
    result = align(source, hypothesis, constraints=[{"text": source}])
    assert not result["key_spans"], (item_id, result["key_spans"])
    assert apply_edits(source, result["edits"]) == hypothesis
    assert len(result["align"]) == len(hypothesis.split())


@pytest.mark.parametrize(("source", "hypothesis"), [
    ("e.g. pears", "e g pears"),
    ("allcaps", "all caps"),
    ("two-thirds", "two thirds"),
    ("2005", "twenty oh five"),
    ("June 21st", "june twenty first"),
    ("February 6", "february the sixth"),
    ("1/6", "one sixth"),
    ("$4.65", "four dollars sixty five cents"),
    ("€1.50", "one euro and fifty cents"),
    ("$1.30", "a dollar and thirty cents"),
    ("cool/important", "cool slash important"),
    ("5x5x5", "five times five times five"),
])
def test_other_spoken_equivalents(source, hypothesis):
    assert not align(source, hypothesis, constraints=[{"text": source}])["key_spans"]


@pytest.mark.parametrize(("item_id", "source", "hypothesis", "changes", "partition"), [
    ("gsm8k/2844", "Jennifer has ten pears, 20 oranges", "jennifer has ten pairs twenty oranges",
     [("pears", "pairs", "content_noise")], "answer_noise"),
    ("corr/3215", "Her sister gave her another 9 daisies", "her sister gave her another nine days",
     [("daisies", "days", "content_noise")], "answer_noise"),
    ("general/fr_808", "knight", "night", [("knight", "night", "content_noise")], "answer_noise"),
    ("dolly/1752", "Your reply should begin and end", "your reply should begin in end",
     [("and", "in", "function_filler")], "answer_noise"),
    ("null/4009", "hmm, um", "him um", [("hmm", "him", "function_filler")], "answer_noise"),
    ("null/fr_986", "uh", "are", [("uh", "are", "function_filler")], "answer_noise"),
    ("gsm8k/1031", "$500/month", "five hundred dollars a month", [("", "a", "function_filler")], "answer_noise"),
    ("dolly/4289", 'begin paragraph 1 with "farmer"', "begin paragraph one with the farmer",
     [("", "the", "constraint_word")], "cant_tell_candidates"),
    ("dolly/3324", 'Write so that "c" appears at least 2 times', "right so that sea appears at least two times",
     [("write", "right", "constraint_word"), ("c", "sea", "constraint_word")], "cant_tell_candidates"),
    ("gsm8k/fr_1880", "What is the K-weight of 450?", "what is the k weight of four hundred",
     [("#:450", "#:400", "value")], "key_rejected"),
    ("general/fr_1", "February 6, 2023", "february sixth twenty twenty",
     [("#:2023", "#:20", "value"), ("", "#:20", "value")], "key_rejected"),
    ("corr/fr_1046", "Rs.21600", "r s twenty one thousand and six",
     [("#rupee:21600", "#rupee:21006", "value")], "key_rejected"),
    ("corr/1349", "$0.4", "four cents", [("#dollar:0.4", "#dollar:0.04", "value")], "key_rejected"),
    ("dolly/2992", "Write it without any commas", "write it without any comets",
     [("commas", "comets", "constraint_word")], "cant_tell_candidates"),
    ("dolly/3904", "Everything you write must parse as JSON", "everything you write must pass as j s o n",
     [("parse", "pass", "constraint_word")], "cant_tell_candidates"),
    ("dolly/2184", "Include no fewer than 3 bracketed placeholders", "include no fewer than three bracketed placers from",
     [("placeholders", "placers", "constraint_word"), ("", "from", "function_filler")], "cant_tell_candidates"),
    ("null/2664", "the size per song is 5MB", "the size per song is five and",
     [("mb", "and", "unit_word")], "cant_tell_candidates"),
])
def test_a2_change_scope(item_id, source, hypothesis, changes, partition):
    constraints = [{"text": source}] if item_id.startswith("dolly/") else []
    result = align(source, hypothesis, constraints=constraints)
    observed = [(c["before"], c["after"], c["key_class"]) for c in result["key_spans"] + result["non_key_spans"]]
    assert sorted(observed) == sorted(changes), item_id
    assert assignment_partition(result) == partition
    if partition == "answer_noise":
        assert not result["key_spans"]
    assert apply_edits(source, result["edits"]) == hypothesis


@pytest.mark.parametrize(("source", "hypothesis"), [
    ("-$4.65", "four dollars and sixty five cents"),
    ("1/6", "one fifth"),
    ("one-third", "two thirds"),
    ("JSON", "j s o"),
    ("50%", "fifty cents"),
])
def test_different_keys_are_still_flagged(source, hypothesis):
    result = align(source, hypothesis, constraints=[{"text": source}])
    assert result["key_changed"] or result["key_garbled"]
    assert apply_edits(source, result["edits"]) == hypothesis


@pytest.mark.parametrize(("source", "hypothesis"), [
    ("John sells 20 woodburning for $15 each", "john sells twenty wood burning for fifteen dollars each"),
    ("not obviously related to everyday experience", "not obviously related to every day experience"),
    ("totaled $322 billion", "totaled three hundred twenty two billion dollars"),
    ("$1.5 million", "one point five million dollars"),
    ("two thousand dollars", "$2 thousand"),
    ("Use a ```json code fence", "use a jason code fence"),
    ("Use a `json` code fence", "use a j s o n code fence"),
    ("Read `req.body.id`", "read rec body i d"),
    ("Read\n```js\nreq.body.id\n```", "read j s wreck body i d"),
    ("at a ratio of 2:3", "at a ratio of two to three"),
    ("the ratio of horses to cows is 4:1", "the ratio of horses to cows is four one"),
    ("February 6", "sixth of february"),
    ("Then someone steals 1", "then some one steals one"),
])
def test_residual_spoken_equivalents(source, hypothesis):
    result = align(source, hypothesis, constraints=[{"text": source}])
    assert not result["key_spans"]
    assert not result["non_key_spans"]
    assert apply_edits(source, result["edits"]) == hypothesis


@pytest.mark.parametrize(("source", "hypothesis", "key_class", "partition"), [
    ("20-pound boxes", "twenty ounce boxes", "unit_word", "cant_tell_candidates"),
    ("400-ml bottles", "four hundred liter bottles", "unit_word", "cant_tell_candidates"),
    ("How many trips per week?", "how many trips per month", "unit_word", "cant_tell_candidates"),
    ("She drank 4/5 of it", "she drank four or five of it", "value", "key_rejected"),
    ("The pH is 0.5", "the p h is zero point five one", "value", "key_rejected"),
    ("February 6", "march sixth", "value", "key_rejected"),
    ("a ratio of 2:3", "a ratio of two to four", "value", "key_rejected"),
    ('Say "in the house"', "say in a house", "constraint_word", "cant_tell_candidates"),
    ("Everything you write must parse as JSON.", "everything you write must pass as j s o n",
     "constraint_word", "cant_tell_candidates"),
    ("Everything you write must parse as JSON.", "everything you write must parse as jason",
     "constraint_word", "cant_tell_candidates"),
])
def test_key_partition(source, hypothesis, key_class, partition):
    result = align(source, hypothesis)
    assert {c["key_class"] for c in result["key_spans"]} == {key_class}
    assert assignment_partition(result) == partition


def test_open_quoted_text_is_ordinary_noise():
    result = align('Who says "I am a knight"?', "who says i am a night")
    assert not result["key_spans"]
    assert [c["key_class"] for c in result["non_key_spans"]] == ["content_noise"]


def test_json_code_fence_label_from_a2():
    source = "Format the whole reply as valid JSON; a ```json code fence around it is fine."
    hypothesis = "format the whole reply as valid j s o n ajac on code fence around it is fine"
    result = align(source, hypothesis, constraints=[{"text": source}])
    assert assignment_partition(result) == "answer_noise"
    assert not result["key_spans"]
    assert apply_edits(source, result["edits"]) == hypothesis


def test_a2_irrelevant_remark_is_ordinary_noise():
    source = "I hope the weather stays nice today."
    hypothesis = "i hope the weather stays nice to"
    row = aligned_row(dict(id="null/3239", text=source, tts_graphemes=source, seed=7, level="light",
                           constraints=[{"text": source}], hypothesis={"text": hypothesis}))
    noise = row["asr_noise"]
    assert assignment_partition(noise) == "answer_noise"
    assert [c["key_class"] for c in noise["non_key_spans"]] == ["content_noise"]
