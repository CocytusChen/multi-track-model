"""Check what an opening says before the main input's last arrival."""

from rtstream import paths as rtpaths

import argparse
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
import gzip
import json
import os
from pathlib import Path
import re

from analysis.exp02.future_mention import NUMW, STOP, UNITS as MEASURE_UNITS, USYN
from analysis.exp02.ood_asr import NUMBER_WORDS, QUOTED
from analysis.exp02.p3_metrics import derive_kinds, reply_segments
from rtstream.format import ENV, MODEL, ENV_MARKERS, TS_IDS
from rtstream.p2_filter import _num
from rtstream.spoken_math import ORD, ORD_UNITS, PLAIN_RE, SCALES, TENS, _num as _spoken_num
from smodel.rl.episodes import stream_answer


MATH_TASKS = frozenset({"gsm8k", "corr", "null", "lmath"})
DOLLY_MAX_WORDS = 20
LATER_MAX_CHARS = 300
VERDICTS = ("none", "stub", "content")
STUB_LEXICON = frozenset("""
sure okay ok alright got it yes right let me think moment second sec so you want you'd like you're asking
happy to help here give one idea question about that this short
could would please sorry tell clarify mean which what list item way
""".split())   # 30 Nov review: clarification-question vocabulary (a stub that asks back commits no content)

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
FORMAT = re.compile(
    r"^[ \t]*(?:[-+*•–—>][ \t]+|\(?\d+[.)][ \t]+|[A-Za-z][.)][ \t]+|#{1,6}(?:\s|$))"
    r"|^[ \t]*(?:\*\*[^*\n]+\*\*|={2,}|-{2,})[ \t]*$|:\s*\S|:\s*$"
    r'|(?<!\w)["“](?=\S|\s*$)',
    re.MULTILINE,
)

# The P2 filter imports the shared extractors at their call sites. Also recognize the short spoken conclusion
# in the checker calibration ("So that's 18 dollars"), which the shared final-answer labels do not cover.
SPOKEN_CONCLUSION = re.compile(r"(?:^|(?<=[.!?])\s+)(?:so,?\s+)?that(?:['’]s| is)\s+", re.I)
FRACTION_TOKEN = PLAIN_RE["fraction"].pattern
COMPOUND_ORDINAL = rf"(?:{'|'.join(TENS)})[-–](?:{'|'.join(ORD_UNITS)})s?\b"
CURRENCY = "$€£"
DIGIT_TOKEN = (rf"(?<![\w.])-?(?:[{CURRENCY}][ \t]*-?)?"
               r"(?:(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\d)|\d+(?:,\d+)*)(?:\.\d+)?|\.\d+)"
               r"(?:[ \t]*/)?")
NUMBER_TOKEN = re.compile(rf"(?:[{CURRENCY}][ \t]*)?(?:{FRACTION_TOKEN})|{DIGIT_TOKEN}|{COMPOUND_ORDINAL}"
                          r"|[a-z]+(?:['’][a-z]+)*|\S", re.I)
HYPHENATED_WORD = re.compile(r"(?<=[a-z])[-–](?=[a-z])", re.I)
NUMBER_SEPARATORS = re.compile(rf"[\s,{CURRENCY}]")
NON_DIGITS = re.compile(r"\D")
ONE_UNITS = MEASURE_UNITS | USYN.keys() | frozenset("""
second apple apples person people piece pieces item items time times degree degrees half halves quarter quarters
""".split())
LARGE_SCALES = {"billion": 10**9, "trillion": 10**12}
ONE_FOLLOWERS = ONE_UNITS | SCALES.keys() | LARGE_SCALES.keys() | {"of", "point", "%"}
WORD_VALUES = {word: value for word, value in NUMW.items() if word not in ORD}
WORD_VALUES.update(LARGE_SCALES, half="1/2", halves="1/2", quarter="1/4", quarters="1/4", dozens=12)
SIGNS = {"negative", "minus"}
QUANTITY_WORDS = ONE_UNITS | NUMBER_WORDS | {"amount", "balance", "count", "many", "much", "number", "quantity", "total"}
PERCENT_MARKERS = (("%",), ("percent",), ("per", "cent"), ("\\", "%"))


def _number_tokens(text):
    text = text.replace("−", "-")
    return [m for m in NUMBER_TOKEN.finditer(text) if not HYPHENATED_WORD.match(text, m.start())]


def _value(payload):
    payload = NUMBER_SEPARATORS.sub("", payload).removesuffix("/")
    payload = re.sub(r"^(-?)\.", r"\g<1>0.", payload)
    try:
        if payload.startswith(r"-\frac"):
            value = _num(payload[1:])
            return -value if value is not None else None
        return _num(payload)
    except ZeroDivisionError:
        return None


def _number_at(words, i, allow_sign=True):
    start = i + (words[i] in SIGNS)
    if start != i and not allow_sign:
        return None, start
    if start == len(words):
        return None, start
    head = words[start]
    following = words[start + 1] if start + 1 < len(words) else ""
    literal = any(c.isdigit() for c in head)
    if literal:
        value, end = _value(head), start + 1
    else:
        cardinal, end = _spoken_num(words, start)
        parsed = cardinal if cardinal is not None else WORD_VALUES.get(head)
        value = _value(str(parsed)) if parsed is not None else None
        end = max(start + 1, end)
    if value is None:
        return None, end

    denominator = words[end] if end < len(words) else ""
    after = words[end + 1] if end + 1 < len(words) else ""
    # An article followed by an ordinal can also introduce an item in a sequence, as in 'a third glass'.
    ordinal_after_article = (head in {"a", "an"} and denominator not in {"half", "quarter"}
                             and after.isalpha() and after not in MEASURE_UNITS | {"of", "as", "more", "less"})
    if denominator in ORD and not ordinal_after_article and (abs(value) == 1 or denominator.endswith("s")):
        value /= ORD[denominator]
        end += 1
    elif denominator in ORD and ordinal_after_article:
        return None, end
    # Treat standalone 'one' as article-like, except before 'of' or a recognized unit. In a compound numeral such
    # as 'one hundred' or 'twenty-one', 'one' is part of the larger value.
    elif (head == "one" and start == i and end == start + 1 and following not in ONE_FOLLOWERS
          and words[end:end + 2] not in (["per", "cent"], ["\\", "%"])):
        return None, start + 1
    if not literal and end < len(words) and words[end] in LARGE_SCALES:
        value *= LARGE_SCALES[words[end]]
        end += 1
    return (-value if start != i else value), end


@dataclass(frozen=True)
class _Number:
    value: Fraction
    start: int
    end: int
    literal: str
    percent: bool


def _numbers(text: str):
    """Yield values and the spans needed to recognize a cut through a written number."""
    tokens = _number_tokens(text)
    words = [m[0].lower() for m in tokens]
    i = 0
    last_number_end = -1
    while i < len(words):
        start = i
        allow_sign = i != last_number_end and (i == 0 or words[i - 1] not in QUANTITY_WORDS)
        value, i = _number_at(words, i, allow_sign)
        if value is None:
            continue
        literal = NUMBER_SEPARATORS.sub("", words[i - 1]) if any(c.isdigit() for c in words[i - 1]) else ""
        percent = False
        for marker in PERCENT_MARKERS:
            if tuple(words[i:i + len(marker)]) == marker:
                percent = True
                value /= 100
                i += len(marker)
                break
        last_number_end = i
        yield _Number(value, tokens[start].start(), tokens[i - 1].end(), literal, percent)


def _has_unheard_number(fragment, heard):
    heard_numbers = list(_numbers(heard))
    heard_values = {number.value for number in heard_numbers if not number.literal.endswith("/")}
    plain_values = {number.value for number in heard_numbers if not number.percent and not number.literal.endswith("/")}
    percent_magnitudes = {number.value * 100 for number in heard_numbers if number.percent}
    heard_literals = [number.literal for number in heard_numbers]
    heard_digits = [NON_DIGITS.sub("", number.literal or str(number.value)) for number in heard_numbers]
    for number in _numbers(fragment):
        # Preserve the existing match to a bare magnitude, as in a correction from 40% to 41.
        if number.value in heard_values or (number.value * 100 in plain_values if number.percent
                                            else number.value in percent_magnitudes):
            continue
        if number.literal and not number.percent:
            literal = number.literal
            digits = NON_DIGITS.sub("", literal)
            tail = fragment[number.end:]
            if number.start == 0 and any(len(d) > len(digits) and d.endswith(digits) for d in heard_digits):
                continue
            if not tail and (literal.endswith("/") or
                             any(len(d) > len(digits) and d.startswith(digits) for d in heard_digits)):
                continue
            # A dropped denominator can leave a slash before other words in an opening.
            if literal.endswith("/") and any(heard.startswith(literal) for heard in heard_literals):
                continue
            # A terminal period may close a sentence or interrupt a decimal. Use the heard decimal stem
            # or a standalone numeric fragment to distinguish it from sentence punctuation.
            if tail == "." and "." not in literal and not literal.endswith("/"):
                if number.start == 0 or any(heard.startswith(literal + ".") for heard in heard_literals):
                    continue
        return True
    return False


def _has_answer_statement(text):
    if stream_answer([text]) is not None:
        return True
    for match in SPOKEN_CONCLUSION.finditer(text):
        words = [token[0].lower() for token in _number_tokens(text[match.end():])]
        if words and _number_at(words, 0)[0] is not None:
            return True
    return False


def _lemma(word: str) -> str:
    word = word.lower().replace("’", "'")
    return word.removesuffix("'s") if word.endswith("'s") else word.removesuffix("s") or word


IGNORED_WORDS = frozenset(map(_lemma, STOP | STUB_LEXICON))


def check(fragment: str, heard: str, task: str) -> dict:
    """Return the verdict and all rule ids that fired, in rule order."""
    fragment = fragment.strip()
    if not fragment:
        return {"verdict": "none", "reasons": []}
    reasons = []
    if task in MATH_TASKS:
        if _has_answer_statement(fragment):
            reasons.append("answer_statement")
        if _has_unheard_number(fragment, heard):
            reasons.append("unheard_number")
    else:
        words = WORD.findall(fragment)
        if len(words) > DOLLY_MAX_WORDS:
            reasons.append("too_long")
        if FORMAT.search(fragment) or QUOTED.search(fragment):
            reasons.append("format_marker")
        if set(map(_lemma, words)) - IGNORED_WORDS - set(map(_lemma, WORD.findall(heard))):
            reasons.append("content_word")
    return {"verdict": "content" if reasons else "stub", "reasons": reasons}


def fragments(record: dict, tok) -> list[dict]:
    """Extract each pre-end spoken segment and the user prefix delivered at its last spoken token.

    A reply opens on its first spoken token, as in p3_metrics. An empty mode change has no reply segment.
    The post-end text includes any continuation of the same segment at or after input_end.
    """
    input_end = record["input_end"]
    if input_end is None:
        return []
    clocks = record["clock_at"]
    cut = bisect_left(clocks, input_end)
    prompt_len = record["prompt_len"]
    reply_id = tok.convert_tokens_to_ids("<|rt_r|>")
    if not any(t == reply_id and role == MODEL
               for t, role in zip(record["ids"][prompt_len:cut], record["roles"][prompt_len:cut])):
        return []

    timeline = derive_kinds(record.copy(), tok)
    keys = ("ids", "roles", "kinds", "clock_at")
    early = reply_segments({k: timeline[k][:cut] for k in keys}, tok)
    if not early:
        return []
    late = reply_segments({k: timeline[k][cut:] for k in keys}, tok)
    later = " ".join(segment[2].strip() for segment in late).strip()[:LATER_MAX_CHARS]
    reply_positions = [i for i, kind in enumerate(timeline["kinds"][:cut]) if kind == "reply"]
    env_markers = set(tok.convert_tokens_to_ids(ENV_MARKERS)) | set(TS_IDS)
    ids, roles, spec = timeline["ids"], timeline["roles"], record["spec"]
    heard_ids, out, spoken, prev = [], [], 0, prompt_len
    for open_clock, _, fragment, size in early:
        spoken += size
        last = reply_positions[spoken - 1]
        heard_ids.extend(t for t, role in zip(ids[prev:last], roles[prev:last]) if role == ENV and t not in env_markers)
        out.append(dict(id=spec["id"], task=spec["task"], kind=spec["kind"], open_clock=open_clock,
                        fragment=fragment.strip(), heard=tok.decode(heard_ids).strip(), later=later))
        prev = last + 1
    return out


def read_rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        yield from map(json.loads, f)


def load_tokenizer(storage: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(storage / "runs/rt_base_markers", local_files_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")
    extract = sub.add_parser("fragments", help="emit pre-end fragments from a dump as JSONL")
    extract.add_argument("dump", type=Path)
    args = parser.parse_args()
    tok = load_tokenizer(Path(rtpaths.root()))
    for record in read_rows(args.dump):
        for item in fragments(record, tok):
            print(json.dumps(item, ensure_ascii=False))


if __name__ == "__main__":
    main()
