"""Append-only ASR noise applied to drawn speech arrivals."""
from __future__ import annotations

from rtstream import paths as rtpaths

import json
import math
import os
import random
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from analysis.exp02 import ood_asr as probe
from analysis.exp02.ood_common import inline_remark, stable_seed

from . import arrival, spoken_math

LEVELS = {"clean": (0, 0), "light": (.02, .05), "medium": (.05, .10), "heavy": (.10, .15)}
EDIT_KINDS = ("substitution", "deletion", "insertion")
NORM = {
    "casing": (("keep", "lower"), (.5, .5)),
    "punctuation": (("keep", "drop", "pause-inserted"), (.4, .3, .3)),
    "numbers": (("keep", "digits-to-words", "words-to-digits"), (.6, .2, .2)),
}
KEEP = dict.fromkeys(NORM, "keep")
SPACES = re.compile(r"\S+")
WHOLE_WORD = re.compile(r"\b\w+(?:['’]\w+)*\b")
DIGIT_VALUE = re.compile(r"(?P<sign>[-−+]?)(?P<currency>[$€£]?)(?P<whole>\d{1,3}(?:,\d{3})+|\d+)"
                         r"(?:\.(?P<decimal>\d+))?(?P<percent>%?)")
NUMBER_SPLITS = {"fifteen": "fif teen", "40": "for tea"}
UNITS = {v: k for k, v in spoken_math.UNITS.items()}
TENS = {v: k for k, v in spoken_math.TENS.items()}
CURRENCY = {"$": ("dollar", "dollars"), "€": ("euro", "euros"), "£": ("pound", "pounds")}
DIGIT_WORDS = "one|two|three|four|five|six|seven|eight|nine"
SMALL_NUMBER = (rf"(?:{'|'.join(spoken_math.TENS)})(?:[- ](?:{DIGIT_WORDS}))?|"
                rf"(?:{'|'.join(sorted(spoken_math.UNITS, key=len, reverse=True))})")
NUMBER_CHUNK = rf"(?:(?:{DIGIT_WORDS}) hundred(?:(?: and)? (?:{SMALL_NUMBER}))?|{SMALL_NUMBER})"
LARGE_SCALES = {"trillion": 10**12, "billion": 10**9, "million": 10**6, "thousand": 1000}
CARDINAL = re.compile(
    r"(?:minus |negative )?" +
    "".join(rf"(?:{NUMBER_CHUNK} {scale}(?:(?: and)? |(?=\W|$)))?" for scale in LARGE_SCALES) +
    rf"(?:{NUMBER_CHUNK})?"
    r"(?: point (?:zero|one|two|three|four|five|six|seven|eight|nine)"
    r"(?: (?:zero|one|two|three|four|five|six|seven|eight|nine))*)?(?: percent)?",
    re.I,
)
NUMBER_GROUP = re.compile(
    rf"\b(?=\w){CARDINAL.pattern}(?: and (?:a|one) (?:half|quarter)"
    rf"| (?:halves|quarters|thirds?|fourths?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?))?\b", re.I,
)


class Word(NamedTuple):
    start: int
    stop: int
    unit: int
    text: str
    blocked: bool
    question: bool


class GarbleSpanUnavailable(ValueError):
    """The source episode has no editable key span for simulated clarification."""


@lru_cache(maxsize=4)
def substitutions(data):
    return probe.Substitutions(probe.vocabulary(Path(data)))


@lru_cache(maxsize=8)
def load_confusions(path):
    with open(path) as f:
        rows = json.load(f)
    table = {}
    for key, variants in rows.items():
        if not isinstance(variants, list):
            raise ValueError(f"{key}: expected a list of weighted ASR substitutes")
        choices = []
        for word, weight in variants:
            if not isinstance(word, str) or not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"{key}: invalid ASR substitute")
            # A substitution has one word and cannot introduce a new number or constraint keyword.
            if (probe.WORD.fullmatch(word) and probe.word_key(word) != probe.word_key(key)
                    and word.casefold() not in probe.NUMBER_WORDS | probe.CRITICAL):
                choices.append((word, weight))
        if choices:
            table[key.casefold()] = choices
    return table


def settings(spec):
    assignment = spec["asr_noise"]
    assignment = dict(assignment, seed=assignment.get("seed", stable_seed(spec["seed"], "asr_noise")))
    if not assignment.get("protect_words"):
        assignment.pop("protect_words", None)
    # A realised assignment retains its seed, so applying it to the same arrivals is deterministic.
    rng = random.Random(stable_seed(spec["seed"], "asr_noise", assignment["seed"]))
    norm = {}
    supplied = assignment.get("norm") or {}
    for name, (options, weights) in NORM.items():
        norm[name] = supplied.get(name, rng.choices(options, weights)[0])
        if norm[name] not in options:
            raise ValueError(f"Invalid ASR {name}: {norm[name]}")
    delay = assignment.get("delay_s")
    draw = rng.uniform(.08, 1.0)
    delay = draw if delay is None else float(delay)
    if not math.isfinite(delay) or delay < 0:
        raise ValueError("ASR commit delay must be finite and nonnegative")
    assignment.update(norm=norm, delay_s=delay)
    return assignment, rng


def _hard_mask(text, constraints, remark, protect_words=()):
    mask = [False] * len(text)
    for pattern in (*probe._para(), probe.QUOTED, probe.LATEX):
        for m in pattern.finditer(text):
            end = probe._latex_end(text, m.end()) if pattern is probe.LATEX and m[0].startswith("\\") else m.end()
            probe._protect(mask, m.start(), end)
    for constraint in constraints:
        literal = constraint.get("text", "")
        if literal:
            for m in re.finditer(re.escape(literal), text):
                probe._protect(mask, *m.span())
    if remark:
        probe._protect(mask, *remark)
    if protect_words:
        protected = {word.replace("’", "'") for word in protect_words}
        for m in WHOLE_WORD.finditer(text):
            if m[0].casefold().replace("’", "'") in protected:
                probe._protect(mask, *m.span())
    return mask


def _source(text, units, constraints, remark, protect_words=()):
    """Associate written spans with original units, including detached punctuation and fillers."""
    mask = probe.protected_mask(text, constraints)
    hard = _hard_mask(text, constraints, remark, protect_words)
    mask = [p or h for p, h in zip(mask, hard)]
    lexical = iter(SPACES.finditer(text))
    words, owners, offsets = [], [], []
    current = None
    consumed = 0
    for i, u in enumerate(units):
        if u.filler:
            owners.append(None)
            offsets.append(None)
            continue
        piece = u.text.strip()
        if current is None:
            current = next(lexical)
            consumed = 0
            words.append(Word(*current.span(), i, current[0], any(mask[slice(*current.span())]),
                              not remark or current.end() <= remark[0] or current.start() >= remark[1]))
        rest = current[0][consumed:]
        if not rest.startswith(piece):
            raise ValueError(f"Speech unit {piece!r} differs from source span {rest!r}")
        offsets.append(current.start() + consumed)
        owners.append(len(words) - 1)
        consumed += len(piece)
        if u.punct == "none" or consumed == len(current[0]):
            current = None
    if current is not None or next(lexical, None) is not None:
        raise ValueError("Speech units do not cover the source text")
    return words, owners, offsets, mask, hard


def _integer_words(n):
    if n < 20:
        return UNITS[n]
    if n < 100:
        q, r = divmod(n, 10)
        return TENS[q * 10] + ("-" + UNITS[r] if r else "")
    for scale, name in ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand"),
                        (100, "hundred")):
        if n >= scale:
            q, r = divmod(n, scale)
            return f"{_integer_words(q)} {name}" + (f" {_integer_words(r)}" if r else "")
    raise AssertionError(n)


def _digit_words(raw):
    m = DIGIT_VALUE.fullmatch(raw)
    if not m or len(m["whole"]) > 18:
        return None
    digits = m["whole"].replace(",", "")
    if len(digits) > 1 and digits.startswith("0") or m["currency"] and m["percent"]:
        return None
    value = int(digits)
    rendered = _integer_words(value)
    if m["sign"]:
        rendered = ("minus " if m["sign"] != "+" else "") + rendered
    if m["decimal"]:
        rendered += " point " + " ".join(UNITS[int(d)] for d in m["decimal"])
    if m["percent"]:
        rendered += " percent"
    if m["currency"]:
        rendered += " " + CURRENCY[m["currency"]][value != 1 or bool((m["decimal"] or "").strip("0"))]
    return rendered


def _word_digits(raw):
    s = raw.lower().replace("-", " ")
    negative = s.startswith(("minus ", "negative "))
    if negative:
        s = s.split(" ", 1)[1]
    percent = s.endswith(" percent")
    whole, _, decimal = s.removesuffix(" percent").partition(" point ")
    total = 0
    for scale, multiplier in LARGE_SCALES.items():
        if re.search(rf"\b{scale}\b", whole):
            left, _, whole = whole.partition(scale)
            value, end = spoken_math._num(left.split(), 0)
            if value is None or end != len(left.split()):
                return None
            total += value * multiplier
            whole = whole.strip().removeprefix("and ")
    terms = whole.split()
    value, end = spoken_math._num(terms, 0)
    if end != len(terms) or value is None and not total:
        return None
    return ("-" if negative else "") + str(total + (value or 0)) + (
        "." + "".join(str(spoken_math.UNITS[d]) for d in decimal.split()) if decimal else "") + ("%" if percent else "")


def number_changes(text, words, hard, mode):
    """Render only syntax with a known value and keep quotations, constraints and formulas verbatim."""
    changes = {}
    for i, w in enumerate(words):
        if mode == "digits-to-words":
            core = w.text.rstrip(arrival.LATE_PUNCT)
            end = w.start + len(core)
            replacement = _digit_words(core)
            # Avoid reinterpreting an isolated operand or a component of a formatted number.
            if (re.search(r"[=+×÷*/^<>≤≥]\s*$", text[:w.start]) or re.match(r"\s*[=+×÷*/^<>≤≥]", text[end:])
                    or re.match(r" [−-] \d", text[end:]) or re.search(r"\d [−-] $", text[:w.start])):
                continue
        else:
            if i and words[i - 1].stop == w.start - 1 and (
                    words[i - 1].text.casefold() in probe.NUMBER_WORDS | {"point", "negative", "minus"}):
                continue
            m = CARDINAL.match(text, w.start)
            end = w.start + len(m[0].rstrip()) if m else w.start
            if end == w.start or re.match(r"[\w'-]", text[end:]) or re.match(
                    r"(?i)\s+(?:hundred|thousand|million|billion|trillion|point|half|halves|quarters?|"
                    r"thirds?|fourths?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?|"
                    r"over|and a half|and a quarter)\b", text[end:]):
                continue
            replacement = _word_digits(text[w.start:end])
        if replacement is None or any(hard[w.start:end]):
            continue
        j = i
        while j + 1 < len(words) and words[j + 1].start < end:
            j += 1
        if not changes or i > next(reversed(changes.values()))[0]:
            changes[i] = (j, w.start, end, replacement)
    return changes


def _key_edit(text, words, owners, hard, rng):
    keys = []
    groups = (m for m in NUMBER_GROUP.finditer(text) if m.start() != m.end())
    group = next(groups, None)
    grouped_until = 0
    for i, w in enumerate(words):
        while group and group.start() < w.stop:
            a, b = group.start(), group.start() + len(group[0].rstrip())
            grouped_until = b
            if w.question and not any(hard[a:b]):
                j = i
                while j + 1 < len(words) and words[j + 1].start < b:
                    j += 1
                if None not in owners[w.unit:words[j].unit + 1]:
                    keys.append((i, j, a, b))
            group = next(groups, None)
        if w.question:
            for m in (*probe.DIGITS.finditer(w.text), *probe.WORD.finditer(w.text)):
                a, b = w.start + m.start(), w.start + m.end()
                if not any(hard[a:b]) and (m.re is probe.DIGITS or m[0].casefold() in probe.CRITICAL or
                                           a >= grouped_until and m[0].casefold() in probe.NUMBER_WORDS):
                    keys.append((i, i, a, b))
    if not keys:
        raise GarbleSpanUnavailable("garble1 requires an unquoted, unconstrained key span")
    i, j, a, b = rng.choice(keys)
    raw = text[a:b]
    # The fallback is a single non-number lexeme even for currencies and signed or decimal literals.
    garbled = NUMBER_SPLITS.get(raw.casefold(), "".join(probe.WORD.findall(raw)).lower() + "zz" if
                                raw.isalpha() else "nuzz")
    return dict(kind="garble", word=i, last_word=j, start=a, end=b,
                original=raw, garbled=garbled, before=raw, after=garbled)


def _edits(spec, words, owners, hard, level, confusions, rng):
    text = spec["text"]
    fixed = [_key_edit(text, words, owners, hard, rng)] if spec["asr_noise"]["policy"] == "garble1" else []
    n = sum(w.question and bool(probe.word_key(w.text)) for w in words)
    low, high = LEVELS[level]
    lo, hi = math.ceil(n * low), math.floor(n * high)
    # WER is quantised in steps of 1/n. For short questions use the nearest count to the target midpoint.
    count = rng.randint(lo, hi) if lo <= hi else int(n * (low + high) / 2 + .5)
    editable = {}
    for i, w in enumerate(words):
        m = probe.WORD.search(w.text)
        if w.question and not w.blocked and m and probe.word_key(m[0]) == probe.word_key(w.text):
            editable[i] = (w.start + m.start(), w.start + m.end())
    detached = {i for j, i in enumerate(owners) if i is not None and words[i].unit != j}
    before = [k for w in words if w.question and (k := probe.word_key(w.text))]

    def word_error(edits):
        after = []
        by_word = {e["word"]: e for e in edits}
        consumed_through = -1
        for i, w in enumerate(words):
            if not w.question or i <= consumed_through:
                continue
            e = by_word.get(i)
            if e is None:
                after.extend(probe.wer_words(w.text))
            elif e["kind"] == "insertion":
                after.extend(probe.wer_words(w.text + " " + e["after"]))
            elif e["kind"] != "deletion":
                consumed_through = e.get("last_word", i)
                after.extend(probe.wer_words(text[w.start:e["start"]] + e["after"] +
                                             text[e["end"]:words[consumed_through].stop]))
        return probe.word_errors(before, after)

    best, delta = fixed, float("inf")
    needed = max(0, count - (word_error(fixed) if fixed else 0))
    for _ in range(12):
        edits = fixed.copy()
        free = set(editable) - {i for e in fixed for i in range(e["word"], e["last_word"] + 1)}
        for _ in range(needed):
            if not free:
                break
            anchors = {i for i in free - detached if i + 1 in editable}
            kinds = EDIT_KINDS if anchors else EDIT_KINDS[:2]
            kind = rng.choices(kinds, (.6, .2, .2)[:len(kinds)])[0]
            i = rng.choice(sorted(anchors if kind == "insertion" else free))
            free.remove(i)
            a, b = editable[i]
            old, new = text[a:b], ""
            if kind == "insertion":
                a = b = words[i].stop
                old, new = "", rng.choice(probe.INSERTIONS)
            elif kind == "substitution":
                options = confusions.get(old.casefold())
                if options:
                    values, weights = zip(*options)
                    new = rng.choices(values, weights)[0]
                else:
                    data = Path(rtpaths.root()) / "data"
                    new = substitutions(data).for_word(old)
                if old[0].isupper():
                    new = new.capitalize()
            edits.append(dict(kind=kind, word=i, start=a, end=b, before=old, after=new))
        errors = word_error(edits) if edits else 0
        if abs(errors - count) < delta:
            best, delta = edits, abs(errors - count)
            if delta == 0:
                break
    return best, (word_error(best) / n if n and best else 0), n


def map_units(units, replacements, insertions, delay):
    """Map raw unit indices to inclusive noisy prefix endpoints (None means an empty prefix).

    A replacement may consume multiple raw units. Its text arrives with the last
    consumed unit, so a dependency on any part waits for the entire replacement.
    """
    out, index, owners = [], [], []
    for j, u in enumerate(units):
        stop, surface = replacements.get(j, (j, u.text))
        if surface:
            surface = surface.lstrip() if not out else surface
            out.append(replace(units[stop], text=surface))
            owners.append(j)
        if j in insertions:
            out.append(replace(u, text=" " + insertions[j], onset=u.t, filler=False))
            owners.append(j)
        index.append(len(out) - 1 if out else None)
    for j, (stop, surface) in replacements.items():
        if surface and stop != j:
            index[j:stop + 1] = [index[stop]] * (stop - j + 1)
    shifted = []
    for i, u in enumerate(out):
        last = i == len(out) - 1
        nxt = "" if last else out[i + 1].text
        boundary = last or (nxt.startswith(" ") and len(nxt) > 1 and not nxt[1].isspace()) or (
            nxt[:1] in tuple(arrival.LATE_PUNCT) and u.text[-1:].isalnum())
        shifted.append(replace(u, t=u.t + delay, onset=None if u.onset is None else u.onset + delay,
                               final=boundary, turn_end=last))
    return shifted, index, owners


def fixed_transcript(spec, units):
    """Project A2 transcript words onto the original arrival clock using source slots."""
    meta = dict(spec["asr_noise"])
    text = meta["heard_text"]
    slots = meta["align"]
    # Realized metadata can be used as input again by the cleaner.
    if isinstance(slots, dict):
        slots = meta["transcript_to_source_word"]
    matches = list(SPACES.finditer(text))
    words, owners, _, _, _ = _source(spec["text"], units, (), None)
    if (not matches or len(matches) != len(slots) or sorted(slots) != slots
            or any(slot < 1 or slot > len(words) for slot in slots)):
        raise ValueError(f"{spec['id']}: invalid real ASR word alignment")
    word_ends = {w: i for i, w in enumerate(owners) if w is not None}
    replacements = {i: (i, "") for i in range(len(units))}
    stop = 0
    for i, (word, slot) in enumerate(zip(matches, slots)):
        end_unit = word_ends[slot - 1]
        end = len(text) if i == len(matches) - 1 else word.end()
        replacements[end_unit] = (end_unit, replacements[end_unit][1] + text[stop:end])
        stop = end
    # Emit a slot at its last clean unit (which can be detached punctuation).
    noisy, index, sources = map_units(units, replacements, {}, meta["delay_s"])
    if "".join(u.text for u in noisy) != text:
        raise ValueError(f"{spec['id']}: real ASR arrivals differ from the stored transcript")
    noisy = [replace(u, final=True, sent_end=u.turn_end or u.text.rstrip().endswith((".", "?", "!")),
                     punct="ontime") for u in noisy]
    source_to_unit = [index[word_ends[w]] if w is not None else index[i] for i, w in enumerate(owners)]
    align = dict(source_to_unit=source_to_unit, unit_to_source=sources, events=[],
                 words=[dict(start=w.start, end=w.stop, source_unit=w.unit, unit=source_to_unit[w.unit])
                        for w in words])
    return noisy, dict(meta, align=align, transcript_to_source_word=slots)


def apply(spec, units):
    """Return the noisy main units and complete JSON-serializable alignment metadata."""
    if spec["asr_noise"].get("source") == "real_asr":
        return fixed_transcript(spec, units)
    assigned, rng = settings(spec)
    level, policy, norm = assigned["level"], assigned["policy"], assigned["norm"]
    if policy not in {"protected", "garble1"}:
        raise ValueError(f"Invalid ASR key policy: {policy}")
    text = spec["text"]
    words, owners, offsets, mask, hard = _source(text, units, spec.get("constraints", ()), inline_remark(spec),
                                                assigned.get("protect_words", ()))
    confusions = load_confusions(assigned["confusions"]) if assigned.get("confusions") else {}
    edits, wer, n = _edits(dict(spec, asr_noise=assigned), words, owners, hard, level, confusions, rng)
    by_word = {e["word"]: e for e in edits}
    garble = next((e for e in edits if e["kind"] == "garble"), None)
    numbers = {} if norm["numbers"] == "keep" else number_changes(text, words, hard, norm["numbers"])
    numbers = {i: v for i, v in numbers.items()
               if not any(j in by_word or garble and garble["word"] <= j <= garble["last_word"]
                          for j in range(i, v[0] + 1))
               and all(not u.filler for u in units[words[i].unit:words[v[0]].unit + 1])}
    num_cover = {j: i for i, (end, *_rest) in numbers.items() for j in range(i, end + 1)}
    acoustic = [j for j, i in enumerate(owners) if i is None or words[i].unit == j]
    pause_ends = {j for j, k in zip(acoustic, acoustic[1:])
                  if units[k].onset is not None and units[k].onset - units[j].t >= .5 - 1e-8}
    if norm["punctuation"] != "pause-inserted":
        pause_ends.clear()
    replacements, insertions = {}, {}
    for j, (u, i, offset) in enumerate(zip(units, owners, offsets)):
        if i is None:
            if j in pause_ends:
                replacements[j] = j, u.text + "."
            continue
        w = words[i]
        e = by_word.get(i)
        if e and e["kind"] == "deletion":
            replacements[j] = (j, "")
            continue
        front = u.text[:len(u.text) - len(u.text.lstrip())]
        body = u.text.lstrip()
        if e and e["kind"] == "insertion" and j == w.unit:
            insertions[j] = e["after"]
        a, b, new, stop = -1, -1, "", j
        if e and e["kind"] in {"garble", "substitution"} and offset <= e["start"] < offset + len(body):
            a, b, new = e["start"], e["end"], e["after"]
        if i in num_cover and j == w.unit:
            first = num_cover[i]
            end_word, start_char, end_char, replacement = numbers[first]
            if i != first:
                replacements[j] = (j, "")
                continue
            stop = words[end_word].unit
            a, b, new = start_char, end_char, replacement
        if garble and garble["word"] <= i <= garble["last_word"] and j == w.unit:
            if i != garble["word"]:
                replacements[j] = (j, "")
                continue
            stop = words[garble["last_word"]].unit
        if stop != j:
            body = text[offset:words[owners[stop]].stop]
            if units[stop].punct != "ontime":
                body = body.rstrip(arrival.LATE_PUNCT)
        result = []
        for k, c in enumerate(body, offset):
            if k == a:
                result.append(new.lower() if norm["casing"] == "lower" and i not in num_cover else new)
            if a <= k < b:
                continue
            if not mask[k]:
                if norm["punctuation"] != "keep" and (c in arrival.LATE_PUNCT or c in probe.SPARSE):
                    continue
                if norm["casing"] == "lower":
                    c = c.lower()
            result.append(c)
        boundary = words[owners[stop]].stop
        if (stop in pause_ends and (boundary == len(mask) or not mask[boundary])
                and result and not result[-1].endswith((".", "?", "!"))):
            result.append(".")
        replacements[j] = (stop, front + "".join(result) if result else "")

    noisy, source_to_unit, noisy_owners = map_units(units, replacements, insertions, assigned["delay_s"])
    if not noisy:
        raise ValueError("ASR noise removed all input units")
    if norm["punctuation"] != "keep":
        noisy = [replace(u, sent_end=u.turn_end or u.text.rstrip().endswith((".", "?", "!")),
                         punct="none" if norm["punctuation"] == "drop" else "ontime") for u in noisy]
    align = dict(source_to_unit=source_to_unit, unit_to_source=noisy_owners, events=[],
                 words=[dict(start=w.start, end=w.stop, source_unit=w.unit, unit=source_to_unit[w.unit])
                        for w in words])
    meta = {**assigned, "wer": wer, "question_words": n, "edits": edits, "align": align}
    meta.pop("garbled_span", None)
    meta.pop("wer_outside_level", None)
    lo, hi = LEVELS[level]
    if not lo <= wer <= hi:
        meta["wer_outside_level"] = ("integer_resolution" if math.ceil(lo * n) > math.floor(hi * n)
                                     else "edit_capacity")
    if garble:
        meta["garbled_span"] = {k: garble[k] for k in ("start", "end", "original", "garbled")}
    return noisy, meta
