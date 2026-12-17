"""Eval-only arrival shifts for P2/P2h speech."""
from dataclasses import replace
import hashlib
import math
import random
import re

from .arrival import split_sentences


CONJUNCTIONS = frozenset("and but or so because if when while which who that then since although".split())


def _question_words(spec):
    text = spec["text"]
    start = spec.get("event_char") if spec.get("event_pos") == "inside" else None
    embedded_after = None
    if start is not None:
        end = start + len(spec["event_text"])
        if text[start:end] != spec["event_text"]:
            raise ValueError(f"Unexpected inline NULL format in {spec['id']}")
        embedded_after = len(text[:start].split())
        text = text[:start] + text[end + 1:]
    sentences = [s.split() for s in split_sentences(text)]
    return [(w, i == len(ws) - 1) for ws in sentences for i, w in enumerate(ws)], embedded_after


def boundaries(spec):
    """Return clause and eligible hesitation boundaries as 1-based word counts."""
    words, embedded_after = _question_words(spec)
    n = len(words)
    clauses, interior = [], []
    for i, ((prev, sent_end), (nxt, _)) in enumerate(zip(words, words[1:]), 1):
        if sent_end or i == embedded_after:
            continue
        next_word = re.sub(r"^[^\w]+|[^\w]+$", "", nxt).lower()
        if prev.endswith((",", ";", ":")) or next_word in CONJUNCTIONS:
            clauses.append(i)
        if 0.2 * n <= i <= 0.8 * n and i < n - 2:
            interior.append(i)
    return clauses, interior


def _rng(spec):
    seed = hashlib.sha256(f"{spec['seed']}|pause_probe".encode()).digest()
    return random.Random(int.from_bytes(seed[:8], "big"))


def hesitation_items(specs):
    """Take the lowest source hashes for an exact 15% sample of each task."""
    sources = {s["src"] for s in specs}
    order = sorted(sources, key=lambda src: (hashlib.sha256(f"pause_probe|{src}".encode()).digest(), src))
    return set(order[:round(0.15 * len(order))])


def pause_plan(spec, variant, selected):
    """Draw separate clause and hesitation timing, without touching arrival RNG."""
    if variant not in ("p2", "p2h") or spec["kind"] != "speech":
        raise ValueError(f"Unsupported pause variant or form: {variant}, {spec['kind']}")
    clauses, eligible = boundaries(spec)
    rng = _rng(spec)
    pauses = [(i, min(1.5, rng.lognormvariate(math.log(0.4), 0.5))) for i in clauses]
    hesitation = None
    if selected or variant == "p2h":
        if not eligible:
            raise ValueError(f"No eligible hesitation boundary in {spec['id']}")
        hesitation = {"after_word": rng.choice(eligible), "dur_s": rng.uniform(0.8, 2.0)}
    return pauses, hesitation


def shift_units(spec, units):
    """Apply extra silence after source words, shifting all subsequent units."""
    probe = spec["pause_probe"]
    clauses, hesitation = pause_plan(spec, probe["variant"], bool(probe.get("hesitation")))
    if hesitation != probe.get("hesitation"):
        raise ValueError(f"Hesitation does not match the seeded plan for {spec['id']}")
    question_words, embedded_after = _question_words(spec)
    # A delayed punctuation unit has no leading space. The first non-filler unit
    # and subsequent space-prefixed units are the original spoken words.
    words = []
    for i, unit in enumerate(units):
        if not unit.filler and (not words or unit.text.startswith(" ")):
            words.append(i)
    if embedded_after is not None:
        del words[embedded_after:embedded_after + len(spec["event_text"].split())]
    if len(words) != len(question_words):
        raise ValueError(f"Cannot locate source words in arrivals for {spec['id']}")
    extra = {words[i - 1]: dur for i, dur in clauses}
    word_pair = None
    if hesitation:
        i = hesitation["after_word"]
        word_pair = words[i - 1:i + 1]
        extra[word_pair[0]] = extra.get(word_pair[0], 0.0) + hesitation["dur_s"]
    shift = 0.0
    shifted = []
    window = None
    for i, unit in enumerate(units):
        if shift:
            unit = replace(unit, t=unit.t + shift,
                           onset=None if unit.onset is None else unit.onset + shift)
        shifted.append(unit)
        shift += extra.get(i, 0.0)
    if word_pair:
        start, end = (shifted[i] for i in word_pair)
        window = dict(unit_indices=word_pair, last_word_unit=words[-1], start_s=start.t, end_s=end.t,
                      next_onset_s=end.onset)
    return shifted, window


def window_steps(arrivals, unit_indices):
    """Map the question-word arrivals to step boundaries in either paired dump."""
    steps = {idx: step for step, utt, idx, *_ in arrivals if utt == 0}
    return tuple(steps[i] for i in unit_indices)
