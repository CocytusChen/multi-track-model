"""Input processes for Exp 02 (plan 1.2; P0 design section 2, approved 19 Nov with D3 option (a) and D4).

Every process turns a user message into arrival units: (t seconds, text, final, turn_end, onset). The text of all
units concatenates to the message (plus the inserted fillers, for speech). Units are fed to StableTokenizer in order.
`onset` is when the unit started to be spoken / typed (t minus its duration); the barge-in rule uses it to find
when the user is actually speaking (machine.barge_in_tokens).
- speech (80%): rate v ~ U(1.8, 3.5) words/s per sample; word durations by length with lognormal jitter; a word
  arrives as one ASR final result at the end of its spoken interval (punctuation travels with its word).
  - sentence boundaries: the vad2 within-turn pmf (ticks, uniform within the tick);
  - fillers ("uh", "um", ...; plan 1.2): inserted as their own units, before a sentence's first word
    with probability p_start and at each interior word boundary with probability p_interior. Both rates are drawn
    per sample as one AMI speaker's pair (642 speaker streams; medians 0.094 / 0.026, q90 0.23 / 0.081); type and
    run length from the AMI counts, spoken duration from the AMI filler durations (median 0.43 s; the words layer
    absorbs the adjacent short silence, so at a boundary with a filler the parametric short hesitation is not drawn;
    the AMI long tail, real silences across segment boundaries, still is; at a sentence start the vad2 pause ends at
    the filler's onset, so it is kept). Statistics: data/ami_fillers.json from
    analysis/exp02/ami_fillers.py. Typing and paste carry no fillers;
  - within-sentence hesitations: parametric short part (probability p_h per word boundary, lognormal duration with
    median m_h) plus the AMI-measured long tail (rate 0.304%, the empirical >= ~1 s gaps; data/ami_within_sent_
    longtail.json). Defaults p_h 0.08, m_h 0.3 s; the P1 sensitivity grid is p_h {0, .03, .08, .15} x m_h {.25, .5}.
- paste (10%): the whole message as one unit after a 0.2 s delay.
- typing (10%): one unit per word when its trailing space is typed; inter-word intervals gamma with a per-sample
  mean ~ U(0.4, 1.2) s/word and CV 0.6.
All randomness comes from the rng passed in (one per sample), so GRPO groups can share an input process.
"""

from __future__ import annotations

from rtstream import paths as rtpaths

import json
import math
import os
import random
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
TICK = 0.2


def sentence_final(text: str) -> bool:
    return text.strip().rstrip("\"')]}»”’ ").endswith((".", "?", "!"))


@dataclass(frozen=True)
class Unit:
    t: float          # arrival time (s) from the start of the turn
    text: str
    final: bool       # the source guarantees the next unit starts with one space (or the turn ends)
    turn_end: bool
    sent_end: bool    # the unit ends a sentence (for the content class of the timers)
    onset: float | None = None   # start of the unit's spoken / typed interval (s); None = t
    filler: bool = False
    punct: str = "ontime"        # the sample's punctuation case (speech): ontime | delayed | none


@dataclass(frozen=True)
class Params:
    rate: tuple = (1.8, 3.5)
    jitter: float = 0.15
    p_h: float = 0.08
    m_h: float = 0.3
    s_h: float = 0.5
    longtail: bool = True
    typing_mean: tuple = (0.4, 1.2)
    typing_cv: float = 0.6
    paste_delay: float = 0.2
    fillers: bool = True
    filler_scale: float = 1.0      # multiplies both per-speaker filler rates (sensitivity checks; 0 = none)
    punct_mix: tuple = (("ontime", 0.5), ("delayed", 0.25), ("none", 0.25))   # speech only
    punct_delay: float = 0.4       # delayed punctuation arrives with the next word or after this pause
    punct: str | None = None       # force one case (tests, sensitivity)
    mix: tuple = (("speech", 0.8), ("paste", 0.1), ("typing", 0.1))


_LT = None
_PMF = None
_FILL = None


def _fillers():
    global _FILL
    if _FILL is None:
        _FILL = json.load(open(os.path.join(HERE, "data", "ami_fillers.json")))
    return _FILL


MAX_FILLER_RUN = 2
MAX_FILLER_RATE = 0.12   # fillers per word per input, about the AMI per-speaker p99 interior rate


def _p95(v):
    v = sorted(v)
    return v[int(0.95 * (len(v) - 1))]


def filler_plan(rng: random.Random, P: Params):
    """One speaker's filler behaviour: (p_start, p_interior, draw) where draw() -> list of filler words."""
    if not P.fillers or P.filler_scale <= 0:
        return 0.0, 0.0, None
    F = _fillers()
    i = rng.randrange(len(F["per_speaker"]["start"]))
    # per-speaker rates capped at the AMI p95 and runs at 2 fillers (extreme speakers and rare long
    # runs made unreadable inputs: 0.26 fillers per word, "school um um um uh uh year")
    cap_s, cap_i = _p95(F["per_speaker"]["start"]), _p95(F["per_speaker"]["interior"])
    ps = min(1.0, min(F["per_speaker"]["start"][i], cap_s) * P.filler_scale)
    pi = min(1.0, min(F["per_speaker"]["interior"][i], cap_i) * P.filler_scale)
    types, tw = zip(*F["types"].items())
    runs, rw = zip(*((int(k), v) for k, v in F["run_lengths"].items() if int(k) <= MAX_FILLER_RUN))

    def draw():
        return [rng.choices(types, weights=tw)[0] for _ in range(rng.choices(runs, weights=rw)[0])]
    return ps, pi, draw


def filler_duration(rng: random.Random) -> float:
    return rng.choice(_fillers()["duration_s"]["values"])


def _longtail():
    global _LT
    if _LT is None:
        _LT = json.load(open(os.path.join(HERE, "data", "ami_within_sent_longtail.json")))
    return _LT


def _vad2_within():
    """The vad2 within-turn sentence-boundary pmf (ticks 0..50)."""
    global _PMF
    if _PMF is None:
        p = os.environ.get("RT_PAUSE_PMF") or os.path.join(rtpaths.root(), "data", "stage_b",
                                                           "ami_pauses_vad2.json")
        _PMF = json.load(open(p))["pmf"]["within_sent"]
    return _PMF


def sentence_pause(rng: random.Random) -> float:
    pmf = _vad2_within()
    k = rng.choices(range(len(pmf)), weights=pmf)[0]
    return max(0.0, (k + rng.random() - 0.5) * TICK)


def hesitation(rng: random.Random, P: Params, short: bool = True) -> float:
    """short=False: only the AMI long tail (used where a filler is inserted: its AMI duration already contains the
    short silence the forced alignment absorbs, so the parametric short part would count it twice)."""
    d = 0.0
    if short and P.p_h > 0 and rng.random() < P.p_h:
        d += math.exp(math.log(P.m_h) + P.s_h * rng.gauss(0, 1))
    if P.longtail:
        lt = _longtail()
        if rng.random() < lt["rate"]:
            d += rng.choice(lt["gaps_s"])
    return d


def split_sentences(text: str) -> list[str]:
    try:
        from smodel.rl.episodes import sentences  # Exp 01's splitter (the same rounds as the old data)
        out = sentences(text)
    except Exception:  # noqa: BLE001
        out = None
    from . import sentsplit
    if sentsplit.ON:
        out = sentsplit.split(text)           # RT_SENT=punkt: NLTK Punkt (no sentence end after "Mr." etc.)
    return out or [text]


def _words(sentences: list[str]):
    """Units as ' word' (first word without the space); returns (unit_text, sent_end) pairs whose concatenation is
    the sentences joined by single spaces."""
    out = []
    for si, s in enumerate(sentences):
        ws = s.split()
        for wi, w in enumerate(ws):
            out.append((w if not out else " " + w, wi == len(ws) - 1))
    return out


LATE_PUNCT = ".,?!;:"


def finalize_units(units: list[tuple], punct: str = "ontime", *, round_times: bool = True) -> list[Unit]:
    """units: (t, text, sent_end[, onset, filler])."""
    res = []
    for i, u in enumerate(units):
        t, txt, se = u[:3]
        onset = u[3] if len(u) > 3 else None
        fil = u[4] if len(u) > 4 else False
        last = i == len(units) - 1
        nxt = units[i + 1][1] if not last else ""
        final = last or (nxt.startswith(" ") and len(nxt) > 1 and not nxt[1].isspace()) or \
            (nxt[:1] in tuple(LATE_PUNCT) and txt[-1:].isalnum())
        if round_times:
            t = round(t, 4)
            onset = None if onset is None else round(onset, 4)
        res.append(Unit(t=t, text=txt, final=final, turn_end=last, sent_end=se,
                        onset=onset, filler=fil, punct=punct))
    return res


def _punctuate(out: list[tuple], case: str, delay: float) -> list[tuple]:
    """Apply a punctuation case to speech units (t, text, sent_end, onset, filler) (plan 1.2):
    ontime: unchanged (punctuation travels with its word); none: trailing .,?!;: removed; delayed: the trailing
    punctuation becomes its own unit, arriving with the next unit or `delay` s after the word, whichever is first."""
    if case == "ontime":
        return out
    res = []
    for i, (t, txt, se, on, fil) in enumerate(out):
        core = txt.rstrip(LATE_PUNCT)
        p = txt[len(core):]
        if fil or not p or not core.strip():
            res.append((t, txt, se, on, fil))
            continue
        if case == "none":
            res.append((t, core, se, on, fil))
            continue
        t_next = out[i + 1][0] if i + 1 < len(out) else None
        tp = t + delay if t_next is None else min(t_next, t + delay)
        res.append((t, core, False, on, fil))
        res.append((tp, p, se, t, False))
    return res


# RT_FILLSPAN (dolly/369 "Whale uh shark" read as two animals): no interior filler inside a multi-word
# name (after a mid-sentence capitalised word with no trailing punctuation: "Whale shark", "Great white shark",
# "New York"), inside a quoted span, or between a number and the next word ("20 pages", "5 km"). The rng draw is kept,
# as for filler_until_word, so only inputs with a blocked filler change.
FILLSPAN = os.environ.get("RT_FILLSPAN", "0") == "1"
_PRONOUN_I = {"I", "I'm", "I've", "I'd", "I'll"}


def _inside_span(ws, i: int) -> bool:
    prev = ws[i - 1][0].strip()
    if not prev or prev[-1] in ",.;:!?)]}\"'”":
        quotes = sum(w.count('"') + w.count("“") + w.count("”") for w, _ in ws[:i])
        return quotes % 2 == 1
    # a name: a mid-sentence capitalised word within the last 2 words of this unpunctuated run ("Great white shark")
    for j in (i - 1, i - 2):
        if j < 0:
            break
        w = ws[j][0].strip()
        if j < i - 1 and (not w or w[-1] in ",.;:!?)]}\"'”"):
            break
        sent_initial = j == 0 or ws[j - 1][1]
        if w and w[0].isupper() and len(w) > 1 and w not in _PRONOUN_I and not sent_initial:
            return True
    if prev[-1].isdigit():
        return True
    quotes = sum(w.count('"') + w.count("“") + w.count("”") for w, _ in ws[:i])
    return quotes % 2 == 1


def speech(text: str, rng: random.Random, P: Params = Params(), fillers: bool = True,
           filler_until_word: int | None = None, *, fillspan: bool = False) -> list[Unit]:
    """filler_until_word: fillers only before this word index (Dolly: none inside the constraint sentences, whose
    checker semantics a filler would change; decision d)."""
    v = rng.uniform(*P.rate)
    ws = _words(split_sentences(text))
    mean_len = sum(len(w.strip()) for w, _ in ws) / max(1, len(ws))
    ps, pi, draw = filler_plan(rng, P) if fillers else (0.0, 0.0, None)
    # per-input cap near the AMI p99 rate (short inputs otherwise reach 0.2+ fillers per word by chance)
    max_fill = math.ceil(MAX_FILLER_RATE * len(ws))
    n_fill = 0
    t, out = 0.0, []
    for i, (w, se) in enumerate(ws):
        sent_start = i == 0 or ws[i - 1][1]
        fill = draw is not None and rng.random() < (ps if sent_start else pi)
        if filler_until_word is not None and i >= filler_until_word:
            fill = False
        if (FILLSPAN or fillspan) and fill and not sent_start and _inside_span(ws, i):
            fill = False
        if n_fill >= max_fill:
            fill = False
        if i > 0:
            t += sentence_pause(rng) if ws[i - 1][1] else hesitation(rng, P, short=not fill)
        if fill:
            run = draw()[:max(1, max_fill - n_fill)]
            n_fill += len(run)
            for f in run:
                d = filler_duration(rng)
                out.append((t + d, f if not out else " " + f, False, t, True))
                t += d
            if not w.startswith(" "):
                w = " " + w
        rel = 0.4 + 0.6 * len(w.strip()) / mean_len
        d = rel / v * math.exp(P.jitter * rng.gauss(0, 1) - P.jitter ** 2 / 2)
        out.append((t + d, w, se, t, False))
        t += d
    case = P.punct or rng.choices([c for c, _ in P.punct_mix], weights=[w for _, w in P.punct_mix])[0]
    return finalize_units(_punctuate(out, case, P.punct_delay), case)


def paste(text: str, rng: random.Random, P: Params = Params()) -> list[Unit]:
    joined = " ".join(split_sentences(text))
    return [Unit(t=P.paste_delay, text=joined, final=True, turn_end=True, sent_end=True, onset=P.paste_delay)]


def typing(text: str, rng: random.Random, P: Params = Params()) -> list[Unit]:
    mu = rng.uniform(*P.typing_mean)
    k = 1.0 / P.typing_cv ** 2
    t, out = 0.0, []
    for w, se in _words(split_sentences(text)):
        t0 = t                      # typing is continuous: a word is being typed from the previous word's arrival
        t += rng.gammavariate(k, mu / k)
        out.append((t, w, se, t0, False))
    return finalize_units(out)


PROCESSES = {"speech": speech, "paste": paste, "typing": typing}


def sample(text: str, rng: random.Random, P: Params = Params(), kind: str | None = None):
    """One input process for one message: returns (kind, units)."""
    if kind is None:
        names, w = zip(*P.mix)
        kind = rng.choices(names, weights=w)[0]
    return kind, PROCESSES[kind](text, rng, P)
