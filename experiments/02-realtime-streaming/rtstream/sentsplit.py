"""One sentence splitter for P2 (the user, 20 Nov: use NLTK's Punkt, no hand-written rules): NLTK's English
PunktSentenceTokenizer (punkt_tab data, nltk 3.10.4, Apache-2.0). The data lives in $RTSTREAM_ROOT/nltk_data (copied
once from the punkt_tab package; nltk's search path is set to that directory only, never the home directory).
Behind RT_SENT=punkt (full scale); otherwise the callers keep the old period rule, so earlier runs stay reproducible.
  split(text)            Punkt sentences (whitespace-stripped, punctuation kept)
  breaks(text)           character offsets where a new sentence starts (span_tokenize), for insertion points.
                         Only boundaries between words count: Punkt sometimes ends a sentence inside a token (before
                         the closing quote of '...think.",'; 129 inputs), and the callers rebuild the text from
                         sentences joined by single spaces, so such a split would change the user's text
  prefix_complete(text)  causal end test on arrived text only: Punkt's first-pass decision on the last token is a
                         sentence break ("?", "!", a period that is not an abbreviation, initial or ellipsis). At the end
                         of a prefix Punkt has no next word, so the second (orthographic) pass cannot apply; "Mr."
                         and "a.m." are abbreviations and do not complete a part, "?" does.
  EXTRA_ABBREV           abbreviations added to Punkt's parameters where it is systematically wrong on our data
                         (rtstream: none beyond these, "Sentence splitting")
"""

from __future__ import annotations

from rtstream import paths as rtpaths

import functools
import os

ON = os.environ.get("RT_SENT", "") == "punkt"
NLTK_DATA = os.environ.get("NLTK_DATA")
# Punkt's English model (Penn Treebank WSJ) lacks "e.g." / "i.e.": 112 false sentence ends in the full-scale inputs
# ("blanks in square brackets, e.g. [city]"). Its other misses on our data are breaks it does not see (a capital letter
# as an initial, "ft.", "p.m.", "Jan.", "wash."): conservative, and removing those abbreviations would break "Jan. 1"
EXTRA_ABBREV: set[str] = {"e.g", "i.e"}


@functools.lru_cache(maxsize=1)
def _tok():
    import nltk
    nltk.data.path[:] = [NLTK_DATA or os.path.join(rtpaths.root(), "nltk_data")]
    from nltk.tokenize.punkt import PunktTokenizer
    t = PunktTokenizer("english")
    t._params.abbrev_types.update(EXTRA_ABBREV)
    return t


def breaks(text: str) -> set[int]:
    return {a for a, _ in _tok().span_tokenize(text) if a == 0 or text[a - 1].isspace()}


def split(text: str) -> list[str]:
    st = sorted(breaks(text) | {0})
    return [x for x in (text[a:b].strip() for a, b in zip(st, st[1:] + [len(text)])) if x]


def prefix_complete(text: str) -> bool:
    t = _tok()
    s = text.rstrip()
    if not s:
        return False
    toks = list(t._annotate_first_pass(t._tokenize_words(s)))
    return bool(toks) and bool(toks[-1].sentbreak)
