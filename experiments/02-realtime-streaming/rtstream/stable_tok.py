"""Stable-prefix tokenization of streamed user text (Exp 02 plan 1.3; P0 design section 3).

Qwen's tokenizer = NFC normalizer -> regex pre-tokenizer (Split, Isolated) -> ByteLevel -> BPE, and BPE merges never
cross pre-tokenizer chunks, so `encode(text)` is the concatenation of BPE(chunk) over the chunks of NFC(text).
StableTokenizer keeps the arrived text, re-pre-tokenizes it on every feed, and emits BPE of each chunk that no later
text can change:
  - every chunk except the last one (the last can still grow, re-split by the `\\s+(?!\\S)` lookahead, or merge with
    the next character), and except chunks that reach past the last NFC starter (a later combining mark can reorder
    and compose from there on);
  - the last chunk too when the source says the unit is final (`unit_final`: the next unit starts with a space or the
    turn ends) or at `turn_end` (everything is flushed).
Hold conditions that the source must respect (asserted, never silently broken):
  - a unit that starts with a combining mark (Unicode category M*) can change the previous character under NFC, so the
    previous unit must not have been marked final (`unit_final=False`);
  - `unit_final=True` promises that the next unit starts with a single ASCII space followed by a non-space character,
    or that the turn ends.
Every emission is checked against what was emitted before: an already emitted chunk that changes raises
StableTokenizerError (the property test in rtstream/tests/test_stable_tok.py drives this with random splits).
"""

from __future__ import annotations

import unicodedata


LATE_PUNCT = ".,?!;:"   # may follow a final unit that ends in a letter or digit (Qwen's pre-tokenizer splits there)


class StableTokenizerError(RuntimeError):
    pass


def is_combining(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M")


def _composes_backwards(ch: str) -> bool:
    """Characters that NFC may combine with what precedes them: combining marks (category M*) and Hangul medial /
    final jamo (they compose with a preceding leading jamo or LV syllable)."""
    o = ord(ch)
    return is_combining(ch) or 0x1161 <= o <= 0x1175 or 0x11A8 <= o <= 0x11C2


def last_starter(t: str) -> int:
    """Index of the last character that no later character can change under NFC (len(t) if t is empty)."""
    for i in range(len(t) - 1, -1, -1):
        if not _composes_backwards(t[i]):
            return i
    return 0


class StableTokenizer:
    def __init__(self, tokenizer):
        bt = tokenizer.backend_tokenizer
        self._norm, self._pre, self._bpe = bt.normalizer, bt.pre_tokenizer, bt.model
        self.reset()

    def reset(self):
        self.raw = ""            # the arrived text (each unit NFC-normalized at the source)
        self.emitted_chunks = []  # chunk strings (byte-level) already emitted
        self.ids = []             # all emitted token ids
        self.prev_final = False
        self.done = False

    def _chunks(self, text: str, with_hold: bool = False):
        t = self._norm.normalize_str(text) if self._norm is not None else text
        pieces = self._pre.pre_tokenize_str(t)
        chunks = [p for p, _ in pieces]
        if not with_hold:
            return chunks
        # NFC can reorder and compose everything from the last starter on (19 Nov: a combining cedilla arriving after
        # a combining diaeresis turned an already emitted "G" into "Ģ"), so chunks reaching past it are held
        i = last_starter(t)
        n_safe = sum(1 for _, (a, b) in pieces if b <= i)
        return chunks, n_safe

    def _bpe_ids(self, chunk: str) -> list[int]:
        return [tok.id for tok in self._bpe.tokenize(chunk)]

    def feed(self, unit: str, unit_final: bool = False, turn_end: bool = False) -> list[int]:
        """Append one arriving unit (a word, a typed piece, a pasted block); return the newly stable token ids."""
        if self.done:
            raise StableTokenizerError("feed after turn_end")
        # NFC at the source, per arriving unit, with the tokenizer's own normalizer: Python's
        # unicodedata implements a different Unicode version and disagrees on some code points (found 19 Nov)
        unit = self._norm.normalize_str(unit) if self._norm is not None else unit
        if unit and self.prev_final:
            if is_combining(unit[0]):
                raise StableTokenizerError("a unit starting with a combining mark follows a unit marked final")
            space_word = unit[0] == " " and (len(unit) == 1 or not unit[1].isspace())
            # delayed punctuation : ".,?!;:" after a letter or digit always starts a new pre-token chunk
            late_punct = unit[0] in LATE_PUNCT and self.raw[-1:].isalnum()
            if not (space_word or late_punct):
                raise StableTokenizerError(f"unit after a final unit must start with one space: {unit[:8]!r}")
        self.raw += unit
        chunks, n_safe = self._chunks(self.raw, with_hold=True)
        n_stable = len(chunks) if (turn_end or unit_final) else min(n_safe, max(0, len(chunks) - 1))
        # everything emitted before must still be a prefix of the current chunking
        k = len(self.emitted_chunks)
        if chunks[:k] != self.emitted_chunks:
            raise StableTokenizerError(f"emitted chunks changed: {self.emitted_chunks[-3:]} -> {chunks[max(0, k - 3):k]}")
        new = []
        for c in chunks[k:n_stable]:
            self.emitted_chunks.append(c)
            new += self._bpe_ids(c)
        self.ids += new
        self.prev_final = unit_final and not turn_end
        if turn_end:
            self.done = True
        return new

    def pending_text(self) -> str:
        """The arrived text not yet emitted (for logging and tests)."""
        return "".join(self._chunks(self.raw)[len(self.emitted_chunks):])
