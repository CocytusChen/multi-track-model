"""Deterministic word errors and sparse punctuation for P3 speech specs."""
from collections import Counter, defaultdict
from functools import lru_cache
import random
import re
import string
import unicodedata

from analysis.exp02.mix_export_eval import load_para_whitelist
from analysis.exp02.ood_common import question, read_rows, stable_seed


NUMBER_WORDS = frozenset("""zero one two three four five six seven eight nine ten eleven twelve thirteen
fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety
hundred thousand million billion trillion half halves quarter quarters twice double triple dozen dozens
first second third fourth fifth sixth seventh eighth ninth tenth""".split())
CRITICAL = frozenset("more less fewer each per times total every left remaining than not no all only".split())
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
ALPHA = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
QUOTED = re.compile(r"""(?<!\w)'(?:\\.|(?<=\w)'(?=\w)|[^'\\])*?'(?!\w)|"""
                    r""""(?:\\.|[^"\\])*?"|“[^”]*”|(?<!\w)‘(?:(?<=\w)’(?=\w)|[^’])*?’(?!\w)""")
LATEX = re.compile(r"""\$\$.*?\$\$|\\\(.*?\\\)|\\\[.*?\\\]|\\begin\{([^}]+)\}.*?\\end\{\1\}|"""
                   r"""(?<!\$)\$(?!\$)[^\n$]+?\$(?![\d$])|\\[a-zA-Z]+\*?""", re.S)
DIGITS = re.compile(r"[+\-−]?[\$€£]?\d+(?:[.,:/]\d+)*(?:%|°)?")
OPERATORS = frozenset("=+−±×÷*/^%<>≤≥≠√≈∑∏$")
SPARSE = frozenset(",;:\"“”")
INSERTIONS = ("the", "a", "uh", "and")
SOUNDEX = dict(zip("bfpvcgjkqsxzdtlmnr", "111122222222334556"))


def soundex(word):
    word = "".join(c for c in word.lower() if c in string.ascii_lowercase)
    if not word:
        return ""
    digits, prev = [], SOUNDEX.get(word[0])
    for c in word[1:]:
        if c in "hw":
            continue
        code = SOUNDEX.get(c)
        if code and code != prev:
            digits.append(code)
        prev = code
    return (word[0] + "".join(digits) + "000")[:4]


def word_key(token):
    # WER is case and punctuation insensitive, over the original question words.
    return "".join(c for c in token.casefold().replace("’", "'")
                   if c.isalnum() or c == "'").strip("'")


def wer_words(text):
    return [key for w in text.split() if (key := word_key(w))]


def word_errors(before, after):
    row = list(range(len(after) + 1))
    for i, x in enumerate(before, 1):
        new = [i]
        for j, y in enumerate(after, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def _protect(mask, start, end):
    mask[start:end] = [True] * (end - start)


@lru_cache(maxsize=1)
def _para():
    return load_para_whitelist()


def _latex_end(text, end):
    # Extend a standalone LaTeX command over any balanced optional/required arguments.
    while True:
        pos = end
        while pos < len(text) and text[pos] in " \t":
            pos += 1
        if pos == len(text) or text[pos] not in "{[":
            return end
        closers = []
        for i in range(pos, len(text)):
            c = text[i]
            if i > pos and text[i - 1] == "\\":
                continue
            if c in "{[":
                closers.append("}" if c == "{" else "]")
            elif c == closers[-1]:
                closers.pop()
                if not closers:
                    end = i + 1
                    break
        else:
            return end


def protected_mask(text, constraints):
    mask = [False] * len(text)
    for pattern in (*_para(), QUOTED):
        for m in pattern.finditer(text):
            _protect(mask, *m.span())
    for constraint in constraints:
        literal = constraint.get("text", "")
        if literal and (start := text.find(literal)) >= 0:
            _protect(mask, start, start + len(literal))
    for m in LATEX.finditer(text):
        end = _latex_end(text, m.end()) if m[0].startswith("\\") else m.end()
        _protect(mask, m.start(), end)

    for m in re.finditer(r"\S+", text):
        raw = m[0]
        if any(c in OPERATORS or unicodedata.category(c) == "Sm" for c in raw):
            # Preserve a compact formula or symbol, while allowing sentence marks after it to drop.
            _protect(mask, m.start(), m.start() + len(raw.rstrip(".,;:!?")))
    for m in re.finditer(r"(?<!\w)([A-Za-z0-9.]+)(\s*[=+−±×÷*/^<>≤≥≠≈]\s*)([A-Za-z0-9.]+)(?!\w)", text):
        if any(c.isspace() for c in m[2]):
            _protect(mask, m.start(), m.end() - len(m[0]) + len(m[0].rstrip(".")))

    numbers = list(DIGITS.finditer(text))
    for m in WORD.finditer(text):
        key = m[0].casefold()
        if key in NUMBER_WORDS:
            numbers.append(m)
        elif key in CRITICAL:
            _protect(mask, *m.span())
    for m in numbers:
        _protect(mask, *m.span())
        # Treat the first following lexical word as a possible unit.
        unit = re.match(r"\s*(?:[-–]\s*)?([^\W\d_]+(?:[.'’·/^-][^\W\d_]+)*)", text[m.end():])
        if unit:
            end = m.end() + unit.end()
            _protect(mask, m.end(), end)
            if unit[1].lower() in {"square", "cubic", "fluid", "metric", "us", "u.s", "degrees"}:
                detail = re.match(r"\s+[^\W\d_]+", text[end:])
                if detail:
                    _protect(mask, end, end + detail.end())
    return mask


def vocabulary(data):
    counts = Counter()
    for row in read_rows(data / "dolly/databricks-dolly-15k.jsonl"):
        for name in ("instruction", "context", "response"):
            counts.update(w.lower() for w in ALPHA.findall(row[name]))
    for split in ("train", "test"):
        seen = set()
        for row in read_rows(data / f"cf/gsm8k_{split}/groups_perturb.jsonl"):
            idx = row["gsm8k_idx"]
            if idx not in seen:
                seen.add(idx)
                real = next(b for b in row["branches"] if b["src"] == "real")
                counts.update(w.lower() for w in ALPHA.findall(real["question"]))
    return counts


class Substitutions:
    def __init__(self, counts):
        self.counts = counts
        self.keys = defaultdict(list)
        for word in sorted(counts, key=lambda w: (-counts[w], w)):
            if word not in NUMBER_WORDS | CRITICAL:
                self.keys[soundex(word)].append(word)

    @lru_cache(maxsize=4096)
    def for_word(self, word):
        word = word.lower()
        same = next((w for w in self.keys[soundex(word)] if word_key(w) != word_key(word)), None)
        if same:
            return same
        near = set()
        for i in range(len(word) + 1):
            if i < len(word):
                near.add(word[:i] + word[i + 1:])
                near.update(word[:i] + c + word[i + 1:] for c in string.ascii_lowercase)
            near.update(word[:i] + c + word[i:] for c in string.ascii_lowercase)
        valid = [w for w in near if w and w not in NUMBER_WORDS | CRITICAL and word_key(w) != word_key(word)]
        return min(valid, key=lambda w: (-self.counts[w], w))


def _punctuation(text, mask, rng):
    from rtstream.arrival import split_sentences

    finals, start = set(), 0
    for sentence in split_sentences(text):
        start = text.index(sentence, start) + len(sentence)
        stop = start
        while stop and text[stop - 1] in "\"'”’)]":
            stop -= 1
        while stop and text[stop - 1] in ".!?":
            stop -= 1
            finals.add(stop)
    for i, char in enumerate(text):
        if mask[i]:
            yield char
        elif char in SPARSE or (char in "'’‘" and
                               (i == 0 or i == len(text) - 1 or not (text[i - 1].isalnum() and text[i + 1].isalnum()))):
            yield ""
        elif i in finals and rng.random() >= 0.5:
            yield ""
        else:
            yield char.lower()


def corrupt(text, constraints, src, level, substitutions, anchors=()):
    rng = random.Random(stable_seed(src, level))
    mask = protected_mask(text, constraints)
    words = [w for w in re.finditer(r"\S+", text) if word_key(w[0])]
    blocked = [any(mask[w.start():w.end()]) for w in words]
    mutable = {}
    for i, w in enumerate(words):
        core = ALPHA.search(w[0])
        if not blocked[i] and core and word_key(core[0]) == word_key(w[0]):
            mutable[i] = (w.start() + core.start(), w.start() + core.end())
    inserts = {i for i in mutable if i + 1 < len(words) and not blocked[i + 1]
               and not any(words[i].end() <= p <= words[i + 1].start() for p in anchors)}
    surface = list(_punctuation(text, mask, rng))
    edits = []
    inserted = set()
    want = level * len(words)
    count = int(want) + (rng.random() < want % 1)
    choices = rng.choices(("substitution", "deletion", "insertion"), (0.6, 0.2, 0.2), k=count)
    for kind in choices:
        if kind == "insertion":
            valid = sorted(inserts)
        elif kind == "deletion":
            valid = sorted(mutable.keys() - {i + 1 for i in inserted})
        else:
            valid = sorted(mutable)
        if not valid:
            continue
        i = rng.choice(valid)
        start, end = mutable.pop(i)
        inserts.discard(i)
        old, new = text[start:end], ""
        if kind == "substitution":
            new = substitutions.for_word(old)
            surface[start:end] = [new] + [""] * (end - start - 1)
        elif kind == "deletion":
            # Remove the word and its attached punctuation. Preserve separation from
            # adjacent words and the exact contents of protected spans.
            w = words[i]
            surface[w.start():w.end()] = [""] * (w.end() - w.start())
            inserts.discard(i - 1)
        else:
            new = rng.choice(INSERTIONS)
            surface[words[i].end() - 1] += " " + new
            inserted.add(i)
            old = ""
        edits.append(dict(kind=kind, word=i + 1, before=old, after=new))
    noisy = "".join(surface)
    n = len(words)
    meta = dict(level=level, wer=word_errors(wer_words(text), wer_words(noisy)) / n if n else 0,
                protected_share=sum(blocked) / n if n else 0, edits=edits)
    return noisy, {p: len("".join(surface[:p])) for p in anchors}, meta


def noise_specs(specs, level, substitutions):
    items = defaultdict(list)
    for spec in specs:
        items[spec["src"]].append(spec)
    changed = {}
    for src, group in items.items():
        questions = [question(spec) for spec in group]
        text = questions[0][0]
        if any(other != text for other, _ in questions):
            raise ValueError(f"Question differs across forms of {src}")
        anchors = {p for _, p in questions if p is not None}
        cutoff = group[0].get("filler_until_word")
        cutoff_char = None
        if cutoff is not None:
            source_words = list(re.finditer(r"\S+", text))
            cutoff_char = source_words[cutoff].start() if cutoff < len(source_words) else len(text)
            anchors.add(cutoff_char)
        noisy, offsets, meta = corrupt(text, group[0].get("constraints", []), src, level, substitutions, anchors)
        if cutoff_char is not None:
            meta["filler_until_word"] = len(noisy[:offsets[cutoff_char]].split())
        for spec, (_, p) in zip(group, questions):
            row = dict(spec, text=noisy, ood_probe=f"p3w{round(100 * level):02}", asr_probe=meta)
            if p is not None:
                pos = offsets[p]
                row["text"] = noisy[:pos] + spec["event_text"] + " " + noisy[pos:]
                row["asr_probe"] = dict(meta, inline_remark_char=pos)
            changed[spec["id"]] = row
    return [changed[spec["id"]] for spec in specs]
