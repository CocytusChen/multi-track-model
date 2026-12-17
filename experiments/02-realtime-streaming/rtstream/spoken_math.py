"""Spoken math answers to LaTeX (lmath rerun; MATH500 eval later): the student answers aloud ("three
quarters", "the square root of two", "two pi over three"), which symbolic matching against MATH-style golds misses.
to_latex(phrase) turns one spoken answer phrase into a LaTeX string, or None:
  numbers     cardinal words ("forty-two", "one hundred and five"), digits, decimals ("three point five", "0.5"),
              negatives ("negative five", "minus two")
  fractions   "three quarters", "two thirds", "one half", "a third", "seven halves", "five over seven", "5/7",
              "three and a half" (mixed numbers)
  radicals    "the square root of two", "three root two", "two times the square root of three", "the cube root of 5"
  pi          "pi", "two pi", "pi over four", "three pi halves"
  percent     "fifty percent" -> 50 (MATH golds give the number)
spoken_answers(reply) returns candidates from the end of the reply: the phrase after "is" / "equals" / "comes to" /
"answer:" in the last sentences, and the last sentence itself. lmath_ok uses them only when the reply has no
\\boxed{} payload (the boxed value stays authoritative).
"""
from __future__ import annotations

import re

UNITS = dict(zero=0, one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10, eleven=11,
             twelve=12, thirteen=13, fourteen=14, fifteen=15, sixteen=16, seventeen=17, eighteen=18, nineteen=19)
TENS = dict(twenty=20, thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90)
SCALES = dict(hundred=100, thousand=1000, million=10 ** 6)
ORD = dict(half=2, halves=2, third=3, thirds=3, quarter=4, quarters=4, fourth=4, fourths=4, fifth=5, fifths=5,
           sixth=6, sixths=6, seventh=7, sevenths=7, eighth=8, eighths=8, ninth=9, ninths=9, tenth=10, tenths=10,
           eleventh=11, elevenths=11, twelfth=12, twelfths=12, sixteenth=16, sixteenths=16, hundredth=100,
           hundredths=100)


ORD_UNITS = dict(first=1, second=2, third=3, fourth=4, fifth=5, sixth=6, seventh=7, eighth=8, ninth=9)
for _w, _v in dict(twentieth=20, thirtieth=30, fortieth=40, fiftieth=50, sixtieth=60, seventieth=70, eightieth=80,
                   ninetieth=90, thousandth=1000).items():
    ORD[_w], ORD[_w + "s"] = _v, _v


def _ordtok(w):
    """A denominator token: an ordinal word or a joined compound ("ordx64" for "sixty-fourths")."""
    if w in ORD:
        return ORD[w]
    m = re.fullmatch(r"ordx(\d+)", w)
    return int(m.group(1)) if m else None


def _num(ws, i):
    """Parse a number starting at ws[i]: returns (value, next index) or (None, i)."""
    if i < len(ws) and re.fullmatch(r"-?\d+(?:\.\d+)?", ws[i]):
        v = float(ws[i]) if "." in ws[i] else int(ws[i])
        j = i + 1
        if j + 1 < len(ws) and ws[j] == "point" and re.fullmatch(r"\d+", ws[j + 1]):
            return float(f"{v}.{ws[j + 1]}"), j + 2
        return v, j
    if i < len(ws) and ws[i] in ("a", "an") and i + 1 < len(ws) and (ws[i + 1] in ORD or ws[i + 1] in SCALES):
        return 1, i + 1
    tot, cur, j, seen = 0, 0, i, False
    while j < len(ws):
        w = ws[j]
        if w in UNITS:
            cur += UNITS[w]
        elif w in TENS:
            cur += TENS[w]
        elif w in SCALES and (seen or cur):
            cur = max(cur, 1) * SCALES[w]
            if SCALES[w] >= 1000:
                tot, cur = tot + cur, 0
        elif w == "and" and seen and j > i and ws[j - 1] in SCALES and j + 1 < len(ws) and \
                (ws[j + 1] in UNITS or ws[j + 1] in TENS):
            pass                                               # B3 (26 Nov): only after hundred / thousand / million
        else:
            break
        seen = True
        j += 1
    if not seen:
        return None, i
    v = tot + cur
    if j + 1 < len(ws) and ws[j] == "point":                   # "three point five", "two point two five"
        digs, k = "", j + 1
        while k < len(ws) and (ws[k] in UNITS and UNITS[ws[k]] < 10 or re.fullmatch(r"\d", ws[k])):
            digs += str(UNITS.get(ws[k], ws[k]))
            k += 1
        if digs:
            return float(f"{v}.{digs}"), k
    return v, j


def _atom(ws, i):
    """A number, a radical or pi, with an optional ordinal denominator: (latex, next index) or (None, i)."""
    sign = ""
    if i < len(ws) and ws[i] in ("negative", "minus"):
        sign, i = "-", i + 1
    if i < len(ws) and ws[i] == "the":
        i += 1
    v, j = _num(ws, i)
    coef = None if v is None else v
    k = j if v is not None else i
    if k < len(ws) and ws[k] == "times":
        k += 1
        if k < len(ws) and ws[k] == "the":
            k += 1
    rad = None
    if k + 2 < len(ws) and ws[k] in ("square", "cube") and ws[k + 1] == "root" and ws[k + 2] == "of":
        r, k2 = _num(ws, k + 3)
        if r is not None:
            rad = (f"\\sqrt{{{_fmt(r)}}}" if ws[k] == "square" else f"\\sqrt[3]{{{_fmt(r)}}}")
            k = k2
    elif coef is not None and k + 1 < len(ws) and ws[k] == "root":        # "three root two"
        r, k2 = _num(ws, k + 1)
        if r is not None:
            rad, k = f"\\sqrt{{{_fmt(r)}}}", k2
    if rad is not None:
        out = (f"{_fmt(coef)}{rad}" if coef not in (None, 1) else rad)
    elif k < len(ws) and ws[k] == "pi":
        out, k = (f"{_fmt(coef)}\\pi" if coef not in (None, 1) else "\\pi"), k + 1
    elif coef is not None:
        out, k = _fmt(coef), j
    else:
        return None, i
    if k < len(ws) and _ordtok(ws[k]) and coef is not None and rad is None and "\\pi" not in out:
        return f"{sign}\\frac{{{_fmt(coef)}}}{{{_ordtok(ws[k])}}}", k + 1     # "three quarters", "seven halves"
    if k < len(ws) and _ordtok(ws[k]) and "\\pi" in out:                      # "three pi halves"
        return f"{sign}\\frac{{{out}}}{{{_ordtok(ws[k])}}}", k + 1
    return sign + out, k


def _fmt(v):
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v)


PAIR_RE = re.compile(r"[(\[]\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*[)\]]")


def to_latex(phrase: str):
    raw = phrase.strip().strip("$ .")
    m = PAIR_RE.search(raw)                                     # an ordered pair or an interval, as written
    if m and len(raw) <= len(m.group(0)) + 12:
        return m.group(0)
    p = phrase.lower().replace("**", " ").replace("+", " plus ").replace("\u00d7", " times ")
    p = p.replace("\u03c0", " pi ").replace("\u221a", " square root of ").replace("\u2212", "-")   # B3: π, √, −
    p = re.split(r",\s*(?:which|so|and|that|since|because)\b|\s+(?:which|since|because)\s+", p)[0]   # B3: one clause
    p = re.sub(r"(?<![\w.])-(?=\d)", "minus ", p)               # "-5" keeps its sign
    p = re.sub(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-(first|second|third|fourth|fifth|sixth|"
               r"seventh|eighth|ninth)(s?)\b", lambda m: f"ordx{TENS[m.group(1)] + ORD_UNITS[m.group(2)]}", p)
    p = p.replace("-", " ").replace(",", "")
    p = re.sub(r"(\d)\s*/\s*(\d)", r"\1 over \2", p)
    pct = bool(re.search(r"\b(?:percent|per cent)\b|%", p))
    p = re.sub(r"\b(percent|per cent)\b|%", "", p)
    ws = re.findall(r"ordx\d+|\d+(?:\.\d+)?|[a-z]+", p)
    ws = [w for w in ws if w not in ("exactly", "about", "just", "so", "it", "its", "is", "equals", "be")]
    if not ws:
        return None
    a, k = _atom(ws, 0)
    if a is None:
        return None
    if any(w in ("plus", "minus", "times") for w in ws[k:k + 2]):
        return None                                              # B3: an expression ("19 + √13"), not one value
    if pct:
        return a + "\\%"                                        # B3: "fifty percent" -> 50\% (equal() ignores the %)
    if k + 2 < len(ws) and ws[k] == "and":                       # mixed: "three and a half", "three and two thirds"
        num, k2 = (1, k + 2) if ws[k + 1] in ("a", "an") else _num(ws, k + 1)
        if num is not None and k2 < len(ws) and _ordtok(ws[k2]):
            n = _ordtok(ws[k2])
            try:
                whole = int(a)
            except ValueError:
                return None
            neg = whole < 0 or a.startswith("-")
            v = abs(whole) * n + int(num)
            return ("-" if neg else "") + f"\\frac{{{v}}}{{{n}}}"   # B3: the sign applies to the whole number
    if k < len(ws) and ws[k] in ("over", "divided"):
        k += 2 if ws[k] == "divided" and k + 1 < len(ws) and ws[k + 1] == "by" else 1
        b, k = _atom(ws, k)
        if b is None:
            return None
        neg = a.startswith("-")
        return ("-" if neg else "") + f"\\frac{{{a.lstrip('-')}}}{{{b}}}"
    return a


ANS_RE = re.compile(r"(?:\bis\b|\bequals\b|\bcomes to\b|\bcomes out to\b|\bgives\b|\banswer[:,]?\s*(?:is)?)\s+([^.;!?]+)",
                    re.I)
# B3 (review 26 Nov): a trigger, then the phrase after the LAST trigger of the sentence ("The radius is 3, so the
# answer is 9 pi." -> "9 pi", not "3, so the answer is 9 pi" -> 3); "answer is / answer:" triggers come first
TRIG_RE = re.compile(r"\b(?:the\s+)?(?:final\s+)?answer\b[:,]?\s*(?:is\b)?|\bis\b|\bequals\b|\bcomes(?: out)? to\b|"
                     r"\bgives\b|\bresults? in\b|\bget\b|\bgot\b|\bleaves\b|\bleft with\b|\btakes\b|\bcosts\b|"
                     r"\bweighs\b|\btotals\b|\bmakes\b|\bsaved?\b|\bsaves\b|=", re.I)


def _phrases(sentence: str) -> list[str]:
    """The phrases that follow the triggers of one sentence: after the last "answer" trigger, then after the last
    trigger of any kind, then the earlier ones (right to left)."""
    ms = list(TRIG_RE.finditer(sentence))
    ans = [m for m in ms if "answer" in m.group(0).lower()]
    order = ([ans[-1]] if ans else []) + list(reversed(ms))
    out = []
    for m in order:
        ph = sentence[m.end():].strip(" :,")
        if ph and ph not in out:
            out.append(ph)
    return out


def equal(a, b, math_ok) -> bool:
    """math_ok, also with a trailing percent sign ignored on both sides ("50\\%" == "50")."""
    if a is None or b is None:
        return False
    strip = lambda x: re.sub(r"\s*\\?%\s*$", "", str(x).strip())   # noqa: E731
    try:
        return bool(math_ok(a, b) or math_ok(strip(a), strip(b)))
    except Exception:
        return False


def spoken_answers(reply: str) -> list[str]:
    """LaTeX candidates from the last three sentences, the last one first."""
    sents = [s for s in re.split(r"(?<=[.!?])\s+", (reply or "").strip()) if s.strip()][-3:]
    out = []
    for s in reversed(sents):
        for m in _phrases(s.rstrip(".!? ")):
            x = to_latex(m)
            if x and x not in out:
                out.append(x)
        if len(s.split()) <= 8:                                 # a short sentence may be the answer itself
            x = to_latex(s)
            if x and x not in out:
                out.append(x)
    return out


# ---- numbers to words (a plain box value inserted into the spoken reply) ----------------------------
_U = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen " \
     "eighteen nineteen".split()
_T = "x x twenty thirty forty fifty sixty seventy eighty ninety".split()


def cardinal(n: int) -> str:
    if n < 0:
        return "minus " + cardinal(-n)
    if n < 20:
        return _U[n]
    if n < 100:
        return _T[n // 10] + ("-" + _U[n % 10] if n % 10 else "")
    if n < 1000:
        return _U[n // 100] + " hundred" + (" " + cardinal(n % 100) if n % 100 else "")
    for scale, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= scale:
            return cardinal(n // scale) + " " + name + (" " + cardinal(n % scale) if n % scale else "")
    return str(n)


def _ordinal(n: int) -> str:
    w = cardinal(n)
    head, _, last = w.rpartition(" ")
    last2 = last.split("-")[-1]
    fix = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
           "twelve": "twelfth"}
    o = fix.get(last2) or (last2[:-1] + "ieth" if last2.endswith("y") else last2 + "th")
    last = "-".join(last.split("-")[:-1] + [o])
    return (head + " " if head else "") + last


def fraction_words(a: int, b: int) -> str:
    """3/4 -> "three quarters", 1/2 -> "one half", 5/7 -> "five sevenths", 37/64 -> "thirty-seven sixty-fourths"."""
    sign = "minus " if (a < 0) != (b < 0) else ""
    a, b = abs(a), abs(b)
    if b == 2:
        den = "half" if a == 1 else "halves"
    elif b == 4:
        den = "quarter" if a == 1 else "quarters"
    else:
        den = _ordinal(b) + ("" if a == 1 else "s")
    return sign + cardinal(a) + " " + den


PLAIN_RE = {
    "int": re.compile(r"-?\d{1,3}(?:,\d{3})+|-?\d+"),
    "decimal": re.compile(r"-?\d+\.\d+"),
    "fraction": re.compile(r"(-?\d+)\s*/\s*(\d+)|\\[dt]?frac\{(-?\d+)\}\{(\d+)\}|(-)\\[dt]?frac\{(\d+)\}\{(\d+)\}"),
    "percent": re.compile(r"(-?\d+(?:\.\d+)?)\s*\\?%"),
}


def plain_value(v: str):
    """(type, spoken text) for a plain box value: int / decimal as written, fraction / percent in words; else None
    (LaTeX, an expression, an interval, a set)."""
    x = v.strip().strip("$").replace("\\!", "").replace("\\,", "").strip()
    x = re.sub(r"^\\text\{([^{}]*)\}$", r"\1", x).strip()
    for k in ("int", "decimal"):
        if PLAIN_RE[k].fullmatch(x):
            return k, x
    m = PLAIN_RE["percent"].fullmatch(x)
    if m:
        return "percent", m.group(1) + " percent"
    m = PLAIN_RE["fraction"].fullmatch(x)
    if m:
        g = m.groups()
        if g[0] is not None:
            a, b = int(g[0]), int(g[1])
        elif g[2] is not None:
            a, b = int(g[2]), int(g[3])
        else:
            a, b = -int(g[5]), int(g[6])
        if b > 0:
            return "fraction", fraction_words(a, b)
    return None
