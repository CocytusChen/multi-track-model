"""Deterministic R1d2 candidate extraction and three-valued comparison."""
from functools import lru_cache
import re

from latex2sympy2_extended import latex2sympy
import sympy as sp

from rtstream import spoken_math

KINDS = ("boxed", "answer_phrase", "final_number", "none")
SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
ANSWER = re.compile(r"\b(?:the\s+)?(?:final\s+)?answer(?:\s+in interval notation)?"
                    r"\s*(?:is\b|should be\b|would be\b|[:=])\s*:?\s*", re.I)
REVERSE = re.compile(r"\bis (?:the |my )?(?:final |correct |right )?answer\b", re.I)
BOX = re.compile(r"\\boxed\s*\{")
UNITS = re.compile(r"\s*(?:degrees?|radians?|(?:square |cubic )?(?:units?|inches|feet|cm|miles?|meters?)(?:\^[23])?"
                   r"|calories|dollars?|gallons?|boys|ways|percent|°|\\?%|\^?\{?\\circ\}?)$", re.I)
TEENS = {w + "ths": w for w, n in spoken_math.UNITS.items() if 13 <= n <= 19}
SPOKEN = (set(spoken_math.UNITS) | set(spoken_math.TENS) | set(spoken_math.ORD) | set(spoken_math.SCALES)
          | set(TEENS) | set("negative minus and a an over divided by point the square cube root of times pi".split()))
# Only these words may be part of a mathematical suffix. Keep a single letter
# within an expression, but don't treat a trailing variable name as a number.
MATH = set("sqrt infty pi frac cdot div sin cos tan cot".split())
WORDS = SPOKEN | MATH | set("infinity plus dfrac tfrac".split())


def clean(value):
    s = str(value).strip().rstrip(" \t\n.,:;?$*").lstrip(" \t\n,:;$*")
    s = re.sub(r"\\[()[\]]", "", s)
    s = re.sub(r"\\(?:left|right)\b|\\[,!; ]", "", s)
    s = re.sub(r"\\(?:text|mathrm|mbox)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"^(?:approximately|about|exactly|just)\s+", "", s, flags=re.I)
    s = re.sub(r"(?<=\d) in base \d+$", "", s, flags=re.I)
    return UNITS.sub("", s).strip(" $")


def normalize(value):
    s = clean(value)
    s = re.sub(r"(?<!\d)\.(?=\d)", "0.", s)
    s = re.sub(r"\bone-hundredths\b", "hundredths", s, flags=re.I)
    s = re.sub(r"\b\w+teenths\b", lambda m: "over " + TEENS[m[0]] if m[0] in TEENS else m[0], s)
    words = re.findall("[a-z]+", s.lower())
    if words and set(words) <= SPOKEN and re.fullmatch(r"[a-zA-Z0-9\s.,-]+", s) and len(s) <= 160:
        spoken = spoken_math.to_latex(s)
        if spoken:
            return spoken
    s = re.sub(r"\bsquare root of\s*", r"\\sqrt", s)
    s = s.translate(str.maketrans({"π": r"\pi", "∞": r"\infty", "−": "-", "×": "*", "÷": "/",
                                    "²": "^2", "³": "^3", "√": r"\sqrt"}))
    s = re.sub(r"(?<![a-zA-Z\\])(pi|infty|infinity|sqrt)(?![a-zA-Z])",
               lambda m: "\\" + m[1].replace("infinity", "infty"), s)
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*(\d)(?=\{)", r"\\frac{\1}", s)
    s = re.sub(r"\\frac(\{[^{}]+\})(\d)", r"\\frac\1{\2}", s)
    s = re.sub(r"^(-?)(\d+)\s+(\d+)/(\d+)$", r"\1(\2+\3/\4)", s)
    s = re.sub(r"\\sqrt\s*(\d+|\([^()]+\))", r"\\sqrt{\1}", s)
    s = re.sub(r"\bminus\b", "-", s)
    s = re.sub(r"\bplus\b", "+", s)
    s = re.sub(r"\btimes\b", "*", s)
    s = re.sub(r"\b(?:over|divided by)\b", "/", s)
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    return s


def boxes(text):
    """Balanced boxes, including nested fractions. Ignore unfinished boxes."""
    for match in BOX.finditer(text):
        depth = 1
        for i in range(match.end(), len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if not depth:
                value = normalize(text[match.end():i])
                if value:
                    yield i + 1, value
                break


def suffix(sentence):
    s = clean(sentence)
    # Locate the longest terminal math phrase after prose or a relation.
    start = depth = 0
    for m in re.finditer(r"[a-zA-Z]+(?:'s)?|[()\[\]=:;<>≤≥≈→?]|,(?!\d{3}\b)", s):
        word = m[0].lower()
        if word in "()[]":
            depth += 1 if word in "([" else -1
            continue
        if word == "," and depth > 0:
            continue
        if word not in WORDS and not (len(word) == 1 and word.isalpha()):
            start = m.end()
    tail = s[start:].strip()
    # Keep mixed numbers and "one hundred and five", but split lists.
    tail = re.split(r"(?<!hundred)(?<!thousand)\s+and\s+(?!a half|one half)|(?<!divided)\s+by\s+",
                    tail, flags=re.I)[-1]
    tail = re.sub(r"^(?:(?:and|by|of|over|times|divided|the|(?:a )?point)\s+)+", "", tail, flags=re.I)
    if not tail or len(tail) > 160 or tail[-1] in "+-*/^({[":
        return None
    if tail.count("(") + tail.count("[") != tail.count(")") + tail.count("]") or tail.count("{") != tail.count("}"):
        return None
    value = normalize(tail)
    if re.search(r"\d|\\pi\b|\\infty\b", value) or re.fullmatch(r"[a-z]\s*[-+*/]\s*[a-z]", value):
        return value
    return None


def phrases(sentence):
    for m in ANSWER.finditer(sentence):
        clause = re.split(r",\s+(?=[a-zA-Z])|\s+(?:because|since|which)\b", sentence[m.end():], 1, flags=re.I)[0]
        if BOX.search(clause):
            continue
        value = normalize(clause)
        if value and len(value) <= 160 and (re.search(r"\d|[\\+*/-]", value) or
                                            re.fullmatch(r"(?:[a-z]|[A-Z]\w*|even|odd|east|west|north|south|yes|no)", value)):
            yield m.end() + len(clause), value
    for m in REVERSE.finditer(sentence):
        before = sentence[:m.start()].strip()
        value = suffix(before)
        if not value and (symbol := re.search(r"\b([a-zA-Z])$", before)):
            value = symbol[1]
        if value:
            yield m.end(), value


def extract_candidate(text, *, post=False):
    """Use kind priority for replies. In thoughts prefer the latest occurrence."""
    if not post:
        found = list(boxes(text))
        if found:
            return "boxed", found[-1][1]
    sentences = SENTENCE.split(text.strip())
    for sentence in reversed(sentences):
        matches = [(pos, "answer_phrase", value) for pos, value in phrases(sentence)]
        if post:
            matches.extend((pos, "boxed", value) for pos, value in boxes(sentence))
            # A later clause may supersede a box or an explicit answer.
            end = max((pos for pos, _, _ in matches), default=0)
            last = suffix(sentence[end:])
            if last:
                return "final_number", last
        if matches:
            return max(matches)[1:]
    last = None if post else suffix(sentences[-1])
    if last:
        return "final_number", last
    return "none", None


@lru_cache(maxsize=8192)
def parse(value):
    """Use a LaTeX grammar, never Python eval on generated text."""
    if len(value) > 160 or re.search(r"\d{40}|\^\s*\{?\d{5}|!{2}", value):
        return None
    if any(w not in MATH for w in re.findall("[a-zA-Z]{2,}", value)):
        return None
    try:
        expr = latex2sympy(value)
        if isinstance(expr, sp.Basic) and not expr.has(sp.zoo, sp.nan):
            return expr
    except Exception:  # latex2sympy raises plain Exception for grammar errors
        pass
    return None


def compare(x, y):
    if x == y:
        return True
    if isinstance(x, (sp.Tuple, sp.Interval)) and type(x) is type(y):
        if len(x.args) != len(y.args):
            return False
        return all(compare(a, b) for a, b in zip(x.args, y.args))
    if isinstance(x, sp.Expr) and isinstance(y, sp.Expr):
        delta = sp.simplify(x - y)
        if delta.is_number:
            return bool(abs(delta.evalf(20)) <= 1e-6)
        return delta == 0
    return False


def equivalent(a, b):
    """None for missing values or undecidable comparisons, including unparsed mismatches."""
    if a is None or b is None:
        return None
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return None
    if re.sub(r"\s+", "", a) == re.sub(r"\s+", "", b):
        return True
    x, y = parse(a), parse(b)
    if x is None or y is None:
        return None
    try:
        return compare(x, y)
    except (ArithmeticError, TypeError, ValueError, NotImplementedError):
        return None
