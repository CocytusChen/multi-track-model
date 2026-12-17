"""Conservative, gold-independent final-answer extraction for native B rollouts."""
import re

from analysis.interaction.rescore_last import math_ok
from rtstream.spoken_math import ORD, SCALES, TENS, UNITS, to_latex
from smodel.rl.episodes import same_answer, stream_answer

AMBIGUOUS = re.compile(r"\b(?:or|either|maybe|perhaps|possibly|could|might|not|guess|candidates?|"
                       r"unsure|if|suppose|try|alternatively)\b|[?;]|\\(?:lor|pm)\b|±", re.I)
NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
GSM_END = re.compile(rf"(?:\banswer\s*(?:is\s*:?|:)|\\boxed\{{)\s*\$?({NUMBER})"
                     r"\}?\$?(?:\s+[a-zA-Z]+){0,4}[.!]?$", re.I)
CUE = re.compile(r"\b(?:is\b|are\b|was\b|will be\b|equals?\b|gives(?: us)?|equal to|should have|"
                 r"maximum of|minimum of|simplifies to|comes to|answer\s*:|result\s*:)"
                 r"\s*|=", re.I)
UNIT = re.compile(r"\s+(?:(?:square|cubic) )?(?:units?|inches|feet|cm|mm|meters?|miles?|degrees?|"
                  r"radians?|minutes?|hours?|seconds?|dollars?|calories|ways?|students?|years?(?: old)?|points?|"
                  r"boys?|girls?|representatives?|centimeters?|inches per second|gallons?(?: of [a-z]+ left)?|"
                  r"possible values of [a-z]|when expressed as a decimal)$", re.I)


def gsm_answer(reply):
    """Require a complete final statement, then apply P4 to that statement alone."""
    text = reply.replace("**", "").strip()
    match = GSM_END.search(text)
    closing = re.split(r"[.!]\s+|\n", text)[-1]
    if not match or AMBIGUOUS.search(closing) or re.search(r"\band\b.*\banswer\b", closing, re.I):
        return None
    if re.search(r"\b(?:and|plus|minus|times|over|divided|percent|wrong)\b", match[0], re.I):
        return None
    value = stream_answer([match[0]])
    return value if same_answer(value, match[1]) else None


# to_latex can accept a prefix. Limit it to complete spoken-number phrases.
WORDS = set(UNITS) | set(TENS) | set(SCALES) | set(ORD) | {
    "the", "a", "negative", "minus", "times", "square", "cube", "root", "of", "pi",
    "point", "over", "divided", "by",
}
TEENS = {word + "th": n for word, n in UNITS.items() if 13 <= n <= 19}


def spoken(phrase):
    words = phrase.lower().replace("-", " ").split()
    if not words or words[-1] in {"over", "by", "minus", "times", "point", "of"}:
        return None
    if len(words) >= 2 and words[-2:] == ["one", "hundredths"]:
        words.pop(-2)
        phrase = " ".join(words)
    if any(x in UNITS and y in UNITS for x, y in zip(words, words[1:])) and "point" not in words:
        return None
    denominator = TEENS.get(words[-1].removesuffix("s"))
    if denominator:
        phrase = " ".join(words[:-1]) + f" over {denominator}"
        words = phrase.split()
    if all(w in WORDS or w.isdigit() for w in words):
        return to_latex(phrase)


def math_answer(reply):
    """Extract one complete expression. Never search alternatives against gold."""
    text = reply.strip().replace("**", "").removesuffix(".").removesuffix("!").strip()
    if text.endswith("."):
        return None
    lines = re.split(r"[.!]\s+|\n+", text)
    line = lines[-1].strip()
    if len(lines) > 1 and re.fullmatch(NUMBER, line) and re.fullmatch(NUMBER, lines[-2].strip()):
        return None
    if not line or AMBIGUOUS.search(line) or re.search(r"\b(?:possible answer|one solution|option)\b", line, re.I):
        return None
    line = re.sub(r"\\[\[\]()]|\$", "", line).strip()
    if re.search(r"(?:=|\bis\b).*\band\b.*(?:=|\bis\b)", line, re.I):
        return None
    part = CUE.split(line)[-1].strip()
    part = re.sub(r"^(?:currently|exactly|found to be)\s+", "", part, flags=re.I)
    part = re.sub(r", (?:that's|which is) the answer$", "", part, flags=re.I)
    # A single quantity in a declarative closing sentence, e.g. "She has 7 coins."
    quantity = re.fullmatch(r"(?:.*?, )?(?:[A-Za-z]+ ){1,5}(?:has|answered|owns|needs) "
                            rf"({NUMBER}|[a-z]+) (?:[a-z-]+)(?: correctly)?", line)
    if quantity:
        part = quantity[1]
    base = re.fullmatch(r"(\d+) in base (\d+)", part)
    if base:
        return f"{base[1]}_{{{base[2]}}}"
    trig = re.fullmatch(r"(sine|cosine|tangent|cotangent) of ([a-z])", part)
    if trig:
        return "\\" + trig[1][:3] + " " + trig[2]
    direction = re.search(r"\b(?:faces|facing) (north|south|east|west)$", line, re.I)
    if direction:
        part = direction[1]
    part = re.sub(r"\bsqrt\((\d+)\)", r"\\sqrt{\1}", part).replace("∞", r"\infty")
    if part.count("(") + part.count("[") != part.count(")") + part.count("]"):
        return None
    if part.count("{") != part.count("}") or re.search(r"\band\b", part, re.I):
        return None
    part = UNIT.sub("", part).strip()
    if not part or len(part) > 160 or part[-1] in "+-*/^=,:":
        return None
    if re.search(r"\b(?:possible|probably|approximately)\b", part, re.I):
        return None
    if re.fullmatch(NUMBER, part):
        return part.replace(",", "")
    if "," in part and not (part.startswith(("(", "[")) and part.endswith((")", "]"))):
        return None
    if re.fullmatch(r"[a-zA-Z0-9 -]+", part) and re.search("[a-zA-Z]", part):
        value = spoken(part)
        if value:
            return value
        part = part.replace(" minus ", "-").replace(" plus ", "+")
        if re.fullmatch("[A-Za-z]{2,}", part):
            return r"\text{" + part + "}"
    if re.search(r"(?<![\\a-zA-Z])[a-zA-Z]{2,}|\d\s+\d|[?!:]", part):
        return None
    return part.replace("−", "-")


def score_reply(reply, gold, task, *, boxed=False):
    if boxed:
        from analysis.exp02.p3_retention import last_boxed
        return bool(math_ok(last_boxed(reply), gold))
    if not reply.strip() or "<think>" in reply or reply.strip().endswith("..."):
        return False
    if task == "gsm8k":
        return same_answer(gsm_answer(reply), str(gold))
    if task not in ("math", "math500", "math_train"):
        raise ValueError(f"Unknown B task {task}")
    answer = math_answer(reply)
    # Anchor math_verify to the whole expression even on math_ok's first parse.
    return bool(answer and math_ok(f"${answer}$", str(gold)))


def correct(row, tok, *, boxed=False):
    from analysis.exp02.retention_r1_judge import final_reply
    spec = row["spec"]
    task = spec["set"] if spec.get("set") in ("math_train", "math500") else spec.get("task")
    return score_reply(final_reply(row, tok), spec["gold"], task, boxed=boxed)
