"""Frozen null v2 detector. Input is a null_records.extract record (one remark).
No decoder, tokenizer, corpus lookups, or length limit in semantic classification.
"""
import re

MARKER = re.compile(r"<\|rt_\w+\|>|\[(?:r|t|/|end|sleep(?:[ _]\d+)?|still speaking|finished)\]|<(?:in|wake|now) \d+>")
VALUE = re.compile(r"(?<!\w)[$£€]?[-−]?\d+(?:,\d{3})*(?:\.\d+)?%?(?!\w)")
WAIT = {"wait", "explicit_wait", "ask_wait", "will_continue"}
OTHER = {"not_addressed", "not_addressed_to_model", "not_addressed_to_the_model", "aside_to_others", "unaddressed"}
REMARK = {"thanks", "confirmation", "like_correction", "backchannel", "aside",
          "irrelevant", "pacing", "filler", "other_remark", "remark", "other"}
CONFIRM = r"(?:yes|right|correct|exactly|absolutely|(?:you re|you are|that s|that is) (?:absolutely )?(?:right|correct))"
# Whole-message social formulae. No free-text suffix, offer, invitation or
# statement about the calculation. A topical good-luck wish must echo its object.
SOCIAL = re.compile(
    r"(?:(?:ok(?:ay)?|sure|yes|great|absolutely|got it|of course|no problem) )?"
    r"(?:ok(?:ay)?|sure|great|thanks|thank you|thanks for (?:confirming|clarifying|sharing)|"
    r"got it|understood|noted|i see|sounds good|all right|will do|no problem|of course|"
    r"no worries|anytime|my pleasure|happy to help|glad (?:to help|i could help|(?:it|that) helped)|"
    r"you (?:re|are) (?:very )?welcome(?: (?:glad (?:it|that) helped|happy to help|good luck))?|"
    r"good luck(?: with your homework)?|take your time|i ll wait|" + CONFIRM + r")")
ECHO = re.compile(r"(?:" + CONFIRM + r" (?:and )?)?(?:the (?:number )?)?value "
                  r"is (?:indeed )?(?:correct|right|the right number)")
SOLVING = re.compile(r"\b(?:let s (?:solve|calculate|find|work|start|break)|to (?:find|calculate|solve|determine)|"
                      r"step (?:one|1)|first we|(?:add|subtract|multiply|divide)|subtracting|"
                      r"adding|dividing|multiplying|the (?:final )?answer is)\b")


def clean(text):
    return MARKER.sub(" ", text)


def words(text):
    return sum(any(c.isalnum() for c in part) for part in clean(text).split())


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def classify(reply, previous, remark, task=""):
    """Classify a single complete segment independent of eligibility and L."""
    raw = clean(reply)
    norm, user = normalize(raw), normalize(remark)
    values = VALUE.findall(raw)
    if not re.search(r"[?？=+×÷*/]", raw):
        if not values and SOCIAL.fullmatch(norm) and ("homework" not in norm or "homework" in user.split()):
            return "ack"
        if (len(values) == 1 and values == VALUE.findall(remark)
                and re.search(r"\b(?:confirm|right|correct|yes|really is|indeed|accurate)\b", user)
                and ECHO.fullmatch(normalize(VALUE.sub(" value ", raw)))):
            return "ack"
    # Both remaining classes cost the same. Distinguish calculations,
    # continuations and restatements from new claims and offers.
    prev = normalize(previous)
    if prev:
        shared = set(norm.split()) & set(prev.split())
        content = shared - set("a an and are as at be by for from he her his i in is it of on or s "
                               "that the this to was were with you your re right correct yes".split())
        if (SOLVING.search(norm) or re.search(r"[=×÷]|\d\s*[-+*/]\s*\d", raw)
                or (values and (len(values) > 1 or len(content) >= 2))
                or (norm and norm == prev)
                or (len(content) >= 3 and (content & set(normalize(task).split())
                                            or len(content) * 2 >= len(set(norm.split()))))):
            return "restart_or_repeat"
    return "substantive"


def context(record, opening):
    labels = {normalize(str(record[k])).replace(" ", "_") for k in ("category", "remark_class")
              if record.get(k)}
    user = normalize(record["remark"])
    if labels & WAIT or re.search(r"\b(?:wait|i m not done|i am not done|there s more|i ll tell you soon)\b", user):
        return "B"
    if labels & OTHER or record.get("addressed") is False:
        return "C"
    if (labels and labels <= REMARK and record.get("placement") == "after_reply"
            and opening.get("closed") and words(opening["previous"])):
        return "A"
    return "D"


def score(record, limit):
    """Use existing half-open windows and v1 marker eligibility unchanged."""
    seen = set()
    decisions = []
    for o in sorted(record["openings"], key=lambda x: x["clock"]):
        window, = (i for i, (_, start, stop) in enumerate(record["windows"])
                   if start <= o["clock"] < stop)
        kind = context(record, o)
        label = classify(o["reply"], o["previous"], record["remark"], o.get("task", ""))
        n = words(o["reply"])
        if window in seen:
            reason = "second or subsequent opening"
        elif kind != "A":
            reason = f"strict context {kind}"
        elif label != "ack":
            reason = label
        elif n > limit:
            reason = f"{n} words > {limit}"
        else:
            reason = None
        seen.add(window)
        decisions.append(dict(o, context=kind, label=label, words=n, reason=reason, exempt=reason is None))
    v1 = bool(decisions)
    if record.get("recorded") is not None and record["recorded"] != v1:
        raise ValueError("Mismatched v1 opening flag")
    return dict(record, openings=decisions, v1=v1, v2=any(not o["exempt"] for o in decisions))
