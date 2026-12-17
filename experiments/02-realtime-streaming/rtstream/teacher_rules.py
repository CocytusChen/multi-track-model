"""Opt-in cues and reply checks for P3v3 regeneration."""

import os
import re


EARLY_STUB_CUE = ("(Give only an acknowledgement of at most 15 words. You may restate the topic in the user's own "
                  "words. Do not give any part of the answer or deliverable, use any number you have not heard, "
                  "start a list, or commit to a format.)")
CANT_TELL_CUE = ("(If a number or quantity you need is unclear in what you heard, ask one short question to "
                 "confirm it and do not answer.)")


def early_stub_enabled():
    return os.environ.get("RT_EARLY_STUB") == "1"


def cant_tell_enabled():
    return os.environ.get("RT_CANT_TELL") == "1"


def garble1(spec):
    return cant_tell_enabled() and (spec.get("asr_noise") or {}).get("policy") == "garble1"


_CONFIRM = re.compile(
    r"\b(?:did (?:you|I) (?:say|hear|mean|get)|do you mean|was (?:it|that)|is (?:it|that)|"
    r"what (?:number|quantity|amount|value)\b|"
    r"(?:what|how (?:many|much))\b[^?]*\b(?:did you say|was that)\b|"
    r"(?:can|could|would) you (?:please )?(?:repeat|confirm|clarify|say (?:that|it) again)|"
    r"can I (?:check|confirm|clarify)|(?:please|just to) (?:confirm|clarify|double.check))\b", re.I)
_QUANTITY = re.compile(
    r"\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirt\w*|fourt\w*|fift\w*|sixt\w*|sevent\w*|eight\w*|ninet\w*|twenty|"
    r"thirty|forty|hundred|thousand|million|billion|half|quarters?|double|twice|"
    r"number|quantity|amount|value|digit|percent|dollars?|cents?)\b", re.I)
_OPEN_CONFIRM = re.compile(r"\b(?:was (?:it|that)|is (?:it|that))\b", re.I)
_WORDS = re.compile(r"[^\W_]+")
_OR = re.compile(r"\bor\b", re.I)
_STOP = frozenset("a an and are as at be by did for had has have he her his how i in is it its me of on or she "
                  "so that the their them there they this to was we were what when where which who will with you "
                  "your".split())


def _garbled_words(spec):
    # B4's realized span uses source-text character offsets plus the two spellings.
    span = (spec.get("asr_noise") or {}).get("garbled_span") or {}
    text = spec.get("text", "")
    start, end = span.get("start"), span.get("end")
    if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
        near = _WORDS.findall(text[:start])[-2:] + _WORDS.findall(text[end:])[:2]
        original = text[start:end]
    else:
        near, original = [], ""
    words = near + _WORDS.findall(" ".join((original, span.get("original", ""), span.get("garbled", ""))))
    return {word.lower() for word in words} - _STOP


def clarification(reply, spec=None):
    """Detect a short clarification without an answer, with grounding for garble1."""
    from smodel.rl.episodes import stream_answer

    if "?" not in reply or len(reply.split()) > 30 or stream_answer([reply]) is not None:
        return False
    # A statement on either side of the question may contain its own punctuation. Ground the question itself.
    grounded = _garbled_words(spec) if spec is not None else set()
    for question in re.findall(r"(?:[^.!?\n]|(?<=\d)\.(?=\d))*\?", reply):
        match = _CONFIRM.search(question)
        choices = _OR.split(question, maxsplit=1)
        quantity = bool(match and _QUANTITY.search(question)) or (
            len(choices) == 2 and all(_QUANTITY.search(s) for s in choices))
        if spec is None:
            if quantity or (match and not _OPEN_CONFIRM.fullmatch(match[0])):
                return True
        elif quantity or (grounded & set(_WORDS.findall(question.lower()))):
            return True
    return False
