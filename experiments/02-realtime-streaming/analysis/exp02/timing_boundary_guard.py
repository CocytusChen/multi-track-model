"""Text overlap checks for retaining the thought context of an unchanged reply."""

import re
from decimal import Decimal

from analysis.exp02.opening_cuts import STOP

STOP_WORDS = STOP | frozenset("""
a an the and or but if as at by for of in on to per up out over off across through under between
i me my mine we us our you your yours he him his she her it its is am are was were be has had do did
can may might must not no yes so very too only any all some each other how when where who whom why
these those such after before while during because until both either neither via
""".split())
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
NUMBER = re.compile(r"(?<!\d)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
ENTITY_JOINERS = {"and", "of", "the", "de", "del", "da", "van", "von"}
NAME_WITH_INITIALS = re.compile(r"\s*[^\W\d_]+,?\s+(?:[A-Z]\.){2,}")
DANGLING_COPULA = re.compile(r"\b(?:is|are|was|were)\s*$", re.IGNORECASE)


def content_trigrams(words):
    content = [word.group().casefold() for word in words if word.group().casefold() not in STOP_WORDS]
    return set(zip(content, content[1:], content[2:]))


def entity_spans(text, words):
    """Approximate entities with capitalised runs, qualified by adjacent title words."""
    for i, word in enumerate(words):
        name = word.group()
        if name.isupper() and len(name) > 1 and name.casefold() not in STOP_WORDS:
            yield (name.casefold(),), word.start()
        if not name[0].isupper() or name.casefold() in STOP_WORDS:
            continue
        parts = [name.casefold()]
        end = word.end()
        for following in words[i + 1:]:
            next_word = following.group()
            normalized = next_word.casefold()
            if not text[end:following.start()].isspace():
                break
            if not next_word[0].isupper() and normalized not in ENTITY_JOINERS:
                break
            parts.append(normalized)
            end = following.end()
            if next_word[0].isupper() and normalized not in STOP_WORDS:
                yield tuple(parts), word.start()


def numbers(text):
    return {Decimal(number.replace(",", "")) for number in NUMBER.findall(text)}


def continuation_reason(dropped, reply_head, *, known_numbers=()):
    """Return the matching signal, including a proper-name completion of a dangling copula."""
    thought_words = list(WORD.finditer(dropped))
    reply_words = list(WORD.finditer(reply_head))
    if content_trigrams(thought_words) & content_trigrams(reply_words):
        return "content_trigram"
    thought_entities = {words for words, _ in entity_spans(dropped, thought_words)}
    reply_entities = list(entity_spans(reply_head, reply_words))
    if thought_entities.intersection(words for words, _ in reply_entities):
        return "named_entity"
    if (numbers(dropped) & numbers(reply_head)).difference(known_numbers):
        return "number"
    # A reply can fill the open slot with a different name, as in "The capital
    # of the United States is" followed by "Washington, D.C.".
    if thought_entities and DANGLING_COPULA.search(dropped) and reply_words:
        first = reply_words[0]
        if first.group()[0].isupper() and (
            NAME_WITH_INITIALS.match(reply_head)
            or any(len(words) > 1 and start == first.start() for words, start in reply_entities)
        ):
            return "entity_completion"
    return None


def continuation_test(tok, *, reply_limit=20):
    def decode(tokens):
        return tok.decode(tokens, clean_up_tokenization_spaces=False)

    def test(dropped, reply, *, retained=()):
        known_numbers = set().union(*(numbers(decode(span)) for span in retained))
        return continuation_reason(decode(dropped), decode(reply[:reply_limit]), known_numbers=known_numbers)

    return test
