"""Acknowledgement classifier v2 for replies to a correction ("Acknowledgement
detector validation").

v1 (selfdistill.ACK_RE, used by the R6e build): hand validation on 73 stratified replies gave precision 42/42 and
recall 42/48 for explicit acknowledgements. Misses: "The user changes ... from 20 to 21", "Let me fix that",
"with the new information". v2 adds those as explicit and separates implicit acknowledgements (the reply signals a
redo with the new value without naming the correction: "Let's rework the problem with 26 letters") from silent
replies (the new value used without comment). Fresh validation sample (53 replies, read by hand): explicit precision and
recall 33/33, implicit 7/8 recall with no false positive (the miss, "update the problem with", is now included).
"""

import re

from smodel.selfdistill import ACK_RE

EXPLICIT_RE = re.compile(ACK_RE.pattern + r"|changes? (?:the )?[\w'-]+(?: [\w'-]+){0,3} from \d|changed to|\bfix(?:ed)?\b|"
                         r"new information|great catch|withdrawn", re.I)
IMPLICIT_RE = re.compile(r"\b(?:re-?work|redo|re-?calculat\w*|re-?evaluat\w*|re-?solv\w*|recomput\w*|adjust the problem|"
                         r"go through the same steps|solve (?:it |this |the problem )?again|update the problem)\b", re.I)


def classify(reply: str, head: int = 400) -> str:
    """'explicit' / 'implicit' / 'silent' from the reply's opening (head characters; Haiku's acknowledgement and the
    base model's redo phrase both open the reply)."""
    h = reply[:head]
    if EXPLICIT_RE.search(h):
        return "explicit"
    if IMPLICIT_RE.search(h):
        return "implicit"
    return "silent"


def _num(v):  # the value as a whole number: not inside a longer number or a decimal, but may end a sentence ("now 42.")
    return re.compile(rf"(?<![\d.]){re.escape(str(v))}(?!\.?\d)")


def value_bound(reply: str, n_old, n_new, head: int = 400) -> bool:
    """R6i target filter: the explicit acknowledgement line (the line holding the first EXPLICIT_RE match in the
    opening) names the new value, and after that line the first occurrence of the old or the new value is the new one
    (the restatement / computation uses the corrected value). Value-free templates ("You're correct.") and replies that
    acknowledge and then restate the old problem fail."""
    m = EXPLICIT_RE.search(reply[:head])
    if not m:
        return False
    start = reply.rfind("\n", 0, m.start()) + 1
    end = reply.find("\n", m.end())
    end = len(reply) if end < 0 else end
    if not _num(n_new).search(reply[start:end]):
        return False
    rest = reply[end:]
    a, b = _num(n_new).search(rest), _num(n_old).search(rest)
    return a is not None and (b is None or a.start() < b.start())


def ack_kind(reply: str, n_new, head: int = 10 ** 9) -> str | None:
    """For explicit acknowledgements: 'value-naming' if the acknowledgement line names the new value, else
    'value-free'; None if not explicit."""
    m = EXPLICIT_RE.search(reply[:head])
    if not m:
        return None
    start = reply.rfind("\n", 0, m.start()) + 1
    end = reply.find("\n", m.end())
    return "value-naming" if _num(n_new).search(reply[start:(len(reply) if end < 0 else end)]) else "value-free"


def ack_opener(reply: str, words: int = 4, head: int = 10 ** 9) -> str | None:
    """Phrasing of an explicit acknowledgement: the first `words` words of its line (lowercase, Markdown and punctuation
    dropped, digits as 0); None if not explicit. Used for the diversity of acknowledgement phrasing."""
    m = EXPLICIT_RE.search(reply[:head])
    if not m:
        return None
    start = reply.rfind("\n", 0, m.start()) + 1
    end = reply.find("\n", m.end())
    w = re.findall(r"[a-z']+|\d+", reply[start:(len(reply) if end < 0 else end)].lower())
    return " ".join("0" if t.isdigit() else t for t in w[:words])
