"""Answer extraction and checking for layout E outputs.

Answers are read from the LAST answer statement: the last occurrence of "answer is **X**" / "\\boxed{X}" /
"Final answer: X". A scorer that reads the first final-answer mention can pick up a line about the answer format
("the final answer must be a single integer, and 20 is an integer") written before a later correction changes the
answer.
"""

import re

PAT = re.compile(r"answer is[:\s]*\**\s*\$?\s*(-?[\d,]*\.?\d+)|\\boxed\{\s*\$?(-?[\d,]*\.?\d+)|"
                 r"Final answer:\s*\$?\s*(-?[\d,]*\.?\d+)", re.I)


FA = re.compile(r"(?:^|\n)[ \t#*✅]*(?:final answer\**[ \t]*:?|answer\**[ \t]*:)", re.I)  # line-opening marker
NUM = re.compile(r"-?[\d,]*\.?\d+")
BOLD_NUM = re.compile(r"\*\*[^*\d]*?(-?[\d,]*\.?\d+)")


def _num(g: str) -> float | None:
    try:
        return float(g.replace(",", ""))
    except ValueError:
        return None


def last_answer(text: str) -> float | None:
    """Number of the last answer statement. A "Final answer" (or "Answer:") marker after the last PAT match whose payload PAT cannot
    read (base-style endings under the bare prompt: "### ✅ Final Answer:\nAngie is **8 years old**.", "Final Answer:
    **$130**") is read from its first content line: the first bold number, else the first number of a short line
    (<= 40 characters; a prose sentence is not read). The marker must open a line (so "The final answer must be a
    single integer, and 20 is ..." is not read); a payload with LaTeX commands is left to PAT. Texts without such a
    marker score as before."""
    text = text or ""
    ms = list(PAT.finditer(text))
    fa = list(FA.finditer(text))
    if fa and (not ms or fa[-1].start() > ms[-1].start()):
        rest = text[fa[-1].end():].lstrip(" :\t")  # keep "**": the bold payload
        line = next((x for x in rest.split("\n") if x.strip(" $*")), "")
        m = None if "\\" in line else (BOLD_NUM.search(line) or (NUM.search(line) if len(line) <= 40 else None))
        if m:
            return _num(m.group(1) if m.re is BOLD_NUM else m.group(0))
    if not ms:
        return None
    return _num(next(x for x in ms[-1].groups() if x))


PAT_STR = re.compile(r"answer is[:\s]*\*\*(.+?)\*\*|Final answer:\s*(.+)", re.I)


def boxed_payload(text: str) -> str | None:
    """Last non-placeholder \\boxed{...} payload (balanced braces)."""
    out = []
    for m in re.finditer(r"\\boxed\s*\{", text or ""):
        k, d, s = m.end(), 1, m.end()
        while k < len(text) and d > 0:
            d += (text[k] == "{") - (text[k] == "}")
            k += 1
        if d == 0:
            p = text[s: k - 1].strip()
            if p and "<value>" not in p.lower() and p.lower() != "value":
                out.append(p)
    return out[-1] if out else None


def last_payload(text: str) -> str | None:
    """Last answer payload as a string (MATH500): "answer is **X**", "\\boxed{X}" or "Final answer: X", whichever
    comes last."""
    text = text or ""
    best, pos = None, -1
    for m in PAT_STR.finditer(text):
        best, pos = next(x for x in m.groups() if x), m.start()
    bi = text.rfind("\\boxed")
    if bi > pos:
        b = boxed_payload(text)
        if b is not None:
            best = b
    return best.strip() if best else None


def math_ok(payload: str | None, gold: str) -> bool:
    """MATH500: math_verify of a final-answer payload against the gold. Parsing the gold without math delimiters
    turns expression golds ("6r^2-4r-24", "1+2i") into a fragment and rejects correct answers; here the gold is
    parsed as $gold$ and the payload as given, as $payload$ and as \\boxed{payload}."""
    if payload is None:
        return False
    from math_verify import parse, verify
    payload = re.sub(r"√\s*(\d+|[a-zA-Z])", r"\\sqrt{\1}", payload).replace("π", "\\pi ")  # unicode math
    g = parse("$" + str(gold) + "$")
    return any(verify(g, parse(q)) for q in (payload, "$" + payload + "$", "\\boxed{" + payload + "}"))


def eq(v, gold) -> bool:
    try:
        return v is not None and abs(v - float(str(gold).replace(",", ""))) < 1e-6
    except ValueError:
        return False
