"""Math prompts and score extraction for the released evaluation protocol."""

import random
import re

from ..wrap import FMT_GSM8K, FMT_MATH

_NUMBER = r"[-+]?\d+(?:\.\d+)?"


def math_prompt(question: str, think_mode: str, *, gsm8k: bool) -> str:
    reasoning = "Think step by step.\n\n" if think_mode == "think" else ""
    return f"Problem: {question}\n\n{reasoning}" + (FMT_GSM8K if gsm8k else FMT_MATH)


def sample_rows(splits, n: int, seed: int, *, train: bool = False) -> list[dict]:
    split = "train" if train else next(
        (name for name in ("test", "validation", "dev", "train") if name in splits), next(iter(splits))
    )
    rows = splits[split]
    indices = range(len(rows))
    if 0 < n < len(rows):
        indices = random.Random(seed).sample(indices, n)
    return [rows[i] for i in indices]


def gsm8k_gold(answer: str) -> str:
    answer = (answer or "").replace(",", "")
    marker = re.search(r"####\s*(" + _NUMBER + ")", answer)
    if marker:
        return marker[1]
    matches = re.findall(_NUMBER, answer)
    return matches[-1] if matches else ""


def scoring_payload(text: str, *, numeric: bool) -> str | None:
    """Preserve the released scorer's search for the brace after a box opener."""
    text = text or ""
    payloads = []
    for opener in re.finditer(r"\\boxed\s*\{", text, re.I):
        start = text.find("{", opener.end())
        if start < 0:
            continue
        depth = 1
        for end in range(start + 1, len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if depth == 0:
                value = text[start + 1:end].strip()
                if value and value.lower() not in {"<value>", "value", "<answer>", "answer", "..."} \
                        and "<value>" not in value.lower():
                    payloads.append(value)
                break
    if not payloads:
        return None
    value = payloads[-1]
    if numeric:
        value = value.replace(",", "").strip()
        if not re.fullmatch(_NUMBER, value):
            return None
    return value


def verify_answer(text: str, gold: str) -> tuple[bool, str | None]:
    from math_verify import parse, verify

    parsed = parse("\n".join((text or "").splitlines()[-12:]) or (text or ""))
    expected = parse(gold or "")
    best = next((item for item in reversed(parsed) if not isinstance(item, str)), parsed[-1] if parsed else None)
    matched = best is not None and bool(expected) and bool(verify(expected, parsed))
    return matched, str(best) if best is not None else None
