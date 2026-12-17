#!/usr/bin/env python3
"""Compare the two isolated CPU checks for the release folder."""

import argparse
import json
import math
from pathlib import Path


LOGIT_ATOL = 1e-3


def compare(left, right):
    models = (left, right)
    if any(model["rope_theta"] != 1_000_000 for model in models):
        raise ValueError("Both runs must use rope_theta=1000000")
    for field in ("special_token_ids_sha256", "added_token_ids_sha256", "prompt_ids", "top5_ids"):
        if left[field] != right[field]:
            raise ValueError(f"Runs differ in {field}")
    if any(len(model["top5_ids"]) != 5 or len(model["top5_logits"]) != 5 for model in models):
        raise ValueError("Expected five next-token IDs and logits from each run")

    pairs = list(zip(left["top5_logits"], right["top5_logits"]))
    if any(not math.isfinite(a) or not math.isfinite(b) for a, b in pairs):
        raise ValueError("The runs produced non-finite logits")
    max_diff = max(abs(a - b) for a, b in pairs)
    if max_diff > LOGIT_ATOL:
        raise ValueError(f"Maximum absolute logit difference {max_diff:.9g} exceeds {LOGIT_ATOL:g}")
    return max_diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tf457", type=Path)
    parser.add_argument("tf519", type=Path)
    args = parser.parse_args()
    try:
        left, right = (json.loads(path.read_text(encoding="utf-8")) for path in (args.tf457, args.tf519))
        max_diff = compare(left, right)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps({"max_abs_logit_diff": max_diff, "logit_atol": LOGIT_ATOL}))


if __name__ == "__main__":
    main()
