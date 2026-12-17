"""Rebuild the two Build 3 repair drop lists from the run3 stage outputs.

Run with `python -m analysis.exp02.build3_drops RUN_DIR NEW_OUTPUT_DIR`.
Both output files can be passed to build3_build via --fix-drop.
"""

import argparse
import json
from pathlib import Path

from analysis.exp02.build3_gold import read_rows


READ_VERDICTS = (
    "direct_read_cont50/read_verdicts.jsonl",
    "direct_read_cont_rest/read_verdicts.jsonl",
    "direct_read_harvest/read_verdicts.jsonl",
    "direct_read_harvest_rest/read_verdicts.jsonl",
)
POST_READ_DROPS = "post_read_drops.jsonl"
REPAIR_DROPS = "repair_drops.jsonl"


def index_rows(rows, key):
    indexed = {}
    for row in rows:
        rid = row[key]
        if rid in indexed:
            raise ValueError(f"duplicate {key} {rid}")
        indexed[rid] = row
    return indexed


def drop_row(row_id, origin, why, **details):
    if origin not in ("bank", "partner"):
        raise ValueError(f"{row_id}: invalid drop origin {origin!r}")
    return dict(row_id=row_id, origin=origin, why=why, **details, drop="repair")


def post_read_drops(read_verdicts, extraction_failures):
    reads = index_rows((row for path in read_verdicts for row in read_rows(path)), "id")
    drops = []
    for rid, row in reads.items():
        if row["verdict"] == "REJECT":
            drops.append(drop_row(rid, row["part"], "read_reject"))
        elif row["verdict"] != "ACCEPT":
            raise ValueError(f"{rid}: unexpected read verdict {row['verdict']!r}")

    for row in json.loads(extraction_failures.read_text(encoding="utf-8")):
        rid = row["id"]
        if row["verdict"] not in ("wrong", "missing") or rid not in reads:
            raise ValueError(f"{rid}: expected a wrong or missing extraction for a post-repair read row")
        # repair_bad.json lists row IDs and verdicts. The merged reads supply bank/partner.
        drops.append(drop_row(rid, reads[rid]["part"], "extract_gold"))
    return sorted(drops, key=lambda row: row["row_id"])


def repair_drops(repair_plan, repair_failures, retry_plan, retry_accepted):
    gold = [
        drop_row(row["id"], row["part"], row["reason"])
        for row in read_rows(repair_plan) if row["reason"].startswith("gold_drop_")
    ]
    failed = [
        drop_row(row["id"], row["part"], "repair_failed", last_reason=row["last_reason"])
        for row in read_rows(repair_failures)
    ]

    # Stage a retries rows without a usable take-up head. Stage b was the retry
    # plan for failed continuations, whose drops are recorded above.
    planned = index_rows((spec["fix"] for spec in read_rows(retry_plan)), "row_id")
    accepted = index_rows((dump["spec"]["fix"] for dump in read_rows(retry_accepted)), "row_id")
    for rid, fix in accepted.items():
        if rid not in planned or planned[rid]["origin"] != fix["origin"]:
            raise ValueError(f"{rid}: harvested accept has no matching stage-a plan row and origin")
    retry = [
        drop_row(rid, fix["origin"], "retry_failed")
        for rid, fix in planned.items() if rid not in accepted
    ]
    return [row for group in (gold, failed, retry) for row in sorted(group, key=lambda row: row["row_id"])]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="directory used for the default input paths")
    parser.add_argument("output_dir", type=Path, help="new directory under an existing parent")
    parser.add_argument("--read-verdicts", nargs="+", type=Path,
                        help="merged read verdict JSONLs (default: the four run3 post-repair read batches)")
    parser.add_argument("--extraction-failures", type=Path, help="default: gold_post/repair_bad.json")
    parser.add_argument("--repair-plan", type=Path, help="default: repair_gold/plan.jsonl")
    parser.add_argument("--repair-failures", type=Path, help="default: repair_gold/still_failing.jsonl")
    parser.add_argument("--retry-plan", type=Path, help="default: rgfa/partners.jsonl")
    parser.add_argument("--retry-accepted", type=Path, help="default: rgfa_harvest2/accepted.jsonl")
    args = parser.parse_args(argv)
    run = args.run_dir

    try:
        post = post_read_drops(
            args.read_verdicts or [run / path for path in READ_VERDICTS],
            args.extraction_failures or run / "gold_post/repair_bad.json",
        )
        repair = repair_drops(
            args.repair_plan or run / "repair_gold/plan.jsonl",
            args.repair_failures or run / "repair_gold/still_failing.jsonl",
            args.retry_plan or run / "rgfa/partners.jsonl",
            args.retry_accepted or run / "rgfa_harvest2/accepted.jsonl",
        )
        index_rows(post + repair, "row_id")

        args.output_dir.mkdir()
        outputs = {POST_READ_DROPS: post, REPAIR_DROPS: repair}
        for name, rows in outputs.items():
            with (args.output_dir / name).open("x", encoding="utf-8", newline="\n") as out:
                for row in rows:
                    out.write(json.dumps(row) + "\n")
    except (OSError, KeyError, ValueError) as err:
        parser.error(str(err))
    print(json.dumps({name: len(rows) for name, rows in outputs.items()}))


if __name__ == "__main__":
    main()
