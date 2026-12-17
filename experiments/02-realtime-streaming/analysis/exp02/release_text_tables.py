"""Render the public release tables using counts in provenance.json."""

import argparse
import json
from pathlib import Path


COUNT_FIELDS = ("distinct_rows", "mix_rows", "eval_specs")
DATASET_ORDER = ("B3", "BT", "N1d160", "Guard")


def cell(values, *, code=False):
    if isinstance(values, str):
        values = [values]
    return "<br>".join(f"`{value}`" if code else value for value in values).replace("|", "&#124;") or "—"


def dataset_table(result, dataset):
    data = result["datasets"][dataset]
    lines = ["| Origin | Side | Wording family | Source file | Evidence | Distinct rows | Mix rows | Eval specs |",
             "|---|---|---|---|---|---:|---:|---:|"]

    def row(origin, side, family, source, evidence, counts):
        numbers = " | ".join(f"{counts[key]:,}" if key in counts else "—" for key in COUNT_FIELDS)
        lines.append(f"| {origin} | {side.replace('_', ' ')} | {family} | {cell(source, code=True)} | "
                     f"{cell(evidence)} | {numbers} |")

    for item in data["final"]:
        if item["side"] != "all" and any(item[key] for key in COUNT_FIELDS):
            row(item["origin"], item["side"], "All families", [], [], item)
    for item in data["release_families"]:
        row(item["origin"], item["side"], f"{item['label']} (`{item['family']}`)",
            item["source_file"], item["evidence"], item)
    for item in data["ambiguous_generic_forms"]:
        row("Ambiguous generic form", item["side"], "Eligible sources",
            item["candidate_sources"], f"Earliest source credited: `{item['credited_source']}`", item)
    ambiguous_sides = ", ".join(sorted({item["side"] for item in data["ambiguous_generic_forms"]})) or "user"
    row("Ambiguous generic form", ambiguous_sides, "Union", [], "Deduplicated across candidate sets",
        data["ambiguous_generic_form_union"])
    for site in result["insertion_sites"]:
        if "release_cleanup" in site:
            cleanup = site["release_cleanup"]
            row("Rule-based cleanup (lower bound)", site["side"], f"{cleanup['label']} (`{cleanup['id']}`)",
                site["site"], site["evidence"], site["counts"][dataset] or {})
    for item in data["final"]:
        if item["side"] == "all":
            row("Union", item["side"], item["origin"], [], [], item)
    return lines


def render_release_tables(result):
    lines = [
        "# Experiment 02 release text provenance", "",
        "Training counts use distinct frozen rows and their mix multiplicities. Evaluation counts "
        "deduplicate the released specs, contexts and windows. Families, sides and origins can overlap. "
        "Union rows deduplicate training rows and evaluation specs.", "",
        "A wording source must be readable by the row's builder and available before that stage's build. "
        "An assignment in a receipt takes priority. Shared forms with several eligible sources go to the "
        "earliest source and also appear under ambiguous generic forms.", "",
        "Assistant counts use spoken cross-entropy target spans. Thinking counts include retained model "
        "context. Cleanup counts are lower bounds from matched cleanup receipts and token comparisons. "
        "Cleanup operations can overlap. A dash in a count column indicates missing evidence.", "",
    ]
    for dataset in DATASET_ORDER:
        lines.extend([f"## {dataset}", "", *dataset_table(result, dataset), ""])
    return "\n".join(lines)


def write_release_tables(provenance, output):
    result = json.loads(provenance.read_text(encoding="utf-8"))
    output.write_text(render_release_tables(result), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provenance", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_release_tables(args.provenance, args.output)


if __name__ == "__main__":
    main()
