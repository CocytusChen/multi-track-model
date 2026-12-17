"""Trace the 15 December B3 reference adjudication into the pinned release."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path

from analysis.exp02.build3_gold import ill_posed, read_rows, same, value, vote_verdicts


RELEASE = "out-20261217T014352Z"
COHORTS = (
    ("vote disagreed with gold", "solve44_keys.json", "P", ("solverA.json", "solverB.json")),
    ("no vote consensus", "solve_nc_keys.json", "Q", ("solve_nc_A.json", "solve_nc_B.json")),
)
VERIFIED_STATUSES = {
    "wrong_gold": "wrong_gold_verified",
    "gold_ok": "gold_ok_model_wrong",
    "ill_posed": "ill_posed",
    "neither": "ambiguous",
}
OUTCOMES = ("dataset gold", "vote", "solver answer", "none")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def adjudicated_items(run3):
    audit = run3 / "gold_vote"
    statuses = read_json(audit / "item_status_adjudicated.json")
    disputes = read_json(audit / "adjudicated44.json")
    wide_items = {r["key"]: r for r in read_rows(audit / "vote/items.jsonl")}
    votes = vote_verdicts(audit)
    items = {}
    for cohort, key_file, prefix, answer_files in COHORTS:
        keys = read_json(audit / key_file)
        answers = [read_json(audit / name) for name in answer_files]
        labels = {f"{prefix}{i:02d}" for i in range(len(keys))}
        if len(set(keys)) != len(keys) or items.keys() & set(keys) or any(
            answer.keys() != labels for answer in answers
        ):
            raise ValueError(f"Solver key or label mismatch in {key_file}")
        if prefix == "P" and disputes.keys() != set(keys):
            raise ValueError("Dispute adjudication and solver key list differ")
        for i, key in enumerate(keys):
            gold = value(wide_items[key]["gold"])
            vote = votes[key]["unanimous"]
            status = statuses[key]
            if prefix == "P":
                if vote is None or same(vote, gold) or status != VERIFIED_STATUSES[disputes[key]["status"]]:
                    raise ValueError(f"Dispute adjudication mismatch for {key}")
            elif vote is not None:
                raise ValueError(f"Unexpected unanimous vote for {key}")

            if status == "gold_ok_model_wrong":
                outcome, reference = "dataset gold", gold
            elif status == "wrong_gold_verified":
                outcome, reference = "vote", vote
            elif status.startswith("solver_ref:"):
                outcome, reference = "solver answer", value(status.split(":", 1)[1])
                label = f"{prefix}{i:02d}"
                if prefix != "Q" or any(answer[label].strip() != str(reference) for answer in answers):
                    raise ValueError(f"Accepted solver reference does not match both answers for {key}")
            elif status in {"ill_posed", "ambiguous", "solvers_disagree"}:
                outcome, reference = "none", None
            else:
                raise ValueError(f"Unexpected adjudication for {key}: {status}")
            items[key] = dict(cohort=cohort, outcome=outcome, status=status, reference=reference)
    return items


def audit_actions(verdict, unanimous):
    """Compare the recorded audit with build3_gold.score's vote-only rule."""
    actual_reference = value(verdict["reference"])
    if verdict["verdict"].startswith("drop_"):
        actual, actual_reference = "drop", None
    else:
        actual = {"ok": "keep", "wrong": "repair", "missing": "repair"}[verdict["verdict"]]

    if unanimous is None or ill_posed(unanimous):
        vote_only, unanimous = "drop", None
    else:
        vote_only = "keep" if same(value(verdict["extracted"]), unanimous) else "repair"
    if actual != vote_only:
        effect = "routing changed"
    elif actual_reference != unanimous and not same(actual_reference, unanimous):
        effect = "reference changed"
    else:
        effect = "vote alone"
    return vote_only, actual, effect


def release_membership(order):
    """Index manifest identities and count every ordered slot, including copies."""
    distinct, copies = defaultdict(set), Counter()
    for entry in order:
        key = entry["kind"], entry["id"]
        distinct[key].add((entry["config"], entry["row"]))
        copies[key] += 1
    return distinct, copies


def content_outcome(audit_action, repair, drop, later, build_count, release_count):
    if drop and drop.startswith("gold_drop_"):
        if audit_action != "drop":
            raise ValueError("Reference drop does not match the recorded audit")
        return "dropped", "reference audit", drop
    if drop in {"repair_failed", "retry_failed"}:
        return "dropped", "failed repair", drop
    if drop:
        raise ValueError(f"Unknown repair drop reason: {drop}")
    if later:
        return "dropped", "post-repair review", later
    if not build_count:
        return "dropped", "final build", "absent from build mix"
    if not release_count:
        return "dropped", "release export", "absent from order manifest"
    if repair:
        return "repaired", repair, ""
    if audit_action != "keep":
        raise ValueError(f"Released content without a keep verdict or repair: {audit_action}")
    return "kept unchanged", "reference audit", ""


def build_counts(path, tracked):
    counts = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            for row in json.loads(line):
                key = row["kind"], row["id"]
                if key in tracked:
                    counts[key] += 1
    return counts


def audit_content(run3, items):
    audit = run3 / "gold_ref_v2"
    source = {r["key"]: r for r in read_rows(audit / "rows.jsonl")}
    saved = read_rows(audit / "verdicts.jsonl")
    adjudicated = read_rows(audit / "verdicts_adjudicated.jsonl")
    if saved != adjudicated:
        raise ValueError("The two archived reference verdict files differ")
    votes = vote_verdicts(audit)
    wrong_golds = read_json(audit / "wrong_golds.json")
    content, pilots = {}, []
    for verdict in adjudicated:
        row = source[verdict["key"]]
        rid, item_id = row["id"], row.get("vote_key")
        if item_id not in items:
            continue
        if rid != verdict["id"] or row["origin"] != verdict["origin"]:
            raise ValueError(f"Broken reference audit row link for {rid}")
        item = items[item_id]
        vote_action, action, effect = audit_actions(verdict, votes[item_id]["unanimous"])
        reference = value(verdict["reference"]) if action != "drop" else None
        if reference != item["reference"]:
            raise ValueError(f"Reference differs from adjudication for {rid}")
        gold = value(row["gold"])
        if reference is not None and not same(reference, gold):
            wrong = wrong_golds[item_id]
            if gold != value(wrong["spec_gold"]) or reference != value(wrong["unanimous"]):
                raise ValueError(f"Reference differs from the wrong-gold inventory for {rid}")

        record = dict(id=rid, item_id=item_id, part=row["part"], vote_action=vote_action,
                      audit_action=action, solver_effect=effect)
        if row["origin"] == "current":
            content[rid] = (record, gold, reference)
        else:
            pilots.append(record | {"stage": "repair pilot", "verdict": verdict["verdict"]})
    return content, pilots


def trace(run3, release):
    build = run3 / "build_cf"
    resume = run3 / "resume_cf"
    manifests = release / "manifests"
    export = read_json(manifests / "export_meta.json")
    if read_json(build / "report.json")["data_sha256"] != export["original_mix_sha256"]:
        raise ValueError("Confirm-fit build does not match the release's original mix pin")
    items = adjudicated_items(run3)
    content, pilots = audit_content(run3, items)
    plans = {r["id"]: r for r in read_rows(run3 / "repair_gold/plan.jsonl")}
    successful = {
        row["spec"]["id"]: stage
        for file, stage in (("repair_gold/repaired.jsonl", "continuation repair"),
                            ("rgfa_harvest2/accepted.jsonl", "full repair retry"))
        for row in read_rows(run3 / file)
        if row["spec"]["id"] in content
    }
    drops = {r["row_id"]: r["why"] for r in read_rows(run3 / "repair_drops.jsonl")}
    later = {r["row_id"]: r["why"] for r in read_rows(run3 / "post_read_drops.jsonl")}

    prompts = {}
    final_prompts = set()
    for directory in (run3 / "resume", run3 / "resume_gold", run3 / "resume_final", resume):
        for prompt in read_rows(directory / "prompts.jsonl"):
            parent = prompt["content_id"]
            if parent in content:
                rid = prompt["id"]
                if prompts.setdefault(rid, parent) != parent:
                    raise ValueError(f"Resume prompt changed parent for {rid}")
                if directory == resume:
                    final_prompts.add(rid)
    resume_accepted = {r["id"] for r in read_rows(resume / "rows.jsonl")}

    partner_plan = run3.parents[1] / "regen/plan/partners.jsonl"
    controls = defaultdict(list)
    for row in read_rows(partner_plan):
        if row["id"] in content:
            controls[row["partner"]["source_id"]].append(row["id"])
    content_kinds = {("streaming", rid) for rid in content}
    linked_kinds = {("branch", rid) for rid in prompts.keys() | controls.keys()}
    built = build_counts(build / "mix.jsonl.gz", content_kinds | linked_kinds)
    distinct, copies = release_membership(read_rows(manifests / "b3_final.order.jsonl"))
    if sum(copies.values()) != export["mix_rows"]:
        raise ValueError("Release manifest count differs from the export receipt")

    rows, changes = {}, []
    for rid, (record, gold, reference) in content.items():
        key = "streaming", rid
        repair = successful.get(rid)
        attempt = plans.get(rid, {}).get("cls")
        fate, stage, reason = content_outcome(record["audit_action"], repair, drops.get(rid), later.get(rid),
                                              built[key], copies[key])
        record.update(kind="audited content", fate=fate, stage=stage, reason=reason,
                      repair_attempt=attempt if attempt != "skip" else None, accepted_repair=repair)
        rows[key] = record
        if copies[key] and reference is not None and not same(reference, gold):
            changes.append(dict(id=rid, item_id=record["item_id"], reference=str(reference),
                                dataset_gold=str(gold), reference_source=items[record["item_id"]]["outcome"],
                                mix_rows=copies[key]))

    for rid, parent in prompts.items():
        key = "branch", rid
        root = rows["streaming", parent]
        if copies[key]:
            fate, stage, reason = "kept unchanged", "confirm-fit resume acceptance", ""
        elif built[key]:
            fate, stage, reason = "dropped", "release export", "absent from order manifest"
        elif rid not in final_prompts and root["fate"] == "dropped":
            fate, stage, reason = "dropped", root["stage"], "parent dropped before final resume prompts"
        elif rid not in final_prompts:
            fate, stage, reason = "dropped", "final resume prompt selection", "no final prompt"
        elif rid not in resume_accepted:
            fate, stage, reason = "dropped", "confirm-fit resume acceptance", "generation failed acceptance"
        else:
            fate, stage, reason = "dropped", "final build", "absent from build mix"
        rows[key] = dict(id=rid, kind="resume", part="resume", parent_ids=[parent],
                         item_ids=[root["item_id"]], solver_effect=root["solver_effect"],
                         fate=fate, stage=stage, reason=reason,
                         rebuilt_from_repair=rid in final_prompts and root["accepted_repair"] is not None)

    for rid, partners in controls.items():
        key = "branch", rid
        roots = [rows["streaming", p] for p in partners]
        effect = next((effect for effect in ("routing changed", "reference changed", "vote alone")
                       if any(r["solver_effect"] == effect for r in roots)))
        if copies[key]:
            fate, stage, reason = "kept unchanged", "final build", ""
        elif built[key]:
            fate, stage, reason = "dropped", "release export", "absent from order manifest"
        else:
            fate, stage, reason = "dropped", "final build contrast closure", "linked partner dropped"
        rows[key] = dict(id=rid, kind="contrast source", part="bank", parent_ids=sorted(partners),
                         item_ids=sorted({r["item_id"] for r in roots}), solver_effect=effect,
                         fate=fate, stage=stage, reason=reason)

    for key, row in rows.items():
        row.update(build_mix_rows=built[key], released_distinct_rows=len(distinct[key]), mix_rows=copies[key])
        if (row["fate"] != "dropped") != bool(copies[key]) or copies[key] > built[key]:
            raise ValueError(f"Stage records conflict with the release manifest for {row['id']}")

    content_items = {record["item_id"] for record, _, _ in content.values()}
    item_counts = Counter((item["cohort"], item["outcome"]) for item in items.values())
    row_counts = Counter((row["kind"], row["solver_effect"], row["fate"], row["stage"]) for row in rows.values())
    distinct_count, copy_count = totals(rows.values())
    return dict(
        release=release.name,
        item_counts={cohort: {outcome: item_counts[cohort, outcome] for outcome in OUTCOMES}
                     for cohort, *_ in COHORTS},
        items=[dict(id=k, cohort=v["cohort"], outcome=v["outcome"], status=v["status"],
                    has_audited_content=k in content_items) for k, v in sorted(items.items())],
        row_counts=[dict(kind=k, solver_effect=e, fate=f, stage=s, count=n)
                    for (k, e, f, s), n in sorted(row_counts.items())],
        rows=sorted(rows.values(), key=lambda row: (row["kind"], row["id"])),
        released_counts=dict(distinct_rows=distinct_count, mix_rows=copy_count),
        pilot_repairs=sorted(pilots, key=lambda row: row["id"]),
        changed_released_references=sorted(changes, key=lambda row: row["id"]),
    )


def table(headers, records):
    separator = ["---"] * len(headers)
    return "\n".join("| " + " | ".join(str(cell) for cell in row) + " |"
                     for row in [headers, separator, *records])


def code_id(item_id):
    return "`" + item_id.replace("|", r"\|") + "`"


def totals(rows):
    return sum(row["released_distinct_rows"] for row in rows), sum(row["mix_rows"] for row in rows)


def render(result):
    items, rows = result["items"], result["rows"]
    item_groups = defaultdict(list)
    for item in items:
        item_groups[item["cohort"], item["outcome"]].append(code_id(item["id"]))
    release_groups = defaultdict(list)
    for row in rows:
        release_groups[row["kind"], row["part"]].append(row)
    lines = ["# B3 blind-solver effect", "", f"Release `{result['release']}`.", "", "## 1. Item outcomes", ""]
    lines.append(table(["Solver cohort", "Final reference", "Items", "Item IDs"], [
        [cohort, outcome, len(item_groups[cohort, outcome]), ", ".join(item_groups[cohort, outcome]) or "—"]
        for cohort, *_ in COHORTS for outcome in OUTCOMES
    ]))
    missing = ", ".join(code_id(item["id"]) for item in items if not item["has_audited_content"])
    lines += ["", f"The wider vote audit includes {missing}. These items had no B3 audit candidate.",
              "", "## 2. Candidate row outcomes", "",
              "The vote-only comparison starts with each row's archived extraction. “Routing changed” means "
              "the reference audit changed its keep, repair, or drop decision. “Reference changed” means the "
              "route stayed the same and the repair target changed. “Vote alone” includes drops the vote would "
              "already have required. Linked controls inherit the audited row's classification.",
              "The two archived verdict files are identical. The comparison recomputes the vote-only "
              "decision from the raw vote.",
              "", "“Kept unchanged” means retained without a B3 reference repair. Resume candidates come from "
              "the original, gold-stage, final, and confirm-fit prompt manifests. A resume rebuilt from a "
              "repaired parent is flagged below. Contrast sources follow the build's paired drop rule.",
              "", table(["Row type", "Solver effect", "Fate", "Deciding stage", "Rows"], [
                  [r["kind"], r["solver_effect"], r["fate"], r["stage"], r["count"]]
                  for r in result["row_counts"]
              ])]
    for effect in ("routing changed", "reference changed", "vote alone"):
        lines += ["", f"### {effect.capitalize()}", "",
                  table(["Row ID", "Type / block", "Item ID", "Vote → audit", "Fate", "Stage", "Detail",
                         "Distinct released", "Mix copies"], [
                      [code_id(r["id"]), f"{r['kind']} / {r['part']}",
                       ", ".join(map(code_id, r.get("item_ids", [r.get("item_id")]))),
                       f"{r['vote_action']} → {r['audit_action']}" if "audit_action" in r else "—",
                       r["fate"], r["stage"],
                       ", ".join(s for s in (
                           r["reason"], r.get("repair_attempt"), r.get("accepted_repair"),
                           "rebuilt from repaired parent" if r.get("rebuilt_from_repair") else None,
                           *map(code_id, r.get("parent_ids", [])),
                       ) if s) or "—", r["released_distinct_rows"], r["mix_rows"]]
                      for r in rows if r["solver_effect"] == effect
                  ])]
    lines += ["", "### Pilot repair versions", "",
              "The audit includes these experimental versions under separate keys. The production plan and "
              "release follow the current version of each parent ID.", "",
              table(["Parent ID", "Item ID", "Pilot verdict"], [
                  [code_id(r["id"]), code_id(r["item_id"]), r["verdict"]] for r in result["pilot_repairs"]
              ]), "", "## 3. Released rows", "",
              table(["Row type", "Block", "Candidates", "Distinct released", "Mix copies"], [
                  [kind, part, len(group), *totals(group)] for (kind, part), group in sorted(release_groups.items())
              ] + [["Total", "All", len(rows), *totals(rows)]]), "",
              table(["Solver effect", "Distinct released", "Mix copies"], [
                  [effect, *totals([r for r in rows if r["solver_effect"] == effect])]
                  for effect in ("routing changed", "reference changed", "vote alone")
              ]), "", "The candidate tables give the released IDs and their individual copy counts.",
              "", "## 4. Released references that differ from dataset gold", "",
              "The comparison uses the pre-audit corrected-question gold. Resume and contrast controls "
              "have separate tasks or interjections, so the corrected-question references apply to the "
              "audited content rows.", "",
              table(["Row ID", "Item ID", "Reference source", "Audit reference", "Dataset gold", "Mix copies"], [
                  [code_id(r["id"]), code_id(r["item_id"]), r["reference_source"], r["reference"],
                   r["dataset_gold"], r["mix_rows"]]
                  for r in result["changed_released_references"]
              ]), "", "## Sources", "",
              "The solver key lists, paired solver answers, and adjudication are in `run3/gold_vote/`. "
              "`analysis/exp02/build3_gold.py` applies those decisions. "
              "The row lineage uses `gold_ref_v2/rows.jsonl`, the archived adjudicated verdicts, repair and "
              "post-repair drop lists, and the resume prompt and acceptance manifests. The exported build "
              "is `run3/build_cf` with `run3/resume_cf`. Release membership "
              "comes from `manifests/b3_final.order.jsonl`."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, default=os.environ.get("RTSTREAM_ROOT"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.storage is None:
        parser.error("set RTSTREAM_ROOT or pass --storage")
    runs = args.storage / "runs"
    out = args.out or runs / "release/relsolver"
    result = trace(runs / "timing/build3/fix_dev/run3", runs / "release/relexport_b" / RELEASE)
    out.mkdir(parents=True, exist_ok=True)
    (out / "solver_effect.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "solver_effect.md").write_text(render(result), encoding="utf-8")


if __name__ == "__main__":
    main()
