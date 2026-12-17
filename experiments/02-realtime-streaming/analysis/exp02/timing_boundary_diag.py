"""Reconstruct the W2 opening clocks behind the B28 cap decisions."""

from collections import Counter

from analysis.exp02 import timing_policy as policy


def late_openings(ex, receipt, tokens, opens, teacher, arrivals, decisions, r_start, cap_steps, labels, threshold,
                  row_type, family):
    """Keep the original-late and B28-capped cohorts distinct."""
    end = tokens[-1].clock
    spec = teacher["spec"]
    states = list(policy.states(spec, arrivals, labels, end=end, threshold=threshold))
    final = states[-1] if states and states[-1].index == len(spec["units"]) - 1 else None
    nulls = list(policy.null_windows(spec, arrivals, end))
    teacher_opens = [i for i, t in enumerate(teacher["ids"])
                     if t == policy.R_ID and teacher["roles"][i] == "model"]
    teacher_main = policy.main_arrivals(teacher["arrivals"])
    teacher_final_main = teacher_main[-1][0] if teacher_main and teacher_main[-1][2] == len(spec["units"]) - 1 else None
    timing = ex.get("timing_policy", {})
    treatment = timing.get("treatment", "consistent")
    resumed = receipt.get("treatment") == "timing_policy" or bool(teacher.get("resume", {}).get("export_id"))
    source = "branch" if row_type == "branch" else "resumed" if resumed else treatment
    initial = next((tokens[i].clock for i in opens if tokens[i].model), None)
    first_post_r = next((tokens[i].clock for i in opens if tokens[i].model and
                         r_start is not None and tokens[i].clock >= r_start), None)
    for ordinal, outcome in decisions.items():
        point = opens[ordinal]
        clock = tokens[point].clock
        late = r_start is not None and clock > r_start + cap_steps
        if not late and outcome != "capped":
            continue
        state = next((s for s in reversed(states) if s.start <= clock), None)
        kind = state.kind if state else "N"
        if kind != "explicit" and any(start <= clock < stop for _, start, stop in nulls):
            kind = "N"
        structural = kind == "R" and state is not final and state.labelled
        basis = "structural_prefix" if structural else "final_main" if kind == "R" else kind
        teacher_point = teacher_opens[ordinal]
        teacher_clock = teacher["clock_at"][teacher_point]
        teacher_next = teacher_opens[ordinal + 1] if ordinal + 1 < len(teacher_opens) else len(teacher["ids"])
        stage = next((name for name, start, _ in teacher.get("says", ())
                      if teacher_point < start < teacher_next), None)
        teacher_decision = next((item for item in teacher.get("opens", ()) if item[0] == teacher_clock), None)
        if teacher_decision is not None and stage is None:
            stage = teacher_decision[2]
        if not late:
            diagnosis = "original_within_cap"
        elif kind != "R":
            diagnosis = "non_r_state_at_opening"
        elif structural:
            diagnosis = "structural_prefix_r"
        elif first_post_r != clock:
            diagnosis = "subsequent_post_r_opening"
        elif teacher_final_main is None:
            diagnosis = "missing_teacher_final_main"
        elif teacher_clock <= teacher_final_main + cap_steps:
            diagnosis = "shifted_past_cap_by_export"
        else:
            diagnosis = "first_post_r_teacher_lateness"
        yield dict(id=ex["id"], opening_ordinal=ordinal, row_type=row_type, family=family,
                   w2_source=source, w2_treatment=treatment, receipt_treatment=receipt.get("treatment"),
                   teacher_source=receipt["input"], teacher_cell=receipt["provenance"]["cell"],
                   w2_clock=clock, w2_first_trained_clock=initial, w2_first_post_r_clock=first_post_r,
                   final_r_start=r_start, delay_from_r_steps=None if r_start is None else clock - r_start,
                   delay_from_r_s=None if r_start is None else (clock - r_start) / policy.RATE,
                   policy_final_r_start=final.start if final is not None and final.kind == "R" else None,
                   policy_state=kind, policy_state_start=state.start if state else None,
                   policy_prefix_index=state.index if state else None, r_basis=basis, structural_r=structural,
                   teacher_clock=teacher_clock, teacher_stage=stage, teacher_lmath_path=teacher.get("lmath_path"),
                   teacher_final_main_clock=teacher_final_main,
                   teacher_delay_from_final_main_steps=None if teacher_final_main is None else
                   teacher_clock - teacher_final_main,
                   teacher_status_first=bool(spec.get("status_first")),
                   teacher_r_anchor=None if teacher_decision is None else teacher_decision[1],
                   b28_outcome=outcome, w2_already_late=late, diagnosis=diagnosis)


def summarize(rows):
    def breakdown(group):
        axes = ("family", "w2_source", "w2_treatment", "policy_state", "r_basis", "structural_r",
                "teacher_stage", "teacher_lmath_path", "diagnosis")
        return dict(openings=len(group), unique_rows=len({r["id"] for r in group}),
                    **{f"by_{key}": dict(sorted(Counter(str(row[key]) for row in group).items())) for key in axes})

    capped = [row for row in rows if row["b28_outcome"] == "capped"]
    late = [row for row in rows if row["w2_already_late"]]
    return dict(b28_capped=breakdown(capped), w2_already_late=breakdown(late),
                b28_capped_already_late=breakdown([row for row in capped if row["w2_already_late"]]))
