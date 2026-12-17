from fractions import Fraction

from analysis.exp02.release_solver_effect import audit_actions, content_outcome, release_membership


def test_vote_only_comparison_distinguishes_routes_from_repair_targets():
    assert audit_actions(dict(verdict="ok", extracted="76", reference="76"), None) == (
        "drop", "keep", "routing changed"
    )
    assert audit_actions(dict(verdict="wrong", extracted="5", reference="52"), Fraction(76)) == (
        "repair", "repair", "reference changed"
    )
    assert audit_actions(dict(verdict="drop_ambiguous", extracted="76", reference="None"), None) == (
        "drop", "drop", "vote alone"
    )


def test_copy_counts_and_drop_stages():
    row = dict(kind="streaming", id="fix/934/correction", config="gsm8k_train_rows", row="hash")
    key = row["kind"], row["id"]
    distinct, copies = release_membership([row, row, dict(row, row="second-hash")])
    assert (len(distinct[key]), copies[key]) == (2, 3)
    assert content_outcome("drop", None, "gold_drop_ambiguous", None, 0, 0)[:2] == (
        "dropped", "reference audit"
    )
    assert content_outcome("repair", None, "repair_failed", None, 0, 0)[:2] == (
        "dropped", "failed repair"
    )
    assert content_outcome("repair", "continuation repair", None, "extract_gold", 0, 0)[:2] == (
        "dropped", "post-repair review"
    )
    assert content_outcome("repair", "continuation repair", None, None, 1, 0)[:2] == (
        "dropped", "release export"
    )
    assert content_outcome("repair", "continuation repair", None, None, 3, 3)[:2] == (
        "repaired", "continuation repair"
    )
