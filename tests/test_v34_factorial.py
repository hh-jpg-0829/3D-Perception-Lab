"""Development-set selection and seed-paired difference in differences on synthetic arms."""
import pytest

from scripts.v34_factorial_results import paired_values, select


def test_each_drive_must_meet_budget_before_iou_is_compared():
    plan = {"models": ["P0", "P3"], "weights": [1, 2], "candidate_rule": {
        "reference_model": "P3", "reference_weight": 1, "max_expanded_fpr_ratio_each_drive": 1.25}}
    group = {}
    for model, weight, rates, iou in [
        ("P3", 1, (.20, .10), .80), ("P3", 2, (.25, .125), .85),
        ("P0", 1, (.10, .13), .99), ("P0", 2, (.24, .11), .82),
    ]:
        for seq, rate in zip(("04", "07"), rates):
            group[model, weight, seq] = {"fpr_mean": rate, "expanded_iou_mean": iou}
    decisions, winner = select(group, plan)
    assert (winner["variant"], winner["weight"]) == ("P3", 2)
    p0 = next(r for r in decisions if (r["variant"], r["weight"]) == ("P0", 1))
    assert p0["passes_04"] and not p0["passes_07"] and not p0["eligible"]


def test_exact_ties_prefer_lower_fpr_then_lower_weight_then_p0():
    plan = {"models": ["P3", "P0"], "weights": [4, 2, 1], "candidate_rule": {
        "reference_model": "P3", "reference_weight": 1, "max_expanded_fpr_ratio_each_drive": 1.25}}
    group = {(model, w, seq): {"expanded_iou_mean": .80, "fpr_mean": .12 if w == 1 else .10}
             for model in plan["models"] for w in plan["weights"] for seq in ("04", "07")}
    _, winner = select(group, plan)
    assert (winner["variant"], winner["weight"]) == ("P0", 2)


def test_paired_interaction_uses_matching_seed_and_percentage_points():
    scores = {}
    for seed, p3_2, p3_1, p0_2, p0_1 in [(7, .81, .70, .75, .70), (8, .80, .78, .78, .75)]:
        for model, weight, value in [("P3", 2, p3_2), ("P3", 1, p3_1), ("P0", 2, p0_2), ("P0", 1, p0_1)]:
            scores[model, weight, seed, "04"] = {"iou": value}
    terms = [(1, "P3", 2), (-1, "P3", 1), (-1, "P0", 2), (1, "P0", 1)]
    assert paired_values(scores, terms, "04", [8, 7], "iou") == pytest.approx([-1, 6])
