"""Synthetic guardrails for choosing a fitting resolution before held-out evaluation."""
from scripts.benchmark_ground_v21 import select


SETTINGS = dict(candidates_m=[None, .25, .30], max_development_micro_iou_loss=.01,
                selection="frozen dual-metric rule")


def development_summary(a, b):
    rows = []
    for name, (strict, expanded, ms) in (("raw", (.5, .8, 60)), ("voxel_0.25", a), ("voxel_0.30", b)):
        for d, iou in (("strict", strict), ("expanded", expanded)):
            rows.append(dict(condition=name, definition=d, micro_iou=iou, fit_ms_median=ms))
    return rows


def test_fastest_candidate_must_meet_both_accuracy_limits():
    decision = select(development_summary((.499, .796, 30), (.475, .799, 23)), SETTINGS)
    assert decision["selected"]["size_m"] == .25 and decision["selected"]["qualifies"]
    decision = select(development_summary((.499, .796, 30), (.495, .809, 23)), SETTINGS)
    assert decision["selected"]["size_m"] == .30 and decision["selected"]["qualifies"]


def test_if_both_fail_tolerance_prefer_smallest_worst_loss_and_record_failure():
    decision = select(development_summary((.499, .78, 30), (.45, .82, 20)), SETTINGS)
    assert decision["selected"]["size_m"] == .25
    assert not decision["selected"]["qualifies"]
