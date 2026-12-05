"""Synthetic denominators, micro vs frame mean, and seed pairing for the terrain study."""
import pytest

from scripts.v34_terrain_results import SEEDS, group_stats, summarize


def item(tp, fp, fn, tn, terrain, detected):
    return dict(expanded_tp=tp, expanded_fp=fp, expanded_fn=fn, expanded_tn=tn, expanded_ignored=1,
                terrain=terrain, terrain_tp=detected, network_ms=2)


def test_confusion_denominators_and_defined_frame_average():
    rows = [item(9, 1, 0, 9, 6, 6), item(0, 2, 2, 0, 1, 0), item(0, 0, 0, 1, 0, 0)]
    scores = summarize(rows, "expanded")
    assert scores["micro_iou"] == pytest.approx(9 / 14)
    assert scores["macro_iou"] == pytest.approx((0.9 + 0) / 2)
    assert scores["terrain_recall"] == pytest.approx(6 / 7)
    assert scores["fpr"] == pytest.approx(3 / 13)
    assert scores["fp"] == 3
    assert scores["ignored"] == 3
    assert scores["frames"] == 3 and scores["macro_defined_frames"] == 2


def test_undefined_metrics_do_not_turn_into_zero():
    scores = summarize([item(0, 0, 0, 0, 0, 0)], "expanded")
    assert all(scores[k] is None for k in ("fpr", "precision", "terrain_recall", "macro_iou", "micro_iou"))


def test_three_seed_sample_sd_requires_all_paired_seeds():
    rows = [dict(weight=2, seed=seed, gain_pp=gain) for seed, gain in zip(SEEDS, (2, -2, 0))]
    group, = group_stats(rows, ["weight"], ["gain_pp"])
    assert group["gain_pp_mean"] == 0
    assert group["gain_pp_sd"] == 2
    with pytest.raises(ValueError, match="seed"):
        group_stats(rows[:2], ["weight"], ["gain_pp"])
