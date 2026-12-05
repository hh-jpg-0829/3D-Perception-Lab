"""Offline checks of the paired robustness evaluator, using synthetic row identities."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPTS = str(Path(__file__).resolve().parents[1]/"scripts")
sys.path.insert(0, SCRIPTS)
try:
    from v34_robo3d import PROTOCOL, packed, unpack
    from v34_robo3d_results import align_rows, common, confusion, metrics, model_list, truth_channels
finally:
    sys.path.remove(SCRIPTS)


def test_deleting_false_positive_can_raise_observed_iou_without_changing_predictions():
    ids = np.array([40, 72, 10, 1], dtype=np.uint16)
    prediction = np.array([True, True, True, True])
    clean = np.array([5, 10, 15, 23])
    keep = align_rows(clean, np.array([5, 10, 23]))
    assert metrics(confusion(prediction, truth_channels(ids)))["expanded_iou"] == 2/3
    scores = metrics(confusion(prediction[keep], truth_channels(ids[keep])))
    assert scores["expanded_iou"] == 1
    assert np.isnan(scores["expanded_fpr"])
    assert scores["strict_iou"] == .5
    assert scores["terrain_recall"] == 1
    np.testing.assert_array_equal(unpack(packed(prediction), 4), prediction)


@pytest.mark.parametrize("indices", [[10, 5], [5, 5], [6], [40]])
def test_surviving_rows_must_be_an_ordered_original_subset(indices):
    with pytest.raises(ValueError):
        align_rows(np.array([5, 10, 15]), np.array(indices))


def test_all_models_both_seeds_and_minimum_terrain_are_required():
    plan = json.loads(PROTOCOL.read_bytes())
    records = []
    for family, training, _ in model_list(plan):
        for seed in plan["seeds"]:
            records.append(dict(sequence="04", condition="beam_missing", frame=190,
                                method=family if family != "geometry" else "patchworkpp",
                                training_seed=training, perturb_seed=seed, observed_terrain_n=100,
                                observed_expanded_iou=.6, paired_clean_expanded_iou=.64,
                                observed_terrain_recall=.5, paired_clean_terrain_recall=.6))
    frames, _ = common(records, plan)
    assert frames[0]["expanded_iou_hit"] == frames[0]["terrain_recall_hit"] == 1
    records[-1].update(observed_expanded_iou=.64, observed_terrain_n=99)
    frames, _ = common(records, plan)
    assert frames[0]["expanded_iou_hit"] == frames[0]["terrain_recall_eligible"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        common(records[:-1], plan)
