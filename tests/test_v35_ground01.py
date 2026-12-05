"""External evaluation bookkeeping, using only synthetic points and labels."""
import numpy as np
import pytest

from scripts.v35_ground01 import pack, unpack
from scripts.v35_ground01_scores import codetable, confusion_by_zone, counts, ratios


def test_semantic_counts_and_ignore_rules_match_manual_labels():
    ids = np.array([0, 1, 40, 44, 60, 48, 49, 72, 70, 10])
    pred = np.array([1, 0, 1, 0, 1, 1, 0, 1, 1, 0], bool)
    code = codetable(np.zeros((len(ids), 3)), ids)
    values = counts(confusion_by_zone(code, pred)[0])
    assert [values["strict_"+k] for k in ("tp","fp","fn","tn")] == [2,3,1,2]
    assert [values["expanded_"+k] for k in ("tp","fp","fn","tn")] == [4,1,2,1]
    assert values["ignored"] == 2
    assert ratios(values)["terrain_recall"] == 1


def test_longitudinal_and_horizontal_distance_bins_are_disjoint():
    xyz = np.array([[0.,10.,0.],[5.,0.,0.],[20.,0.,0.],[0.,0.,31.]])
    codes = codetable(xyz, np.full(4,40))
    matrices = confusion_by_zone(codes,np.ones(4,bool))
    assert list(matrices.sum(axis=(1,2))) == [4,2,1,1,2,1,1]
    assert np.array_equal(matrices[0],matrices[1:4].sum(axis=0))
    assert np.array_equal(matrices[0],matrices[4:].sum(axis=0))


def test_missing_classes_have_undefined_recall():
    all_negative = np.zeros(2,bool)
    matrix = confusion_by_zone(codetable(np.zeros((2,3)), np.array([10,11])), all_negative)[0]
    metrics = ratios(counts(matrix))
    assert metrics["expanded_micro_iou"] is None
    assert metrics["terrain_recall"] is None
    assert metrics["expanded_fpr"] == 0


def test_same_surviving_points_can_change_the_clean_baseline():
    roi_pred = np.array([1, 0, 1, 0, 1], bool)
    # Deletion of a false positive changes the ordinary clean IoU.
    xyz = np.zeros((5,3))
    labels = np.array([40,48,72,70,10])
    keep = np.array([1,1,1,1,0],bool)
    original = ratios(counts(confusion_by_zone(codetable(xyz,labels),roi_pred)[0]))
    restricted = ratios(counts(confusion_by_zone(codetable(xyz[keep],labels[keep]),roi_pred[keep])[0]))
    assert original["expanded_micro_iou"] == pytest.approx(2/4)
    assert restricted["expanded_micro_iou"] == pytest.approx(2/3)


def test_bit_mapping_preserves_odd_row_count_and_rejects_truncation():
    keep=np.arange(17)%3==0
    assert np.array_equal(unpack(pack(keep),17),keep)
    with pytest.raises(ValueError,match="length"):
        unpack(pack(keep)[:-1],17)
