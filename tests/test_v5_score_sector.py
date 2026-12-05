from collections import Counter, defaultdict

import numpy as np
import pytest

from scripts import v5_score_sector as sector


def example():
    gt = [dict(x=0, y=0, idx=9, motion='dynamic'), dict(x=10, y=0, idx=5, motion='static')]
    preds = [dict(x=0, y=0, score=.8, idx=0), dict(x=10, y=0, score=.7, idx=1),
             dict(x=11, y=10, score=.9, idx=2)]
    hits = sector.match_frame(gt, preds, 2.)
    return [dict(r, input_index=r['pred_idx']) for r in hits]


def test_matching_precedes_speed_strata_and_shares_unmatched_fp():
    data = example()
    assert [d['gt_motion'] for d in data] == ['unmatched', 'dynamic', 'static']
    for s in ('dynamic', 'static'):
        metrics = sector.class_metrics(data, 1, s)
        assert metrics['matched'] == 1 and metrics['unmatched_predictions'] == 1
        assert metrics['recall'] == 1 and metrics['ate_m'] == 0
        assert metrics['ap'] < 1


def test_closed_speed_cut_open_center_distance_and_no_supported_gt():
    assert sector.motion([.3, .4]) == 'dynamic'
    assert sector.motion([0, np.nan]) == 'unknown'
    data = sector.match_frame([dict(x=0, y=0, idx=4, motion='static')], [dict(x=.5, y=0, idx=2, score=.9)], .5)
    assert data[0]['gt_motion'] == 'unmatched'
    assert sector.class_metrics([], 0, 'all')['ap'] is None
    assert sector.class_metrics([], 1, 'all')['ap'] == 0


def test_identical_scores_use_stable_indices_and_only_one_match():
    gt = [dict(x=0, y=0, idx=8, motion='static')]
    row = sector.match_frame(gt, [dict(x=0, y=0, score=.5, idx=i) for i in [2, 3]], 1)
    assert [(r['pred_idx'], r['gt_idx']) for r in row] == [(3, 8), (2, '')]
    buffers = {('car', d): [dict(row[0], input_index=3)] for d in sector.DISTANCES}
    counts = defaultdict(Counter, car=Counter(static=1))
    _, result = sector.summarize(buffers, counts, ['car', 'bicycle'])
    assert result[0]['mean_ap'] == pytest.approx(1)
    assert result[0]['gt'] == 1 and result[1]['mean_ap'] is None


def test_ap_matches_actual_official_devkit_on_same_synthetic_boxes():
    pytest.importorskip('nuscenes')
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.common.utils import center_distance
    from nuscenes.eval.detection.algo import accumulate, calc_ap
    from nuscenes.eval.detection.data_classes import DetectionBox

    def box(x, y, score):
        return DetectionBox(sample_token='a', translation=(x, y, 0), size=(1, 2, 1), rotation=(1, 0, 0, 0),
                            detection_name='car', detection_score=score)
    gt, pred = EvalBoxes(), EvalBoxes()
    gt.add_boxes('a', [box(0, 0, -1.), box(10, 0, -1.)])
    pred.add_boxes('a', [box(0, 0, .8), box(10, 0, .7), box(11, 10, .9)])
    ref = calc_ap(accumulate(gt, pred, 'car', center_distance, 2), .1, .1)
    assert sector.class_metrics(example(), 2, 'all')['ap'] == pytest.approx(ref)
