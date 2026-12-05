"""Score predictions after inference. Geometry and motion strata are evaluation-only.

Per class and sample, all admissible GT compete before separation by GT speed.
An unmatched prediction counts as a false positive in each reported stratum.
An assigned prediction of another stratum is ignored in that stratum. Missing
GT speeds contribute only to 'all'. Per-scene means omit unsupported classes;
raw GT counts, thresholds and matches are retained for independent reanalysis.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

DISTANCES = (0.5, 1.0, 2.0, 4.0)
STRATA = ('all', 'dynamic', 'static')


def motion(velocity):
    if not np.isfinite(velocity).all():
        return 'unknown'
    return 'dynamic' if np.linalg.norm(velocity) >= .5 else 'static'


def match_frame(gt, pred, threshold):
    """One class in one sample. Inputs already share the same frame and sector."""
    remaining = list(range(len(gt)))
    rows = []
    for pi in sorted(range(len(pred)), key=lambda i: (pred[i]['score'], i), reverse=True):
        p = pred[pi]
        closest = None
        best = threshold
        for gi in remaining:
            distance = float(np.hypot(p['x'] - gt[gi]['x'], p['y'] - gt[gi]['y']))
            if distance < best:
                closest, best = gi, distance
        if closest is not None:
            remaining.remove(closest)
        rows.append(dict(pred_idx=p['idx'], score=p['score'],
                         gt_idx='' if closest is None else gt[closest]['idx'],
                         gt_motion='unmatched' if closest is None else gt[closest]['motion'],
                         distance_m='' if closest is None else best))
    return rows


def class_metrics(rows, count, stratum):
    selected = [r for r in rows if r['gt_motion'] == 'unmatched' or stratum == 'all' or
                r['gt_motion'] == stratum]
    # Devkit uses descending confidence, then descending original prediction index for ties.
    selected.sort(key=lambda r: (r['score'], r['input_index']), reverse=True)
    tp = np.array([r['gt_motion'] != 'unmatched' for r in selected])
    distances = [float(r['distance_m']) for r in selected if r['gt_motion'] != 'unmatched']
    nmatch = len(distances)
    ap = None
    if count:
        ap = 0.
        if nmatch:
            hits = np.cumsum(tp)
            precision = hits / np.arange(1, len(selected)+1)
            curve = np.interp(np.linspace(0, 1, 101), hits / count, precision, right=0)
            ap = float(np.maximum(0, curve[11:] - .1).mean() / .9)
    return dict(gt=count, matched=nmatch, unmatched_predictions=len(selected)-nmatch, ap=ap,
                recall=nmatch/count if count else None,
                distance_sum_m=float(sum(distances)), ate_m=float(np.mean(distances)) if distances else None)


def summarize(buffers, n_gt, classes):
    rows, summaries = [], []
    for s in STRATA:
        for c in classes:
            n = sum(n_gt[c].values()) if s == 'all' else n_gt[c][s]
            for d in DISTANCES:
                rows.append(dict(stratum=s, detection_name=c, threshold_m=d,
                                 **class_metrics(buffers.get((c, d), []), n, s)))
        items = [r for r in rows if r['stratum'] == s and r['gt']]
        at_two = [r for r in items if r['threshold_m'] == 2.]
        gt_count = sum(r['gt'] for r in at_two)
        summaries.append(dict(stratum=s, gt=gt_count, supported_classes=len(at_two),
                              mean_ap=float(np.mean([r['ap'] for r in items])) if items else None,
                              recall_mean_threshold=sum(r['matched'] for r in items)/(gt_count*4) if gt_count else None,
                              ate_at_2m=sum(r['distance_sum_m'] for r in at_two)/sum(r['matched'] for r in at_two)
                              if any(r['matched'] for r in at_two) else None))
    return rows, summaries


def sector_items(boxes, ego_from_global, is_gt):
    # Sensor visibility and bicycle-rack rules were applied by devkit before this function.
    result = defaultdict(list)
    for index, box in enumerate(boxes):
        p = ego_from_global[:3, :3] @ np.asarray(box.translation) + ego_from_global[:3, 3]
        if p[0] <= 0 or abs(np.arctan2(p[1], p[0])) > np.deg2rad(15.) or np.hypot(*p[:2]) > 50:
            continue
        # nuScenes matches in the global horizontal plane. Ego is used only for the frustum.
        r = dict(idx=index, x=box.translation[0], y=box.translation[1])
        if is_gt:
            r['motion'] = motion(box.velocity)
        else:
            r['score'] = box.detection_score
        result[box.detection_name].append(r)
    return result


def write_table(path, rows):
    with path.open('x', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(root, predictions, output, manifest=None):
    from nuscenes import NuScenes
    from nuscenes.eval.common.loaders import load_prediction, load_gt, add_center_dist, filter_eval_boxes
    from nuscenes.eval.detection.constants import DETECTION_NAMES
    from nuscenes.eval.detection.data_classes import DetectionBox
    from nuscenes.utils.geometry_utils import transform_matrix
    from nuscenes.utils.splits import val
    from pyquaternion import Quaternion

    output.mkdir(parents=True, exist_ok=False)
    nusc = NuScenes(version='v1.0-trainval', dataroot=str(root), verbose=False)
    gt = load_gt(nusc, 'val', DetectionBox, verbose=False)
    pred, meta = load_prediction(str(predictions), 500, DetectionBox, verbose=False)
    expected = set(gt.sample_tokens)
    if manifest:
        selection = json.loads(manifest.read_bytes())
        tokens = selection['sample_tokens']
        if set(tokens) - expected or len(tokens) != len(set(tokens)):
            raise ValueError('Pilot contains missing or duplicate tokens')
        expected = set(tokens)
    elif len(expected) != 6019:
        raise ValueError('Full-val requires 6019 distinct frames')
    if set(pred.sample_tokens) != expected:
        raise ValueError('Prediction coverage differs from the frozen evaluation set')
    gt.boxes = {k: v for k, v in gt.boxes.items() if k in expected}
    # Use a common 50 m sector for all classes (whole-map official score is computed separately).
    ranges = {c: np.inf for c in DETECTION_NAMES}
    for boxes in (gt, pred):
        add_center_dist(nusc, boxes)
        filter_eval_boxes(nusc, boxes, ranges, verbose=False)
    by_scene = defaultdict(list)
    for k in expected:
        s = nusc.get('sample', k)
        by_scene[nusc.get('scene', s['scene_token'])['name']].append((s['timestamp'], k))
    if manifest and set(by_scene) != set(selection['scenes']):
        raise ValueError('Pilot scene membership differs from sensor manifest')
    if not manifest and set(by_scene) != set(val):
        raise ValueError('Missing official val scenes')
    all_buffers, all_counts = defaultdict(list), defaultdict(Counter)
    scene_scores, class_rows = [], []
    fields = ['scene', 'sample_token', 'class', 'threshold_m', 'pred_idx', 'score', 'gt_idx', 'gt_motion', 'distance_m']
    serial = 0
    with gzip.open(output/'matches.csv.gz', 'xt', newline='', encoding='utf8') as stream:
        w = csv.DictWriter(stream, fields)
        w.writeheader()
        for scene, seq in sorted(by_scene.items()):
            buffers, counts = defaultdict(list), defaultdict(Counter)
            for _, k in sorted(seq):
                s = nusc.get('sample', k)
                pose = nusc.get('ego_pose', nusc.get('sample_data', s['data']['LIDAR_TOP'])['ego_pose_token'])
                ego = transform_matrix(pose['translation'], Quaternion(pose['rotation']), inverse=True)
                g = sector_items(gt[k], ego, True)
                p = sector_items(pred[k], ego, False)
                for c in DETECTION_NAMES:
                    counts[c].update(i['motion'] for i in g[c])
                    for d in DISTANCES:
                        records = match_frame(g[c], p[c], d)
                        for r in records:
                            w.writerow({'scene':scene, 'sample_token':k, 'class':c, 'threshold_m':d, **r})
                            r['input_index'] = serial + r['pred_idx']
                        buffers[c, d].extend(records)
                serial += len(pred[k])
            classes, summary = summarize(buffers, counts, DETECTION_NAMES)
            class_rows.extend(dict(scene=scene, **r) for r in classes)
            scene_scores.extend(dict(scene=scene, frames=len(seq), **r) for r in summary)
            for key, events in buffers.items():
                all_buffers[key].extend(events)
            for c, counter in counts.items():
                all_counts[c].update(counter)
    classes, overall = summarize(all_buffers, all_counts, DETECTION_NAMES)
    write_table(output/'class_thresholds.csv', [dict(scene='ALL', **r) for r in classes] + class_rows)
    write_table(output/'scene_metrics.csv', scene_scores)
    (output/'sector_metrics.json').write_text(json.dumps(dict(
        frames=len(expected), scenes=len(by_scene), prediction_meta=meta, metrics=overall,
        unknown_gt_speed=sum(v['unknown'] for v in all_counts.values()), radius_m=50, half_angle_deg=15,
        predictions_sha256=digest(predictions), pilot_manifest_sha256=digest(manifest) if manifest else None,
        thresholds_m=DISTANCES, motion_cut_mps=.5, precision_min=.1, recall_min=.1,
        unmatched_policy='shared false positives across strata; other-stratum matched detections ignored',
        ate='mean horizontal center distance of true positives at strict <2 m', protocol='custom frontal-sector'
    ), indent=2, allow_nan=False)+'\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataroot', 'predictions', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--pilot-manifest', type=Path)
    args = parser.parse_args()
    run(args.dataroot, args.predictions, args.output, args.pilot_manifest)
