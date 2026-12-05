"""Diagnose two frozen CenterPoint smoke runs using archived predictions and input logs.

The diagnostics apply the original Clean overlap gate without changing its thresholds.
Both inputs may be directories, or tar files with --reference-prefix/--candidate-prefix.
Exit 0 indicates that all requested frames pass; 2 indicates a measured disagreement.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from . import v5_fullval_clean as clean
else:
    import v5_fullval_clean as clean


IDENTITY = ('base_seed', 'runner_sha256', 'pcdet_source_manifest_sha256', 'config_sha256',
            'effective_config_sha256', 'checkpoint_sha256', 'manifest_sha256', 'torch',
            'cuda_runtime', 'pcdet_version', 'gpu')
FILES = ('summary.json', 'frames.jsonl', 'smoke_predictions.json', 'weight_audit.json',
         'pcdet_source_hashes.json', 'config_resolved.json')
WIDTH = dict(translation=3, size=3, rotation=4, velocity=2, detection_score=1)
SOURCES = {
    'scatter_mean_2.1.2': 'https://github.com/rusty1s/pytorch_scatter/blob/2.1.2/torch_scatter/scatter.py',
    'cuda_reduction': 'https://pytorch-scatter.readthedocs.io/en/latest/functions/scatter.html',
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_run(path, prefix):
    if prefix and (PurePosixPath(prefix).parts != (prefix,) or prefix in ('.', '..') or '\\' in prefix):
        raise ValueError('Expected one relative archive directory name')
    if path.is_dir():
        files = {name: (path / prefix / name).read_bytes() for name in FILES}
    else:
        files = {}
        with tarfile.open(path, 'r:*') as archive:
            for name in FILES:
                member = archive.getmember(str(PurePosixPath(prefix) / name))
                if not member.isfile():
                    raise ValueError(f'Not a regular receipt file: {member.name}')
                with archive.extractfile(member) as source:
                    files[name] = source.read()
    hashes = {name: digest(data) for name, data in files.items()}
    summary = json.loads(files['summary.json'])
    frames = [json.loads(line) for line in files['frames.jsonl'].splitlines()]
    pred = json.loads(files['smoke_predictions.json'])
    readback = summary['devkit_readback']
    if (not frames or summary['status'] != 'completed' or summary['failed_frames'] or summary['unattempted']
            or not len(frames) == summary['planned'] == summary['completed'] == readback['sample_tokens']
            or readback['sha256'] != hashes['smoke_predictions.json'] or readback['status'] != 'passed'
            or pred['meta'] != clean.frozen.SENSOR_FLAGS or not json.loads(files['weight_audit.json'])['valid']
            or hashes['pcdet_source_hashes.json'] != summary['pcdet_source_manifest_sha256']):
        raise ValueError(f'Incomplete or inconsistent frozen receipt: {path}/{prefix}')
    records = clean.frozen.keyed(dict(r, token=r['sample_token']) for r in frames)
    if set(records) != set(pred['results']):
        raise ValueError('Frame/prediction token set mismatch')
    for token, r in records.items():
        boxes = pred['results'][token]
        if r['status'] != 'ok' or r['boxes'] != len(boxes) or any(b['sample_token'] != token for b in boxes):
            raise ValueError(f'Invalid frame {token}')
    if readback['boxes'] != sum(len(group) for group in pred['results'].values()):
        raise ValueError('Prediction count differs from official readback')
    return summary, records, pred['results'], hashes


def group_boxes(boxes):
    groups = defaultdict(list)
    for i, box in enumerate(boxes):
        for field, width in WIDTH.items():
            value = np.atleast_1d(np.asarray(box[field], dtype=float))
            if value.shape != (width,) or not np.isfinite(value).all():
                raise ValueError(f'Invalid {field} in box {i}')
        groups[box['detection_name'], box['attribute_name']].append((i, box))
    return groups


def pair_boxes(token, before, after):
    """Maximize within-threshold matches first; retain unmatched boxes and diagnostic distances."""
    left, right = group_boxes(before), group_boxes(after)
    rows = []
    for category, attribute in sorted(left.keys() | right.keys()):
        a, b = left[category, attribute], right[category, attribute]
        base = dict(sample_token=token, detection_name=category, attribute_name=attribute)
        used_a, used_b = set(), set()
        if a and b:
            errors = {}
            for field in clean.TOL:
                x = np.array([v[field] for _, v in a], dtype=float).reshape(len(a), 1, -1)
                y = np.array([v[field] for _, v in b], dtype=float).reshape(1, len(b), -1)
                delta = np.abs(x-y).max(axis=-1)
                if field == 'rotation':
                    delta = np.minimum(delta, np.abs(x+y).max(axis=-1))
                errors[field] = delta
            distance = np.maximum.reduce([errors[k] / clean.TOL[k] for k in errors])
            # Even the total of all tie-break costs is < 1, so it cannot replace a feasible edge.
            cost = (distance > 1).astype(float) + distance / (1 + distance) / (1 + min(len(a), len(b)))
            ii, jj = linear_sum_assignment(cost)
            for i, j in zip(ii, jj):
                used_a.add(i)
                used_b.add(j)
                rows.append(dict(base, reference_index=a[i][0], candidate_index=b[j][0],
                                 status='within' if distance[i, j] <= 1 else 'outside',
                                 **{k:float(delta[i, j]) for k, delta in errors.items()}))
        for i, (idx, _) in enumerate(a):
            if i not in used_a:
                rows.append(dict(base, reference_index=idx, candidate_index='', status='reference_only'))
        for j, (idx, _) in enumerate(b):
            if j not in used_b:
                rows.append(dict(base, reference_index='', candidate_index=idx, status='candidate_only'))
    return rows


def compare(reference, candidate, subset):
    sa, fa, pa, ha = reference
    sb, fb, pb, hb = candidate
    common = [t for t in fa if t in fb]
    order_ok = (list(fa)[:len(fb)] == list(fb)) if subset else list(fa) == list(fb)
    inputs, pairs, frames = [], [], []
    identity = {k:dict(reference=sa[k], candidate=sb[k], identical=sa[k] == sb[k]) for k in IDENTITY}
    for k in ('config_resolved.json', 'pcdet_source_hashes.json', 'weight_audit.json'):
        identity[k] = dict(reference=ha[k], candidate=hb[k], identical=ha[k] == hb[k])
    for token in common:
        for k in clean.INPUT_AUDIT:
            a, b = digest(clean.compact(fa[token][k])), digest(clean.compact(fb[token][k]))
            inputs.append(dict(sample_token=token, field=k, reference_sha256=a, candidate_sha256=b, identical=a == b))
        result = pair_boxes(token, pa[token], pb[token])
        pairs.extend(result)
        error = ''
        try:
            clean.compare_frame(fa[token], fb[token], pa[token], pb[token])
        except ValueError as exc:
            error = str(exc)
        frames.append(dict(sample_token=token, reference_boxes=len(pa[token]), candidate_boxes=len(pb[token]),
                           canonical_box_list_identical=clean.compact(pa[token]) == clean.compact(pb[token]),
                           original_gate_passed=not error, original_gate_error=error))
    paired = [r for r in pairs if r['status'] in ('within', 'outside')]
    metrics = {}
    for field, tol in clean.TOL.items():
        errors = np.array([r[field] for r in paired], dtype=float)
        metrics[field] = dict(tolerance=tol, matched_boxes=len(errors), exceeded=int(np.sum(errors > tol)),
                              median=float(np.median(errors)) if len(errors) else None,
                              p95=float(np.percentile(errors, 95)) if len(errors) else None,
                              maximum=float(np.max(errors)) if len(errors) else None)
    failed = sum(not f['original_gate_passed'] for f in frames)
    summary = dict(reference_frames=len(fa), candidate_frames=len(fb), common_frames=len(common),
                   candidate_prefix_allowed=subset, token_order_ok=order_ok, original_frame_gate_failed=failed,
                   input_log_hash_mismatches=sum(not r['identical'] for r in inputs),
                   box_status_counts=dict(Counter(r['status'] for r in pairs)), per_field=metrics,
                   reference_file_hashes=ha, candidate_file_hashes=hb, run_identity=identity,
                   all_compared_pass=bool(common and order_ok and not failed and all(v['identical'] for v in identity.values())),
                   input_evidence='Hashes of recorded input fields and software receipts. Raw bytes and model input tensors are not hashed by the smoke runner.',
                   reduction_evidence='OpenPCDet dynamic pillars use scatter_mean. Upstream implements mean with scatter_add_ and documents potential GPU floating-point reduction order variance. Prediction differences alone do not isolate this operator.',
                   sources=SOURCES)
    return summary, frames, inputs, pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ('reference', 'candidate'):
        parser.add_argument('--' + label, type=Path, required=True)
        parser.add_argument('--' + label + '-prefix', default='')
    parser.add_argument('--allow-candidate-prefix', action='store_true', help='Compare a shorter leading smoke run')
    parser.add_argument('--output', type=Path, required=True, help='New report directory')
    args = parser.parse_args(argv)
    reference = load_run(args.reference, args.reference_prefix)
    candidate = load_run(args.candidate, args.candidate_prefix)
    summary, frames, inputs, pairs = compare(reference, candidate, args.allow_candidate_prefix)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows, columns in (
        ('frames', frames, ('sample_token','reference_boxes','candidate_boxes','canonical_box_list_identical','original_gate_passed','original_gate_error')),
        ('input_hashes', inputs, ('sample_token','field','reference_sha256','candidate_sha256','identical')),
        ('boxes', pairs, ('sample_token','detection_name','attribute_name','reference_index','candidate_index','status', *WIDTH)),
    ):
        with (args.output / (name + '.csv')).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    summary.update(reference=str(args.reference), candidate=str(args.candidate), reference_prefix=args.reference_prefix,
                   candidate_prefix=args.candidate_prefix, diagnostic_sha256=digest(Path(__file__).read_bytes()),
                   clean_comparator_sha256=digest(Path(clean.__file__).read_bytes()))
    clean.frozen.write_json(args.output / 'summary.json', summary)
    print(json.dumps({k:summary[k] for k in ('common_frames', 'original_frame_gate_failed','input_log_hash_mismatches','box_status_counts','all_compared_pass')}))
    return 0 if summary['all_compared_pass'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
