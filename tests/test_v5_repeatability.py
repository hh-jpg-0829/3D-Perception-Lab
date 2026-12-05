import copy
import csv
import json

import pytest

from scripts import v5_repeatability as diag


def box(token, x=0, category='car', attr='moving'):
    return dict(sample_token=token, detection_name=category, attribute_name=attr,
                translation=[x, 0, 0], size=[2, 4, 1], rotation=[1, 0, 0, 0],
                velocity=[1, 0], detection_score=0.7)


def make_run(directory, results, *, seed=7, reader_index=0):
    directory.mkdir()
    def put(name, value):
        data = diag.clean.compact(value)
        (directory / name).write_bytes(data)
        return diag.digest(data)

    source_hash = put('pcdet_source_hashes.json', {'model.py':'sha'})
    put('weight_audit.json', {'valid':True})
    put('config_resolved.json', {'model':'synthetic'})
    prediction_hash = put('smoke_predictions.json', {'meta':diag.clean.frozen.SENSOR_FLAGS,'results':results})
    with (directory / 'frames.jsonl').open('wb') as stream:
        for token, boxes in results.items():
            frame = dict.fromkeys(diag.clean.INPUT_AUDIT, 1)
            frame.update(sample_token=token, seed=seed, scene_name='example', boxes=len(boxes),
                         reader_sweeps=[{'index':reader_index}], status='ok')
            stream.write(diag.clean.compact(frame) + b'\n')
    fields = dict.fromkeys(diag.IDENTITY,'same')
    fields.update(pcdet_source_manifest_sha256=source_hash, base_seed=seed, status='completed',
                  planned=len(results), completed=len(results), failed_frames=0, unattempted=0,
                  devkit_readback=dict(sample_tokens=len(results), boxes=sum(map(len,results.values())),
                                       status='passed', sha256=prediction_hash))
    put('summary.json', fields)
    return directory


def test_compare_pair_order_rotation_sign_and_existing_gate(tmp_path):
    original=[box('a', 15), box('a', 2)]
    reordered=copy.deepcopy(original[::-1])
    reordered[0]['rotation']=[-1, 0, 0, 0]
    reordered[1]['translation'][0] += .0005
    src=make_run(tmp_path/'src', {'a':original})
    dst=make_run(tmp_path/'dst', {'a':reordered})
    out=tmp_path/'report'
    assert diag.main(['--reference',str(src),'--candidate',str(dst),'--output',str(out)]) == 0
    summary=json.loads((out/'summary.json').read_text())
    assert summary['box_status_counts'] == {'within':2}
    assert summary['per_field']['rotation']['maximum'] == 0
    assert summary['per_field']['translation']['maximum'] == pytest.approx(.0005)
    assert summary['input_log_hash_mismatches'] == 0
    with (out/'input_hashes.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == len(diag.clean.INPUT_AUDIT)
    with pytest.raises(FileExistsError):
        diag.main(['--reference',str(src),'--candidate',str(dst),'--output',str(out)])


def test_wrong_attribute_missing_box_and_raw_score_violation_are_distinct(tmp_path):
    original=[box('a', 3), box('a', 7, attr='parked')]
    altered=[box('a', 3), box('a', 7, attr='stopped')]
    altered[0]['detection_score'] += .001
    a=diag.load_run(make_run(tmp_path/'src',{'a':original, 'b':[]}), '')
    b=diag.load_run(make_run(tmp_path/'dst',{'a':altered}), '')
    result, frames, _, _ = diag.compare(a,b,subset=True)
    assert result['box_status_counts'] == dict(outside=1, reference_only=1, candidate_only=1)
    assert result['per_field']['detection_score']['exceeded'] == 1
    assert result['token_order_ok'] and not result['all_compared_pass']
    assert result['original_frame_gate_failed'] == 1 and 'class/attribute' in frames[0]['original_gate_error']
    assert not diag.compare(a,b,subset=False)[0]['token_order_ok']


def test_input_or_identity_changes_fail_even_if_predictions_are_equal(tmp_path):
    results={'a':[]}
    a=diag.load_run(make_run(tmp_path/'src',results), '')
    b=diag.load_run(make_run(tmp_path/'dst',results, seed=9, reader_index=1), '')
    result, _, inputs, pairs = diag.compare(a,b,subset=False)
    assert {i['field'] for i in inputs if not i['identical']} == {'seed','reader_sweeps'}
    assert not result['all_compared_pass'] and result['original_frame_gate_failed'] == 1
    assert not result['run_identity']['base_seed']['identical'] and not pairs
    assert result['per_field']['rotation']['maximum'] is None


def test_nonempty_subset_requires_original_prefix_and_receipt_integrity(tmp_path):
    src=make_run(tmp_path/'src',{'a':[], 'b':[]})
    a=diag.load_run(src,'')
    b=diag.load_run(make_run(tmp_path/'dst',{'b':[]}), '')
    assert not diag.compare(a,b,subset=True)[0]['all_compared_pass']
    preds=src/'smoke_predictions.json'
    preds.write_bytes(preds.read_bytes()+b' ')
    with pytest.raises(ValueError, match='inconsistent'):
        diag.load_run(src, '')
