"""Synthetic tests for the offline V5 TensorRT contract, requiring no ONNX/TRT installation."""
from argparse import Namespace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import benchmark_tensorrt_v5 as trt


def paired_receipts(root):
    root.mkdir()
    hashes = {}
    for i in range(150):
        scene = f'scene-{i:04d}'
        dest = root/'scenes'/scene
        dest.mkdir(parents=True)
        trt.frozen.write_json(dest/'receipt.json', {'test_scene':scene})
        hashes[scene] = trt.frozen.sha256(dest/'receipt.json')
    provenance = dict(clean_score_sha256='c'*64, pilot_manifest_sha256='d'*64)
    trt.frozen.write_json(root/'lock.json', dict(provenance,sensor_table_sha256={k:'a'*64 for k in trt.full.TABLES}))
    doc = dict(status='completed', scope='full', arms=list(trt.paired.MAIN), planned=6019, completed=6019,
               total_scenes=150, unattempted=0, failed_frames=0, clean_byte_matches=6019,
               gpu_execution=trt.paired.DETERMINISTIC,clean_prediction_origin='fresh_deterministic',
               deterministic_100_overlap=100, scene_sha256=hashes, lock_sha256=trt.frozen.sha256(root/'lock.json'),**provenance)
    trt.frozen.write_json(root/'summary.json',doc)
    return root


def scored_receipts(root, scores, clean_ap=.5003):
    from scripts import v5_paired_scores as sc
    scores.mkdir()
    run = trt.full.read_json(root/'summary.json')
    evaluation = {f'v1.0-trainval/{table}.json':'a'*64 for table in sc.EVAL_TABLES}
    evaluation.update({f'maps/{i:032x}.png':'b'*64 for i in range(4)})
    lock = dict(paired_summary_sha256=trt.frozen.sha256(root/'summary.json'),paired_lock_sha256=run['lock_sha256'],
                scope='full',audit={'checked_frames':6019,'checked_scenes':150},devkit_version='synthetic',
                scorer_sha256=trt.frozen.sha256(Path(sc.__file__)),clean_score_sha256=run['clean_score_sha256'],
                source_sha256={Path(m.__file__).name:trt.frozen.sha256(Path(m.__file__)) for m in (sc.sector,sc.det,sc.pilot,sc.base)},
                pilot_manifest_sha256=run['pilot_manifest_sha256'],
                evaluation_data={'metadata_receipt_sha256':'e'*64,'files':evaluation})
    trt.frozen.write_json(scores/'score_lock.json',lock)
    lock_sha = trt.frozen.sha256(scores/'score_lock.json')
    raw = dict(mean_ap=clean_ap,nd_score=.607,tp_errors={k:0.1 for k in sc.base.TP_NAMES},
               mean_dist_aps={k:clean_ap for k in sc.base.CLASSES})
    arms = {}
    for arm in trt.paired.MAIN:
        directory = scores/'arms'/arm
        (directory/'official').mkdir(parents=True)
        (directory/'sector').mkdir()
        trt.frozen.write_json(directory/'official'/'metrics_summary.json',raw)
        trt.frozen.write_json(directory/'export_receipt.json',dict(status='passed',sha256='f'*64,arm=arm,
                              meta=trt.paired.meta(arm),lock_sha256=run['lock_sha256'],sample_tokens=6019))
        for path in ('official/metrics_details.json','sector/sector_metrics.json','sector/matches.csv.gz',
                     'sector/class_thresholds.csv','sector/scene_metrics.csv','official_eval.log','sector_eval.log'):
            (directory/path).write_bytes(b'synthetic scoring artifact')
        trt.frozen.write_json(directory/'receipt.json',dict(arm=arm,score_lock_sha256=lock_sha,
                              predictions_sha256='f'*64,files=sc.file_hashes(directory)))
        arms[arm] = trt.frozen.sha256(directory/'receipt.json')
    tables = {}
    for name in ('paired_results.csv','class_metrics.csv','paired_deltas.csv','scene_comparisons.csv'):
        (scores/name).write_bytes(b'synthetic score table')
        tables[name] = trt.frozen.sha256(scores/name)
    trt.frozen.write_json(scores/'score_summary.json',dict(status='scored',scope='full',frames=6019,scenes=150,table_sha256=tables,
                          evaluation='official full val',score_lock_sha256=lock_sha,arm_receipt_sha256=arms,
                          deterministic_clean_official_alignment=sc.base.compact_metrics(raw)))


def test_independent_gate_hashes_all_arm_metrics_and_links_sensor_metadata(tmp_path):
    paired = paired_receipts(tmp_path/'paired')
    scores = tmp_path/'scores'
    scored_receipts(paired,scores)
    identity = trt.verify_scored_run(paired,scores)
    assert identity['paired_scores_sha256'] == trt.frozen.sha256(scores/'score_summary.json')
    assert len(identity['paired_arm_receipt_sha256']) == 5
    (scores/'arms'/trt.paired.MAIN[-1]/'sector'/'matches.csv.gz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed output'):
        trt.verify_scored_run(paired,scores)


@pytest.mark.parametrize('claim_passed',[False,True])
def test_clean_alignment_gate_recomputed_from_frozen_raw_metrics(tmp_path,claim_passed):
    root = paired_receipts(tmp_path/'paired')
    scores = tmp_path/'scores'
    scored_receipts(root,scores,clean_ap=.47)
    path = scores/'score_summary.json'
    report = trt.full.read_json(path)
    report['deterministic_clean_official_alignment']['admit_next_stage'] = claim_passed
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='alignment gate'):
        trt.verify_scored_run(root,scores)


def test_metadata_manifest_cannot_omit_an_evaluation_table(tmp_path):
    root = paired_receipts(tmp_path/'paired')
    scores = tmp_path/'scores'
    scored_receipts(root,scores)
    lock_path = scores/'score_lock.json'
    lock = trt.full.read_json(lock_path)
    del lock['evaluation_data']['files']['v1.0-trainval/sample_annotation.json']
    lock_path.write_text(json.dumps(lock))
    summary_path = scores/'score_summary.json'
    summary = trt.full.read_json(summary_path)
    summary['score_lock_sha256'] = trt.frozen.sha256(lock_path)
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError,match='Incomplete frozen'):
        trt.verify_scored_run(root,scores)


def test_full_five_arm_receipt_gate_rejects_tampering(tmp_path):
    root = paired_receipts(tmp_path/'paired')
    assert trt.require_paired(root) == trt.frozen.sha256(root/'summary.json')
    (root/'scenes'/'scene-0020'/'receipt.json').write_text('{}')
    with pytest.raises(ValueError, match='scene receipt'):
        trt.require_paired(root)


def test_stage_gate_blocks_even_before_importing_a_real_backend(tmp_path, monkeypatch):
    parent=tmp_path/'pilot'
    parent.mkdir()
    trt.frozen.write_json(parent/'summary.json', {'scope':'pilot'})
    monkeypatch.setattr(trt,'trt10',lambda:pytest.fail('Premature real TensorRT access'))
    with pytest.raises(ValueError,match='five-arm'):
        trt.main(['build','--paired-dir',str(parent),'--paired-scores-dir',str(tmp_path/'no_scores'),'--output',str(tmp_path/'blocked'),
                  '--export-dir',str(tmp_path/'unused'),'--precision','fp16'])
    assert json.loads((tmp_path/'blocked'/'receipt.json').read_text())['status'] == 'failed'


def test_blackwell_requires_supported_tensorrt_generation(monkeypatch):
    fake = SimpleNamespace(__version__='10.7.0')
    monkeypatch.setitem(sys.modules, 'tensorrt', fake)
    monkeypatch.setattr(trt, 'hardware', lambda: {'sm':[12,0]})
    with pytest.raises(NotImplementedError, match='Blackwell'):
        trt.trt10()
    fake.__version__='10.8.0'
    assert trt.trt10() is fake
    fake.__version__='11.0.0'
    with pytest.raises(NotImplementedError, match='10.x'):
        trt.trt10()


def test_synthetic_shared_backbone_and_task_heads_match_raw_decode_contract(monkeypatch):
    torch=pytest.importorskip('torch')
    nn=torch.nn
    class Backbone(nn.Module):
        def forward(self,b):
            return {'spatial_features_2d':b['spatial_features']+1}
    class Head(nn.Module):
        def __init__(self,i):
            super().__init__()
            self.i=i

        def forward(self,x):
            return {k:x+(i+10*self.i) for i,k in enumerate(trt.FIELDS)}
    model=nn.Module()
    model.backbone_2d=Backbone()
    model.dense_head=nn.Module()
    model.dense_head.shared_conv=nn.Identity()
    model.dense_head.heads_list=nn.ModuleList(Head(i) for i in range(6))
    bev=torch.ones(1,1,2,2)
    raw=trt.dense_wrapper(model)(bev)
    assert len(raw)==len(trt.NAMES)==36
    expected=[h(bev+1) for h in model.dense_head.heads_list]
    assert all(torch.equal(x,y) for x,y in zip(raw,trt.pack_heads(expected)))
    seen=[]
    def decode(batch_size, heads):
        seen.append(batch_size)
        assert all(torch.equal(x,y) for x,y in zip(trt.pack_heads(heads),raw))
        return ['official boxes']
    model.dense_head.generate_predicted_boxes=decode
    data=SimpleNamespace(generate_prediction_dicts=lambda batch,raw,labels:raw)
    fake=SimpleNamespace(transform_det_annos_to_nusc_annos=lambda boxes,index:{'results':{'a':boxes}})
    monkeypatch.setitem(sys.modules,'pcdet.datasets.nuscenes.nuscenes_utils',fake)
    assert trt.decode(model,data,['car'],None,{'batch_size':1,'metadata':[{'token':'a'}]},raw)==['official boxes']
    assert seen==[1]
    with pytest.raises(ValueError):
        trt.unpack_heads(raw[:-1])
    with pytest.raises(ValueError):
        trt.pack_heads([{'hm':bev}]*6)


def test_stats_and_preregistered_numerical_checks_are_element_weighted():
    groups=[trt.numerical([1.],[2.]),trt.numerical([3.,4.,0.],[3.,4.,0.])]
    metrics=trt.combine(groups)
    assert metrics['max_abs']==1 and metrics['mean_abs']==.25
    assert metrics['cosine']==pytest.approx(27/np.sqrt(26*29))
    limits={'max_abs':1.,'mean_abs':.25,'min_cosine':.9}
    assert trt.validate_limits({trt.TRT32:limits,trt.TRT16:limits})[trt.TRT16]==limits
    assert trt.within_limits(metrics,limits) and not trt.within_limits(metrics,dict(limits,max_abs=.99))
    assert trt.within_limits(metrics,None) is None
    assert not trt.within_limits(trt.combine([trt.numerical([0.],[0.])]),limits)
    with pytest.raises(ValueError):
        trt.numerical([0.],[float('nan')])
    with pytest.raises(ValueError):
        trt.numerical([[1.,2.]],[1.,2.])
    with pytest.raises(ValueError):
        trt.validate_limits({trt.TRT32:limits})


def test_whole_scene_accuracy_split_and_fixed_loop_length():
    scenes={f'scene-{i:02d}':[f'{i}/{j}' for j in range(40)] for i in reversed(range(20))}
    subset=trt.choose_subset(scenes)
    assert list(subset) == sorted(scenes)[:13] and sum(map(len,subset.values())) == 520
    assert all(subset[k]==scenes[k] for k in subset)
    assert trt.WARMUP==20 and trt.MEASURED==200
    samples=trt.statistics(np.arange(1,201))
    assert samples['p50']==100.5 and samples['fps']==pytest.approx(1000/100.5)
    with pytest.raises(ValueError):
        trt.statistics([1.]*199)
    with pytest.raises(ValueError):
        trt.choose_subset({'test':['one']})


def test_numeric_registration_and_two_sided_engineering_equivalence_have_explicit_states():
    metrics = {'max_abs':.1,'mean_abs':.02,'cosine':.98}
    limits = {'max_abs':.1,'mean_abs':.02,'min_cosine':.98}
    assert trt.numerical_assessment(None,limits)['status'] == 'not_assessed'
    assert trt.numerical_assessment(metrics,None) == dict(status='measured',measurement_status='measured',threshold_status='not_assessed')
    assert trt.numerical_assessment(dict(metrics,cosine=None),limits)['threshold_status'] == 'not_assessed'
    assert trt.numerical_assessment(dict(metrics,cosine=None,max_abs=.2),limits)['threshold_status'] == 'outside_threshold'
    assert trt.numerical_assessment(metrics,limits)['status'] == 'within_threshold'
    assert trt.numerical_assessment(dict(metrics,mean_abs=.03),limits)['status'] == 'outside_threshold'
    assert trt.fp16_equivalence(None,None)['status'] == 'not_assessed'
    assert trt.fp16_equivalence(.5,.5019)['status'] == 'within_threshold'
    for value in (.498,.502,.503):
        measured = trt.fp16_equivalence(.5,value)
        assert measured['measurement_status'] == 'measured' and measured['status'] == 'outside_threshold'
    with pytest.raises(ValueError):
        trt.fp16_equivalence(.5,np.nan)


def test_timing_summary_separates_component_and_end_to_end_and_rejects_hardware_mismatch(tmp_path):
    folders=[]
    for name,lat in ((trt.TORCH,(9,30)),(trt.TRT32,(6,25)),(trt.TRT16,(3,21))):
        folder=tmp_path/name
        folder.mkdir()
        record=dict(command='benchmark',status='completed',backend=name,gpu='synthetic-device',sm=[12,0],torch='example',
                    cuda='example',subset_sha256='subset',onnx_sha256='onnx',protocol_sha256='protocol',runner_sha256=trt.frozen.sha256(Path(trt.__file__)),
                    **dict.fromkeys(trt.SCORE_ID,'paired'),warmup=20,measured=200,
                    dense={'wall':{'p50':lat[0]}},end_to_end={'wall':{'p50':lat[1]}})
        trt.frozen.write_json(folder/'receipt.json',record)
        folders.append(folder)
    summary=dict.fromkeys(trt.SCORE_ID,'paired')
    trt.compare_timing(Namespace(runs=folders),summary)
    assert summary['median_wall_speedup'][trt.TRT16]=={'dense':3.0,'end_to_end':30/21}
    record['gpu']='different fake GPU'
    (folders[-1]/'receipt.json').write_text(json.dumps(record))
    with pytest.raises(ValueError,match='hardware'):
        trt.compare_timing(Namespace(runs=folders),summary)


def test_accuracy_uses_the_same_frozen_subset_for_every_backend(tmp_path, monkeypatch):
    from scripts import v5_paired_scores

    pred=tmp_path/'predictions'
    pred.mkdir()
    out=tmp_path/'score'
    out.mkdir()
    subset={'scene-0010':[f't{i}' for i in range(500)]}
    tokens=subset['scene-0010']
    trt.frozen.write_json(pred/'subset.json',subset)
    names=(trt.TORCH,trt.TRT32,trt.TRT16)
    hashes={}
    for n in names:
        output=pred/(n+'.json')
        trt.frozen.write_json(output,{'results':{t:[] for t in tokens}})
        hashes[n]=trt.frozen.sha256(output)
    scores=tmp_path/'full_scores'
    scores.mkdir()
    evaluation={'metadata_receipt_sha256':'m','files':{'synthetic':'table'}}
    trt.frozen.write_json(scores/'score_lock.json',{'evaluation_data':evaluation})
    identity=dict(paired_sha256='p',paired_scores_sha256='scores',paired_score_lock_sha256=trt.frozen.sha256(scores/'score_lock.json'),
                  evaluation_data_sha256=trt.sha(evaluation),evaluation_devkit_version='synthetic')
    graph = tmp_path/'graph'
    graph.mkdir()
    manifest=dict(onnx_sha256='model',protocol_sha256='protocol',runner_sha256=trt.frozen.sha256(Path(trt.__file__)),numeric_preregistration='not_registered',
                  numeric_limits=None,subset_sha256=trt.sha(subset))
    trt.frozen.write_json(graph/'receipt.json',manifest)
    monkeypatch.setattr(trt,'exported',lambda *_:manifest)
    monkeypatch.setattr(trt,'version',lambda _:'synthetic')
    def verify_metadata(dataroot, path, expected):
        assert dataroot==tmp_path/'no_data_read' and path==tmp_path/'ingress' and expected=='m'
        return evaluation
    monkeypatch.setattr(v5_paired_scores,'verify_scoring_metadata',verify_metadata)
    info=dict(identity,**manifest,status='completed',command='predict',gpu='synthetic',sm=[0,0],
              export_receipt_sha256=trt.frozen.sha256(graph/'receipt.json'),frames=500,predictions=hashes,
              raw_head_differences={n:{'max_abs':1,'mean_abs':.1,'cosine':.98} for n in names[1:]})
    info['numeric_limits']={}
    trt.frozen.write_json(pred/'receipt.json',info)
    monkeypatch.setitem(sys.modules,'nuscenes.utils.splits',SimpleNamespace(val=['scene-0010']))
    seen=[]
    def simulate_score(root,predictions,directory,scene_names):
        seen.append((predictions.stem,scene_names))
        directory.mkdir()
        trt.frozen.write_json(directory/'metrics_summary.json',{'mean_ap':0.499 if predictions.stem==trt.TRT16 else .5,'nd_score':.6})
        return 500
    monkeypatch.setattr(v5_paired_scores,'evaluate_official',simulate_score)
    receipt=identity.copy()
    args=Namespace(predictions_dir=pred,output=out,dataroot=tmp_path/'no_data_read',export_dir=graph,
                   paired_scores_dir=scores,metadata_receipt=tmp_path/'ingress')
    trt.score(args,receipt)
    assert seen==[(n,['scene-0010']) for n in names]
    assert receipt['delta_percentage_points'][trt.TRT16]['mAP']==pytest.approx(-.1)
    assert receipt['fp16_map_drop_under_0_2pp'] and receipt['gpu']=='synthetic'
    assert receipt['fp16_map_equivalence']['status']=='within_threshold'
    assert receipt['numerical_assessment'][trt.TRT16]['status']=='measured'
    assert receipt['numerical_assessment'][trt.ORT]['status']=='not_assessed'
    (pred/(trt.TORCH+'.json')).write_text('{}')
    with pytest.raises(ValueError,match='identity'):
        trt.score(args,identity.copy())
    monkeypatch.setattr(v5_paired_scores,'verify_scoring_metadata',lambda *_:{})
    with pytest.raises(ValueError,match='scoring metadata'):
        trt.score(args,identity.copy())
