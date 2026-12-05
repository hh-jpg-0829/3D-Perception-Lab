"""Synthetic fingerprints, graph hooks and cross-process receipt comparison."""
from argparse import Namespace
from contextlib import ExitStack
import hashlib
import io
import json

import numpy as np
import pytest

from scripts import v5_determinism_probe as probe


def test_bytes_include_dtype_shape_order_and_support_scalar_and_empty():
    torch = pytest.importorskip('torch')
    x = torch.tensor([1., 2., 4., 8.]).reshape(2,2)
    assert probe.fingerprint(x)['sha256'] == probe.fingerprint(x.clone())['sha256']
    assert probe.fingerprint(x) != probe.fingerprint(x.T)
    assert probe.fingerprint(x) != probe.fingerprint(x.flatten())
    assert probe.fingerprint(x) != probe.fingerprint(x.double())
    for item in (torch.empty(0), torch.tensor(1.), torch.tensor([1.], dtype=torch.bfloat16)):
        assert probe.fingerprint(item)['leaves']['[]']['nbytes'] == item.numel()*item.element_size()
    assert probe.fingerprint({'a':x, 'b':[x]}) == probe.fingerprint({'b':[x], 'a':x})


def test_actual_cpu_module_hooks_record_all_stages_without_changing_outputs():
    torch = pytest.importorskip('torch')
    nn = torch.nn

    class VFE(nn.Module):
        def __init__(self):
            super().__init__()
            self.pfn_layers = nn.ModuleList([nn.Identity()])

        def forward(self, b):
            b['pillar_features'] = self.pfn_layers[0](b['points'])
            b['voxel_coords'] = torch.arange(len(b['points']))
            return b

    class CopyField(nn.Module):
        def __init__(self, src, dst):
            super().__init__()
            self.src, self.dst = src, dst

        def forward(self, b):
            b[self.dst] = b[self.src]
            return b

    class Fake(nn.Module):
        def __init__(self):
            super().__init__()
            self.vfe = VFE()
            self.map_to_bev_module = CopyField('pillar_features','spatial_features')
            self.backbone_2d = CopyField('spatial_features','spatial_features_2d')
            self.dense_head = nn.Module()
            self.dense_head.heads_list = nn.ModuleList([nn.Identity() for _ in range(6)])

        def forward(self, batch):
            b = self.backbone_2d(self.map_to_bev_module(self.vfe(batch)))
            pred = [head(b['spatial_features_2d']) for head in self.dense_head.heads_list]
            return [{'pred_scores':pred[-1]}], {}

    model = Fake()
    batch = {'points': torch.arange(6,dtype=torch.float32)}
    ref, _ = model(batch.copy())
    stream = io.BytesIO()
    trace = probe.Trace(stream)
    with ExitStack() as stack:
        trace.attach(model, stack)
        trace.token='frame'
        trace.record('collated_points_cpu', batch['points'].numpy())
        trace.record('points_gpu', batch['points'])
        actual, _ = model(batch.copy())
    assert torch.equal(actual[0]['pred_scores'],ref[0]['pred_scores'])
    assert trace.completed == 1 and trace.steps == 0
    assert [json.loads(line)['stage'] for line in stream.getvalue().splitlines()] == list(probe.STAGES)
    # Removable hooks must not record a later forward.
    model(batch.copy())
    assert trace.completed == 1


def saved(directory, session, *, changed_stage=None, pass_number=1):
    (directory/'smoke').mkdir(parents=True)
    events = []
    for stage in probe.STAGES:
        leaves = {'[]': {'shape':[2],'dtype':'<f4','nbytes':8,
                         'sha256':'changed' if changed_stage == stage else 'same'}}
        events.append(dict(sample_token='one', stage=stage, leaves=leaves,
                           sha256=hashlib.sha256(probe.encode(leaves)).hexdigest()))
    payload = b''.join(probe.encode(row)+b'\n' for row in events)
    (directory/'layers.jsonl').write_bytes(payload)
    preds = probe.encode({'meta':{},'results':{'one':[]}})
    (directory/'smoke'/'smoke_predictions.json').write_bytes(preds)
    pred_hash = hashlib.sha256(preds).hexdigest()
    s = dict.fromkeys(('checkpoint_sha256','runner_sha256','config_sha256','effective_config_sha256',
                       'manifest_sha256','pcdet_source_manifest_sha256','base_seed','gpu','torch','cuda_runtime'), 'same')
    s.update(status='completed', completed=1, devkit_readback={'status':'passed','sha256':pred_hash})
    summary = probe.encode(s)
    (directory/'smoke'/'summary.json').write_bytes(summary)
    capture = dict.fromkeys(('probe_sha256','capture_mode','cudnn_version','torch_scatter','cublas_workspace',
                             'deterministic_algorithms','cudnn_deterministic','cudnn_benchmark'), 'same')
    capture.update(status='completed',completed=1,layers_sha256=hashlib.sha256(payload).hexdigest(),
                   process_uuid=session,pass_number=pass_number,prediction_sha256=pred_hash,
                   smoke_summary_sha256=hashlib.sha256(summary).hexdigest())
    probe.dump(directory/'capture.json',capture)
    return directory


def test_compare_distinguishes_first_divergence_and_processes(tmp_path):
    a=saved(tmp_path/'ref','A')
    b=saved(tmp_path/'other','B',changed_stage='vfe_output')
    out=tmp_path/'delta'
    assert probe.main(['compare','--reference',str(a),'--candidate',str(b),'--output',str(out)]) == 2
    doc=json.loads((out/'summary.json').read_bytes())
    assert doc['first_changed_stage_by_token'] == {'one':'vfe_output'}
    assert not doc['same_process'] and doc['complete_predictions_byte_identical']
    c=saved(tmp_path/'same_process','A',pass_number=2)
    assert probe.compare(Namespace(reference=a,candidate=c,output=tmp_path/'compare_same')) == 0
    assert json.loads((tmp_path/'compare_same'/'summary.json').read_bytes())['same_process']
    with pytest.raises(ValueError,match='distinct'):
        probe.compare(Namespace(reference=a,candidate=a,output=tmp_path/'bad'))


def test_tamper_detected_and_incomplete_captures_blocked(tmp_path):
    a=saved(tmp_path/'ref','A')
    (a/'layers.jsonl').write_bytes(b'')
    with pytest.raises(ValueError,match='checksum'):
        probe.read_capture(a)
    b=saved(tmp_path/'other','B')
    (b/'smoke'/'smoke_predictions.json').write_bytes(b'{}')
    with pytest.raises(ValueError,match='checksum'):
        probe.read_capture(b)
