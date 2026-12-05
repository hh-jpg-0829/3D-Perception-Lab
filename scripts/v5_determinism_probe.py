"""Capture layer fingerprints of the frozen 10-sweep Pillar model or compare two captures.

Run capture in two separate Python invocations for cross-process verification.
--passes 2 rebuilds and reloads the frozen model twice in one process. Layer hooks
copy data to CPU and synchronize the GPU; these runs do not measure inference speed.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch
import uuid


FROZEN_SHA = '404926218e4930fb39cd599e1769fa850fa71c0b61b5d04f3f6aab6e2de2c925'
STAGES = ('collated_points_cpu', 'points_gpu', 'vfe_first_pfn_input', 'vfe_output',
          'bev_scatter', 'backbone_2d', *(f'dense_head_{i}' for i in range(6)), 'detector_output')


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def dump(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write('\n')


def fingerprint(value):
    """Hash exact logical C-order bytes; retain per-leaf dtype/shape for auditing."""
    import numpy as np
    import torch

    leaves = {}
    def visit(path, node):
        if isinstance(node, dict):
            for k in sorted(node):
                visit(path + [k], node[k])
        elif isinstance(node, (list, tuple)):
            for i, part in enumerate(node):
                visit(path + [i], part)
        else:
            if isinstance(node, torch.Tensor):
                t = node.detach().contiguous().cpu()
                shape, dtype = list(t.shape), str(t.dtype)
                raw = t.reshape(-1).view(torch.uint8).numpy()
            elif isinstance(node, np.ndarray) and not node.dtype.hasobject:
                shape, dtype = list(node.shape), node.dtype.str
                raw = np.ascontiguousarray(node).reshape(-1).view(np.uint8)
            else:
                raise TypeError(f'Expected a numeric tensor or ndarray at {path}')
            leaves[encode(path).decode()] = dict(shape=shape, dtype=dtype, nbytes=raw.nbytes,
                                                 sha256=hashlib.sha256(raw).hexdigest())
    visit([], value)
    if not leaves:
        raise ValueError('No tensors at capture point')
    return dict(leaves=leaves, sha256=hashlib.sha256(encode(leaves)).hexdigest())


class Trace:
    def __init__(self, stream):
        self.stream = stream
        self.token = None
        self.steps = 0
        self.completed = 0

    def record(self, stage, value):
        if not self.token or stage != STAGES[self.steps]:
            raise ValueError(f'Unexpected {stage} at step {self.steps} for {self.token}')
        event = dict(sample_token=self.token, stage=stage, **fingerprint(value))
        self.stream.write(encode(event) + b'\n')
        self.stream.flush()
        self.steps += 1
        if self.steps == len(STAGES):
            self.steps = 0
            self.completed += 1

    def attach(self, model, stack):
        def register(module, stage, select, *, before=False):
            if before:
                hook = module.register_forward_pre_hook(lambda m, args: self.record(stage, select(args)))
            else:
                hook = module.register_forward_hook(lambda m, args, out: self.record(stage, select(out)))
            stack.callback(hook.remove)

        register(model.vfe.pfn_layers[0], 'vfe_first_pfn_input', lambda args: args, before=True)
        register(model.vfe, 'vfe_output', lambda out: {k:out[k] for k in ('voxel_coords', 'pillar_features')})
        register(model.map_to_bev_module, 'bev_scatter', lambda out: out['spatial_features'])
        register(model.backbone_2d, 'backbone_2d', lambda out: out['spatial_features_2d'])
        if len(model.dense_head.heads_list) != 6:
            raise ValueError('Expected the six task heads of the frozen CenterPoint-Pillar config')
        for i, head in enumerate(model.dense_head.heads_list):
            register(head, f'dense_head_{i}', lambda out: out)
        register(model, 'detector_output', lambda out: out[0])


def capture(args):
    args.output.mkdir(parents=True, exist_ok=False)
    if 'torch' in sys.modules:
        raise RuntimeError('Start capture in a fresh Python interpreter to set cuBLAS before CUDA initialization')
    deterministic = args.mode == 'deterministic'
    if deterministic:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    root_receipt = dict(process_uuid=uuid.uuid4().hex, pid=os.getpid(), command=sys.argv,
                        capture_mode=args.mode, passes=args.passes, limit=args.limit, status='failed')
    try:
        import torch
        import torch_scatter
        import pcdet.models as models
        if __package__:
            from . import v5_centerpoint_smoke as frozen
        else:
            import v5_centerpoint_smoke as frozen
        if frozen.sha256(Path(frozen.__file__)) != FROZEN_SHA:
            raise ValueError('Adjacent smoke runner differs from the original frozen SHA-256')
        torch.use_deterministic_algorithms(deterministic, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = deterministic
        root_receipt.update(probe_sha256=frozen.sha256(Path(__file__)), runner_sha256=FROZEN_SHA,
                            torch=torch.__version__, cuda=torch.version.cuda,
                            cuda_device=torch.cuda.get_device_name(), torch_scatter=torch_scatter.__version__,
                            cudnn_version=torch.backends.cudnn.version(),
                            cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                            cudnn_deterministic=torch.backends.cudnn.deterministic,
                            cudnn_benchmark=torch.backends.cudnn.benchmark,
                            latency_usable_for_benchmark=False)
        for i in range(args.passes):
            directory = args.output / f'pass_{i+1:02d}'
            directory.mkdir()
            receipt = dict(root_receipt, pass_number=i+1, status='failed')
            try:
                with (directory / 'layers.jsonl').open('xb') as stream, ExitStack() as stack:
                    trace = Trace(stream)
                    original_build, original_load = models.build_network, models.load_data_to_gpu

                    def build(*a, **kw):
                        model = original_build(*a, **kw)
                        trace.attach(model, stack)
                        return model

                    def load(batch):
                        trace.token = batch['metadata'][0]['token']
                        trace.record('collated_points_cpu', batch['points'])
                        original_load(batch)
                        trace.record('points_gpu', batch['points'])

                    stack.enter_context(patch.object(models, 'build_network', build))
                    stack.enter_context(patch.object(models, 'load_data_to_gpu', load))
                    command = [str(frozen.__file__), '--output', str(directory/'smoke'), '--limit', str(args.limit)]
                    for flag in ('dataroot','metadata','anchors','tools_dir','checkpoint'):
                        value = getattr(args, flag)
                        if value is not None:
                            command.extend(['--'+flag.replace('_','-'), str(value)])
                    stack.enter_context(patch.object(sys, 'argv', command))
                    frozen.main()
                    if trace.completed != args.limit or trace.steps:
                        raise ValueError('Incomplete layer trace at end of successful inference')
                smoke = json.loads((directory/'smoke'/'summary.json').read_bytes())
                receipt.update(status='completed', completed=trace.completed,
                               layers_sha256=frozen.sha256(directory/'layers.jsonl'),
                               smoke_summary_sha256=frozen.sha256(directory/'smoke'/'summary.json'),
                               prediction_sha256=smoke['devkit_readback']['sha256'])
            except BaseException:
                receipt['traceback'] = traceback.format_exc()
                raise
            finally:
                dump(directory/'capture.json', receipt)
        root_receipt['status'] = 'completed'
    except BaseException:
        root_receipt['traceback'] = traceback.format_exc()
        raise
    finally:
        dump(args.output/'capture.json', root_receipt)


def read_capture(directory):
    receipt = json.loads((directory/'capture.json').read_bytes())
    payload = (directory/'layers.jsonl').read_bytes()
    if receipt['status'] != 'completed' or receipt['layers_sha256'] != hashlib.sha256(payload).hexdigest():
        raise ValueError('Capture incomplete or trace checksum mismatch')
    summary_bytes = (directory/'smoke'/'summary.json').read_bytes()
    if hashlib.sha256(summary_bytes).hexdigest() != receipt['smoke_summary_sha256']:
        raise ValueError('Smoke summary checksum mismatch')
    summary = json.loads(summary_bytes)
    if (summary['status'] != 'completed' or summary['devkit_readback']['status'] != 'passed'
            or receipt['prediction_sha256'] != summary['devkit_readback']['sha256']
            or hashlib.sha256((directory/'smoke'/'smoke_predictions.json').read_bytes()).hexdigest() != receipt['prediction_sha256']):
        raise ValueError('Smoke run or prediction checksum mismatch')
    events = [json.loads(line) for line in payload.splitlines()]
    if len(events) != len(STAGES)*receipt['completed'] or receipt['completed'] != summary['completed']:
        raise ValueError('Incomplete stage list')
    seen = set()
    for i, event in enumerate(events):
        if (event['stage'] != STAGES[i % len(STAGES)] or
                (i % len(STAGES) and event['sample_token'] != events[i-1]['sample_token']) or
                (i % len(STAGES) == 0 and event['sample_token'] in seen) or
                hashlib.sha256(encode(event['leaves'])).hexdigest() != event['sha256']):
            raise ValueError('Invalid stage order, frame identity or fingerprint')
        seen.add(event['sample_token'])
    return receipt, summary, events


def compare(args):
    a, sa, av = read_capture(args.reference)
    b, sb, bv = read_capture(args.candidate)
    if args.reference.resolve() == args.candidate.resolve() or (a['process_uuid'],a['pass_number']) == (b['process_uuid'],b['pass_number']):
        raise ValueError('Expected two distinct captures')
    if len(av) != len(bv) or any((x['sample_token'], x['stage']) != (y['sample_token'], y['stage']) for x,y in zip(av,bv)):
        raise ValueError('Differing frame order or stage count')
    identity_keys = ('checkpoint_sha256','runner_sha256','config_sha256','effective_config_sha256',
                     'manifest_sha256','pcdet_source_manifest_sha256','base_seed','gpu','torch','cuda_runtime')
    identity_mismatch = [k for k in identity_keys if sa[k] != sb[k]]
    settings = ('probe_sha256','capture_mode','cudnn_version','torch_scatter','cublas_workspace',
                'deterministic_algorithms','cudnn_deterministic','cudnn_benchmark')
    identity_mismatch += [k for k in settings if a[k] != b[k]]
    first = {}
    details = []
    for x, y in zip(av, bv):
        if x['sha256'] == y['sha256']:
            continue
        token = x['sample_token']
        first.setdefault(token, x['stage'])
        keys = x['leaves'].keys() | y['leaves'].keys()
        changed = [k for k in sorted(keys) if x['leaves'].get(k) != y['leaves'].get(k)]
        details.append(dict(sample_token=token, stage=x['stage'], differing_leaves=changed,
                            reference_sha256=x['sha256'], candidate_sha256=y['sha256']))
    summary = dict(reference=str(args.reference), candidate=str(args.candidate), frames=a['completed'],
                   same_process=a['process_uuid'] == b['process_uuid'], identity_mismatch=identity_mismatch,
                   first_changed_stage_by_token=first, first_changed_stage_counts=dict(Counter(first.values())),
                   frames_with_all_stage_bytes_equal=a['completed']-len(first),
                   complete_predictions_byte_identical=a['prediction_sha256'] == b['prediction_sha256'],
                   passed=not first and not identity_mismatch and a['prediction_sha256'] == b['prediction_sha256'],
                   interpretation='First different captured boundary; no causal claim about a specific operator.')
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output/'differences.json', details)
    dump(args.output/'summary.json', summary)
    print(json.dumps(summary))
    return 0 if summary['passed'] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    cap = commands.add_parser('capture')
    for flag in ('dataroot','metadata','anchors','tools-dir','checkpoint','output'):
        cap.add_argument('--'+flag, required=flag != 'metadata', type=Path)
    cap.add_argument('--limit', type=int, choices=range(1,101), metavar='1..100', default=1)
    cap.add_argument('--passes', type=int, choices=(1,2), default=1)
    cap.add_argument('--mode', choices=('deterministic','stock'), default='deterministic')
    diff = commands.add_parser('compare')
    for flag in ('reference','candidate','output'):
        diff.add_argument('--'+flag, required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'capture':
        capture(args)
        return 0
    return compare(args)


if __name__ == '__main__':
    raise SystemExit(main())
