"""V5 batch-one dense CenterPoint deployment. Use a fresh directory for each command.

Workflow: export, build (fp32 and fp16), benchmark (one process per backend),
predict (shared observed BEV), score (separate GT-only process), compare-timing.
The full 150-scene, five-arm run must precede all real deployment commands.
TensorRT 10.x with CUDA 12 and optional ONNX Runtime CUDA are supported here.
"""
import argparse
import csv
from decimal import Decimal
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter

import numpy as np

if __package__:
    from . import v5_fullval_clean as full
    from . import v5_paired_detector as paired
else:
    import v5_fullval_clean as full
    import v5_paired_detector as paired


frozen = full.frozen
FIELDS = ('hm', 'center', 'center_z', 'dim', 'rot', 'vel')
NAMES = tuple(f'head{head}_{field}' for head in range(6) for field in FIELDS)
TORCH, TRT32, TRT16, ORT = 'pytorch_fp32', 'trt_fp32', 'trt_fp16', 'ort_cuda'
BACKENDS = (TORCH, TRT32, TRT16, ORT)
SHAPE = (1, 64, 512, 512)
WARMUP, MEASURED = 20, 200
SCORE_ID = ('paired_sha256','paired_scores_sha256','paired_score_lock_sha256','evaluation_data_sha256')
EQUIVALENCE = {'metric':'signed FP16 minus PyTorch mAP in percentage points',
               'criterion':'absolute delta strictly below tolerance', 'tolerance_pp':0.2,
               'scope':'engineering tolerance on the frozen subset; no statistical equivalence test'}


def sha(value):
    return hashlib.sha256(full.compact(value)).hexdigest()


def require_paired(root):
    summary = full.read_json(root/'summary.json')
    expected = dict(status='completed', scope='full', arms=list(paired.MAIN), planned=6019,
                    completed=6019, total_scenes=150, unattempted=0, failed_frames=0, clean_byte_matches=6019,
                    gpu_execution=paired.DETERMINISTIC, clean_prediction_origin='fresh_deterministic', deterministic_100_overlap=100)
    if any(summary.get(k) != v for k,v in expected.items()) or len(summary['scene_sha256']) != 150:
        raise ValueError('Deployment requires the completed 150-scene / 6019-token five-arm run')
    if frozen.sha256(root/'lock.json') != summary['lock_sha256']:
        raise ValueError('Modified five-arm lock')
    for name, digest in summary['scene_sha256'].items():
        if not name.startswith('scene-') or not name[6:].isdigit() or frozen.sha256(root/'scenes'/name/'receipt.json') != digest:
            raise ValueError(f'Invalid five-arm scene receipt: {name}')
    return frozen.sha256(root/'summary.json')


def verify_scored_run(root, scores):
    """File-audit process only; the detector receives hashes, never row-level scoring material."""
    if __package__:
        from . import v5_paired_scores as sc
    else:
        import v5_paired_scores as sc
    run = full.read_json(root/'summary.json')
    paired_sha = require_paired(root)
    plock = full.read_json(root/'lock.json')
    report = full.read_json(scores/'score_summary.json')
    lock = full.read_json(scores/'score_lock.json')
    lock_sha = frozen.sha256(scores/'score_lock.json')
    sources = {Path(m.__file__).name:frozen.sha256(Path(m.__file__)) for m in (sc.sector,sc.det,sc.pilot,sc.base)}
    if ((report['status'],report['scope'],report['frames'],report['scenes'],report['evaluation']) !=
            ('scored','full',6019,150,'official full val') or report['score_lock_sha256'] != lock_sha
            or set(report['arm_receipt_sha256']) != set(paired.MAIN)
            or lock['scope'] != 'full' or lock['paired_summary_sha256'] != paired_sha
            or lock['paired_lock_sha256'] != run['lock_sha256'] or lock['audit']['checked_frames'] != 6019
            or lock['audit']['checked_scenes'] != 150 or not lock.get('devkit_version')
            or lock['scorer_sha256'] != frozen.sha256(Path(sc.__file__))
            or lock['source_sha256'] != sources
            or any(lock[k] != run[k] or lock[k] != plock[k] for k in ('clean_score_sha256','pilot_manifest_sha256'))):
        raise ValueError('Full five-arm score lock, scope or sample coverage differs from inference')
    tables = ('paired_results.csv','class_metrics.csv','paired_deltas.csv','scene_comparisons.csv')
    if report['table_sha256'] != {k:frozen.sha256(scores/k) for k in tables}:
        raise ValueError('Full five-arm score tables changed after scoring')
    evaluation = lock['evaluation_data']
    tables = {f'v1.0-trainval/{k}.json' for k in sc.EVAL_TABLES}
    maps = set(evaluation['files']) - tables
    if (not tables <= evaluation['files'].keys() or len(maps) != 4 or
            any(not re.fullmatch(r'maps/[0-9a-f]{32}\.png',m) for m in maps) or
            any(not re.fullmatch('[0-9a-f]{64}',v) for v in [evaluation['metadata_receipt_sha256'],*evaluation['files'].values()])):
        raise ValueError('Incomplete frozen full scoring metadata manifest')
    if any(evaluation['files'].get(f'v1.0-trainval/{k}.json') != plock['sensor_table_sha256'].get(k)
           or not plock['sensor_table_sha256'].get(k) for k in full.TABLES):
        raise ValueError('Scoring metadata differs from paired sensor inputs')
    for arm in paired.MAIN:
        directory = scores/'arms'/arm
        arm_receipt = full.read_json(directory/'receipt.json')
        export_receipt = full.read_json(directory/'export_receipt.json')
        if (frozen.sha256(directory/'receipt.json') != report['arm_receipt_sha256'][arm]
                or arm_receipt != dict(arm=arm, score_lock_sha256=lock_sha, predictions_sha256=export_receipt['sha256'],
                                       files=sc.file_hashes(directory))
                or (export_receipt['status'],export_receipt['sample_tokens'],export_receipt['arm'],export_receipt['meta']) !=
                   ('passed',6019,arm,paired.meta(arm)) or export_receipt['lock_sha256'] != run['lock_sha256']):
            raise ValueError(f'Invalid full score receipt or changed output for {arm}')
    raw = full.read_json(scores/'arms'/'Clean'/'official'/'metrics_summary.json')
    admission = sc.base.compact_metrics(raw)
    if admission != report['deterministic_clean_official_alignment'] or admission['admit_next_stage'] is not True:
        raise ValueError('Fresh deterministic Clean official metrics do not pass the frozen alignment gate')
    return dict(paired_sha256=paired_sha, paired_scores_sha256=frozen.sha256(scores/'score_summary.json'),
                paired_score_lock_sha256=lock_sha, evaluation_data_sha256=sha(evaluation),
                paired_arm_receipt_sha256=report['arm_receipt_sha256'], evaluation_devkit_version=lock['devkit_version'])


def score_identity_matches(left, right):
    return all(left[k] == right[k] for k in SCORE_ID)


def verify_sensor_tables(args):
    metadata = args.metadata or args.dataroot/frozen.VERSION
    lock = full.read_json(args.paired_dir/'lock.json')
    expected = lock['sensor_table_sha256']
    if {k:frozen.sha256(metadata/(k+'.json')) for k in full.TABLES} != expected:
        raise ValueError('Deployment inference sensor/pose metadata changed')
    if frozen.sha256(args.smoke/'summary.json') != lock['smoke_summary_sha256']:
        raise ValueError('Deployment smoke differs from the frozen full inference run')


def choose_subset(scenes, minimum=500):
    selected = {}
    count = 0
    for scene in sorted(scenes):
        selected[scene] = list(scenes[scene])
        count += len(scenes[scene])
        if count >= minimum:
            break
    tokens = [t for values in selected.values() for t in values]
    if count < minimum or len(set(tokens)) != count:
        raise ValueError('Insufficient or duplicated complete-scene tokens')
    return selected


def pack_heads(heads):
    if len(heads) != 6 or any(set(head) != set(FIELDS) for head in heads):
        raise ValueError('Expected six official CenterPoint heads with heatmap, box and velocity channels')
    return tuple(head[k] for head in heads for k in FIELDS)


def unpack_heads(values):
    if len(values) != len(NAMES):
        raise ValueError('Incomplete raw head outputs')
    return [dict(zip(FIELDS, values[i:i+len(FIELDS)])) for i in range(0,len(NAMES),len(FIELDS))]


def dense_wrapper(model):
    import torch
    class Dense(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = model.backbone_2d
            self.shared = model.dense_head.shared_conv
            self.heads = model.dense_head.heads_list

        def forward(self, spatial_features):
            y = self.backbone({'spatial_features':spatial_features})['spatial_features_2d']
            x = self.shared(y)
            return pack_heads([head(x) for head in self.heads])
    return Dense().eval()


def hardware():
    import torch
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return dict(gpu=p.name, sm=[p.major,p.minor], device_memory_bytes=p.total_memory,
                torch=str(torch.__version__), cuda=torch.version.cuda)


def context(args):
    import torch
    from nuscenes.utils.geometry_utils import transform_matrix
    from nuscenes.utils.splits import val
    from pyquaternion import Quaternion

    index = full.FullIndex(args.dataroot.resolve(), args.metadata or args.dataroot/frozen.VERSION, val)
    subset = choose_subset(index.scenes)
    smoke, _, _ = full.smoke_reference(args.smoke, [t for group in index.scenes.values() for t in group])
    model, data, labels = full.setup(args,index,smoke)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pose = lambda r, inv: transform_matrix(r['translation'],Quaternion(r['rotation']),inverse=inv)
    data.infos = [frozen.make_info(index,{'sample_token':t},pose) for v in subset.values() for t in v]
    return model, data, labels, index, smoke['base_seed'], subset


def export(args, receipt):
    import onnx
    import torch
    limits = validate_limits(full.read_json(args.numeric_limits)) if args.numeric_limits else None
    protocol = dict(numeric_limits=limits, source_sha256=frozen.sha256(args.numeric_limits) if args.numeric_limits else None,
                    numeric_preregistration='registered' if limits else 'not_registered', fp16_map_equivalence=EQUIVALENCE)
    frozen.write_json(args.output/'acceptance_protocol.json',protocol)
    receipt.update(numeric_preregistration=protocol['numeric_preregistration'],
                   protocol_sha256=frozen.sha256(args.output/'acceptance_protocol.json'))
    model, data, _, _, seed, scenes = context(args)
    dense = dense_wrapper(model)
    path = args.output/'centerpoint_dense.onnx'
    with torch.inference_mode():
        batch, observed = prepare_frame(model,data,0,seed)
        reference = model.backbone_2d(dict(batch,spatial_features=observed))
        model.dense_head(reference)
        expected = pack_heads(model.dense_head.forward_ret_dict['pred_dicts'])
        outputs = dense(observed)
        if not all(torch.equal(x,y) for x,y in zip(outputs,expected,strict=True)):
            raise ValueError('PyTorch export wrapper differs from the original raw CenterHead outputs')
        shapes = [list(x.shape) for x in outputs]
        torch.onnx.export(dense,(observed,),str(path),opset_version=17,dynamo=False,external_data=False,
                          input_names=['spatial_features'],output_names=list(NAMES))
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    if [n.name for n in graph.graph.input] != ['spatial_features'] or [n.name for n in graph.graph.output] != list(NAMES):
        raise ValueError('Exported graph interface differs')
    frozen.write_json(args.output/'subset.json',scenes)
    receipt.update(onnx_sha256=frozen.sha256(path), checkpoint_sha256=frozen.PILLAR_WEIGHT_SHA256,
                   config_sha256=frozen.PILLAR_CONFIG_SHA256, input_shape=SHAPE, input_name='spatial_features',
                   output_names=NAMES, output_shapes=shapes, io_dtype='float32', subset_sha256=sha(scenes),
                   opset=17, onnx_version=onnx.__version__, raw_head_parity_sample=data.infos[0]['token'],
                   numeric_limits=limits, **hardware())


def exported(directory, receipt):
    report = full.read_json(directory/'receipt.json')
    protocol = full.read_json(directory/'acceptance_protocol.json')
    if (report['status'] != 'completed' or report['command'] != 'export' or not score_identity_matches(report,receipt)
            or report['runner_sha256'] != frozen.sha256(Path(__file__))
            or report['checkpoint_sha256'] != frozen.PILLAR_WEIGHT_SHA256 or report['config_sha256'] != frozen.PILLAR_CONFIG_SHA256
            or report['protocol_sha256'] != frozen.sha256(directory/'acceptance_protocol.json')
            or protocol['numeric_limits'] != report['numeric_limits'] or protocol['fp16_map_equivalence'] != EQUIVALENCE
            or report['numeric_preregistration'] != protocol['numeric_preregistration']
            or protocol['numeric_preregistration'] != ('registered' if protocol['numeric_limits'] else 'not_registered')
            or report['onnx_sha256'] != frozen.sha256(directory/'centerpoint_dense.onnx')
            or tuple(report['output_names']) != NAMES or tuple(report['input_shape']) != SHAPE
            or sha(full.read_json(directory/'subset.json')) != report['subset_sha256']):
        raise ValueError('Export evidence no longer matches frozen graph, subset or completed project stage')
    return report


def trt10():
    import tensorrt as trt
    major, minor = (int(v) for v in trt.__version__.split('.')[:2])
    if major != 10:
        raise NotImplementedError(f'This builder/runtime requires TensorRT 10.x, detected {trt.__version__}')
    if hardware()['sm'][0] >= 12 and minor < 8:
        raise NotImplementedError('GeForce Blackwell support requires TensorRT 10.8 or later')
    return trt


def build(args, receipt):
    manifest = exported(args.export_dir, receipt)
    trt = trt10()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # Explicit batch is mandatory in TensorRT 10.
    parser = trt.OnnxParser(network,logger)
    if not parser.parse((args.export_dir/'centerpoint_dense.onnx').read_bytes()):
        raise ValueError('ONNX parser: '+' | '.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    cfg.clear_flag(trt.BuilderFlag.TF32)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if args.precision == 'fp16':
        if not builder.platform_has_fast_fp16:
            raise NotImplementedError('GPU lacks accelerated FP16 according to TensorRT')
        cfg.set_flag(trt.BuilderFlag.FP16)
    serialized = builder.build_serialized_network(network,cfg)
    if serialized is None:
        raise RuntimeError('TensorRT failed to build the dense engine')
    path = args.output/'dense.plan'
    path.write_bytes(bytes(serialized))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(bytes(serialized))
    if engine is None:
        raise RuntimeError('Built engine failed to deserialize')
    inspector = engine.create_engine_inspector()
    (args.output/'engine_layers.json').write_text(inspector.get_engine_information(trt.LayerInformationFormat.JSON),encoding='utf8')
    receipt.update(precision=args.precision, precision_policy='FP16-enabled with FP32 I/O and per-layer fallback' if args.precision == 'fp16' else 'FP32 with TF32 disabled',
                   onnx_sha256=manifest['onnx_sha256'], export_receipt_sha256=frozen.sha256(args.export_dir/'receipt.json'),
                   tensorrt_version=trt.__version__, engine_sha256=frozen.sha256(path), **hardware())


def backend(name, args, model, manifest):
    import torch
    if name == TORCH:
        return dense_wrapper(model)
    shapes = manifest['output_shapes']
    if name == ORT:
        import onnxruntime as ort
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise NotImplementedError('ONNX Runtime CUDAExecutionProvider unavailable')
        opts = ort.SessionOptions()
        opts.add_session_config_entry('session.disable_cpu_ep_fallback','1')
        providers = [('CUDAExecutionProvider',{'device_id':torch.cuda.current_device(),'use_tf32':'0',
                      'user_compute_stream':str(torch.cuda.current_stream().cuda_stream)})]
        session = ort.InferenceSession(str(args.export_dir/'centerpoint_dense.onnx'),opts,providers=providers)
        if session.get_providers()[0] != 'CUDAExecutionProvider':
            raise RuntimeError('ONNX Runtime did not activate CUDA')
        def predict_ort(x):
            x = x.contiguous()
            binding = session.io_binding()
            device = x.device.index
            binding.bind_input('spatial_features','cuda',device,np.float32,tuple(x.shape),x.data_ptr())
            outputs = [torch.empty(s,dtype=torch.float32,device=x.device) for s in shapes]
            for key, t in zip(NAMES,outputs):
                binding.bind_output(key,'cuda',device,np.float32,tuple(t.shape),t.data_ptr())
            session.run_with_iobinding(binding)
            return tuple(outputs)
        return predict_ort
    trt = trt10()
    directory = getattr(args,name)
    if directory is None:
        raise ValueError(f'Missing engine directory for {name}')
    info = full.read_json(directory/'receipt.json')
    path = directory/'dense.plan'
    if (info['status'] != 'completed' or info['precision'] != name.removeprefix('trt_') or info['command'] != 'build'
            or info['gpu'] != hardware()['gpu'] or info['sm'] != hardware()['sm'] or info['tensorrt_version'] != trt.__version__
            or info['onnx_sha256'] != manifest['onnx_sha256'] or not score_identity_matches(info,manifest)
            or info['export_receipt_sha256'] != frozen.sha256(args.export_dir/'receipt.json')
            or info['runner_sha256'] != manifest['runner_sha256']
            or info['engine_sha256'] != frozen.sha256(path)):
        raise ValueError(f'{name} engine/device/frozen export identity mismatch')
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    if engine is None:
        raise RuntimeError('TensorRT engine could not deserialize')
    ctx = engine.create_execution_context()
    io_names = {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)}
    if io_names != {'spatial_features',*NAMES}:
        raise ValueError('TensorRT engine exposes different output names')
    for key, shape in zip(('spatial_features',*NAMES),(SHAPE,*shapes)):
        if tuple(engine.get_tensor_shape(key)) != tuple(shape) or engine.get_tensor_dtype(key) != trt.float32:
            raise ValueError(f'TensorRT engine shape/dtype mismatch for {key}')

    def predict_trt(x):
        x = x.contiguous()
        if tuple(x.shape) != SHAPE or x.dtype != torch.float32:
            raise ValueError('Input differs from static TensorRT shape or dtype')
        # Keep runtime, engine and logger alive for the whole context lifetime.
        _ = (runtime, engine, logger)
        outputs = [torch.empty(s,device=x.device,dtype=torch.float32) for s in shapes]
        for key, t in zip(('spatial_features',*NAMES),(x,*outputs)):
            if not ctx.set_tensor_address(key,t.data_ptr()):
                raise RuntimeError(f'Cannot bind {key}')
        if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT execute_async_v3 failed')
        return tuple(outputs)
    return predict_trt


def prepare_frame(model, data, i, seed):
    import torch
    from pcdet.models import load_data_to_gpu
    seed = frozen.seed_for_token(data.infos[i]['token'],seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    batch = data.collate_batch([data[i]])
    load_data_to_gpu(batch)
    bev = model.map_to_bev_module(model.vfe(batch))['spatial_features'].contiguous()
    if tuple(bev.shape) != SHAPE or bev.dtype != torch.float32:
        raise ValueError('Unexpected observed BEV tensor geometry or dtype')
    return batch, bev


def decode(model, data, labels, index, batch, raw):
    from pcdet.datasets.nuscenes.nuscenes_utils import transform_det_annos_to_nusc_annos
    predictions = model.dense_head.generate_predicted_boxes(batch['batch_size'], unpack_heads(raw))
    ann = data.generate_prediction_dicts(batch,predictions,labels)
    token = batch['metadata'][0]['token']
    return transform_det_annos_to_nusc_annos(ann,index)['results'][token]


def statistics(samples):
    v = np.asarray(samples,dtype=np.float64)
    if v.ndim != 1 or len(v) != MEASURED or not np.isfinite(v).all() or np.min(v) <= 0:
        raise ValueError(f'Expected exactly {MEASURED} finite positive durations')
    return dict(mean=float(v.mean()), p50=float(np.median(v)), p95=float(np.percentile(v,95)), fps=1000/float(v.mean()))


def timing(fn):
    import torch
    for i in range(WARMUP):
        fn(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    device=torch.cuda.current_device()
    stop=Event()
    usage=[]
    def sample():
        while True:
            free,total = torch.cuda.mem_get_info(device)
            usage.append(total-free)
            if stop.wait(.01):
                break
    watcher=Thread(target=sample,daemon=True)
    watcher.start()
    rows=[]
    start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    try:
        for i in range(WARMUP,WARMUP+MEASURED):
            watch = perf_counter()
            start.record()
            fn(i)
            end.record()
            end.synchronize()
            rows.append(dict(index=i, wall_ms=1000*(perf_counter()-watch), cuda_span_ms=start.elapsed_time(end)))
    finally:
        stop.set()
        watcher.join()
    return dict(wall=statistics([r['wall_ms'] for r in rows]),cuda_span=statistics([r['cuda_span_ms'] for r in rows]),
                torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                torch_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                sampled_device_used_peak_mib=max(usage)/2**20), rows


def write_csv(path, rows):
    with path.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


def benchmark(args, receipt):
    import torch
    manifest=exported(args.export_dir,receipt)
    model,data,labels,index,seed,scenes=context(args)
    if sha(scenes) != manifest['subset_sha256']:
        raise ValueError('Timing subset differs from frozen export')
    run=backend(args.backend,args,model,manifest)
    with torch.inference_mode():
        _, static=prepare_frame(model,data,0,seed)
        dense, rows=timing(lambda i:run(static))
        write_csv(args.output/'dense_timing.csv',rows)
        del static
        def end_to_end(i):
            batch,bev=prepare_frame(model,data,i,seed)
            decode(model,data,labels,index,batch,run(bev))
        e2e,rows=timing(end_to_end)
    for row in rows:
        row['sample_token']=data.infos[row['index']]['token']
    write_csv(args.output/'end_to_end_timing.csv',rows)
    receipt.update(backend=args.backend,warmup=WARMUP,measured=MEASURED,dense=dense,end_to_end=e2e,
                   subset_sha256=sha(scenes),onnx_sha256=manifest['onnx_sha256'],protocol_sha256=manifest['protocol_sha256'],
                   timing_scope='Dense repeats one observed resident BEV. End-to-end reads successive raw 10-sweep frames through global box export; filesystem cache unrestricted. GPU event span may include CPU submission gaps.',
                   memory_scope='All hybrid backends keep the original PyTorch detector resident. PyTorch allocator peaks plus device-wide use sampled every 10 ms; device samples include external allocations and other processes.',**hardware())


def numerical(a,b):
    """Element-weighted metrics for raw CPU tensors sharing shape and declared head name."""
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Different output shapes or nonfinite model values')
    a,b=a.ravel(),b.ravel(); delta=np.abs(a-b)
    return dict(elements=len(a),max_abs=float(delta.max()),sum_abs=float(delta.sum()),
                dot=float(np.einsum('i,i',a,b)),norm_a2=float(np.einsum('i,i',a,a)),norm_b2=float(np.einsum('i,i',b,b)))


def combine(stats):
    n=sum(s['elements'] for s in stats); x=sum(s['norm_a2'] for s in stats); y=sum(s['norm_b2'] for s in stats)
    return dict(elements=n,max_abs=max(s['max_abs'] for s in stats),mean_abs=sum(s['sum_abs'] for s in stats)/n,
                cosine=sum(s['dot'] for s in stats)/np.sqrt(x*y) if x and y else None)


def validate_limits(limits):
    if not {TRT32,TRT16} <= set(limits) <= {TRT32,TRT16,ORT}:
        raise ValueError('Declare limits for both TensorRT precisions and optionally ORT')
    for row in limits.values():
        if (set(row) != {'max_abs','mean_abs','min_cosine'} or not np.isfinite(list(row.values())).all()
                or min(row['max_abs'],row['mean_abs']) < 0 or not -1 <= row['min_cosine'] <= 1):
            raise ValueError('Invalid deployment numerical limits')
    return limits


def within_limits(metrics, limits):
    if limits is None:
        return None
    return bool(metrics['cosine'] is not None and metrics['max_abs'] <= limits['max_abs']
                and metrics['mean_abs'] <= limits['mean_abs'] and metrics['cosine'] >= limits['min_cosine'])


def numerical_assessment(metrics, limits):
    if metrics is None:
        return dict(measurement_status='not_assessed', threshold_status='not_assessed', status='not_assessed')
    status = 'not_assessed'
    if limits is not None:
        if metrics['max_abs'] > limits['max_abs'] or metrics['mean_abs'] > limits['mean_abs']:
            status = 'outside_threshold'
        elif metrics['cosine'] is not None:
            status = 'within_threshold' if within_limits(metrics,limits) else 'outside_threshold'
    return dict(measurement_status='measured', threshold_status=status,
                status='measured' if status == 'not_assessed' else status)


def fp16_equivalence(torch_map, fp16_map):
    if torch_map is None or fp16_map is None:
        return dict(EQUIVALENCE, measurement_status='not_assessed',status='not_assessed',signed_delta_pp=None,absolute_delta_pp=None)
    if any(not 0 <= v <= 1 for v in (torch_map,fp16_map)):
        raise ValueError('Expected finite devkit mAP fractions')
    delta = 100*(Decimal(str(fp16_map))-Decimal(str(torch_map)))
    status = 'within_threshold' if abs(delta) < Decimal(str(EQUIVALENCE['tolerance_pp'])) else 'outside_threshold'
    return dict(EQUIVALENCE, measurement_status='measured',status=status,signed_delta_pp=float(delta),absolute_delta_pp=float(abs(delta)))


def predict(args,receipt):
    import torch
    manifest=exported(args.export_dir,receipt)
    model,data,labels,index,seed,scenes=context(args)
    if sha(scenes) != manifest['subset_sha256']:
        raise ValueError('Accuracy roster differs from export')
    frozen.write_json(args.output/'subset.json',scenes)
    names=[TORCH,TRT32,TRT16]+([ORT] if args.include_ort else [])
    backends={n:backend(n,args,model,manifest) for n in names}
    predictions={n:{} for n in names}
    stats={n:[] for n in names[1:]}; hashes=[]
    with torch.inference_mode():
        for i,item in enumerate(data.infos):
            token=item['token']; batch,bev=prepare_frame(model,data,i,seed)
            hashes.append(dict(sample_token=token,bev_sha256=hashlib.sha256(bev.cpu().numpy().view(np.uint8)).hexdigest()))
            reference=backends[TORCH](bev)
            arrays=[v.cpu().numpy() for v in reference]
            predictions[TORCH][token]=decode(model,data,labels,index,batch,reference)
            for n in names[1:]:
                raw=backends[n](bev)
                for key,target,v in zip(NAMES,arrays,raw,strict=True):
                    stats[n].append(dict(sample_token=token,output=key,**numerical(target,v.cpu().numpy())))
                predictions[n][token]=decode(model,data,labels,index,batch,raw)
    write_csv(args.output/'shared_bev.csv',hashes)
    files={}; diffs={}
    for n in names:
        path=args.output/(n+'.json')
        frozen.write_json(path,dict(meta=frozen.SENSOR_FLAGS,results=predictions[n]))
        files[n]=frozen.verify_prediction_file(path,{t:len(v) for t,v in predictions[n].items()})['sha256']
        if n in stats:
            write_csv(args.output/(n+'_numerics.csv'),stats[n]); diffs[n]=combine(stats[n])
    limits=manifest.get('numeric_limits') or {}
    receipt.update(frames=len(hashes),scenes=len(scenes),predictions=files,raw_head_differences=diffs,
                   numeric_limits=limits, numeric_limits_passed={n:within_limits(m,limits.get(n)) for n,m in diffs.items()},
                   numerical_assessment={n:numerical_assessment(diffs.get(n),limits.get(n)) for n in BACKENDS if n!=TORCH},
                   numeric_preregistration=manifest['numeric_preregistration'], protocol_sha256=manifest['protocol_sha256'],
                   export_receipt_sha256=frozen.sha256(args.export_dir/'receipt.json'),
                   subset_sha256=sha(scenes),onnx_sha256=manifest['onnx_sha256'],**hardware())


def score(args,receipt):
    # This separate command is the only deployment stage which can open GT tables.
    if __package__:
        from . import v5_paired_scores as sc
    else:
        import v5_paired_scores as sc
    from nuscenes.utils.splits import val
    manifest = exported(args.export_dir,receipt)
    score_lock = args.paired_scores_dir/'score_lock.json'
    if frozen.sha256(score_lock) != receipt['paired_score_lock_sha256']:
        raise ValueError('Modified five-arm scoring lock')
    evaluation = full.read_json(score_lock)['evaluation_data']
    if (sha(evaluation) != receipt['evaluation_data_sha256']
            or version('nuscenes-devkit') != receipt['evaluation_devkit_version']
            or sc.verify_scoring_metadata(args.dataroot,args.metadata_receipt,evaluation['metadata_receipt_sha256']) != evaluation):
        raise ValueError('Deployment scoring metadata or devkit differs from the full five-arm scorer')
    pred=args.predictions_dir; info=full.read_json(pred/'receipt.json'); scenes=full.read_json(pred/'subset.json')
    tokens={t for seq in scenes.values() for t in seq}
    limits = manifest['numeric_limits'] or {}
    if (info['status']!='completed' or info['command']!='predict' or not score_identity_matches(info,receipt)
            or info['export_receipt_sha256'] != frozen.sha256(args.export_dir/'receipt.json') or info['runner_sha256'] != manifest['runner_sha256']
            or any(info[k] != manifest[k] for k in ('protocol_sha256','numeric_preregistration','subset_sha256','onnx_sha256'))
            or info['numeric_limits'] != limits or set(info['raw_head_differences']) != set(info['predictions']) - {TORCH}
            or not set(scenes)<=set(val) or len(tokens)!=info['frames'] or len(tokens)<500 or sha(scenes)!=info['subset_sha256']
            or not {TORCH,TRT32,TRT16}<=info['predictions'].keys()):
        raise ValueError('Incomplete or modified multi-backend subset output')
    metrics={}
    for n,h in info['predictions'].items():
        if n not in BACKENDS:
            raise ValueError('Unknown prediction backend')
        path=pred/(n+'.json')
        if frozen.sha256(path)!=h or set(full.read_json(path)['results'])!=tokens:
            raise ValueError(f'{n} prediction identity mismatch')
        target=args.output/n
        if sc.evaluate_official(args.dataroot,path,target,list(scenes)) != len(tokens):
            raise ValueError(f'Official scorer evaluated a different number of frames for {n}')
        raw=full.read_json(target/'metrics_summary.json')
        metrics[n]=dict(mAP=raw['mean_ap'],NDS=raw['nd_score'])
    deltas={n:{k:100*(v-metrics[TORCH][k]) for k,v in measures.items()} for n,measures in metrics.items()}
    equivalence = fp16_equivalence(metrics[TORCH]['mAP'], metrics[TRT16]['mAP'])
    receipt.update(scores_fraction=metrics,delta_percentage_points=deltas,
                   fp16_map_drop_under_0_2pp=equivalence['signed_delta_pp'] > -.2, fp16_map_equivalence=equivalence,
                   numerical_assessment={n:numerical_assessment(info['raw_head_differences'].get(n),limits.get(n))
                                         for n in BACKENDS if n != TORCH}, numeric_preregistration=manifest['numeric_preregistration'],
                   protocol_sha256=manifest['protocol_sha256'], score_metadata_receipt_sha256=evaluation['metadata_receipt_sha256'],
                   frames=len(tokens), scenes=len(scenes), scope='Official devkit arithmetic on fixed whole-scene subset; internal comparison',
                   subset_sha256=sha(scenes), gpu=info['gpu'], sm=info['sm'], onnx_sha256=info['onnx_sha256'],
                   prediction_receipt_sha256=frozen.sha256(pred/'receipt.json'))


def compare_timing(args,receipt):
    records=[full.read_json(p/'receipt.json') for p in args.runs]
    keys=('gpu','sm','torch','cuda',*SCORE_ID,'subset_sha256','onnx_sha256','protocol_sha256','runner_sha256','warmup','measured')
    if (any(r['command']!='benchmark' or r['status']!='completed' for r in records)
            or any(r[k]!=records[0][k] for k in keys for r in records)
            or records[0]['runner_sha256'] != frozen.sha256(Path(__file__))
            or (records[0]['warmup'],records[0]['measured']) != (WARMUP,MEASURED)
            or not score_identity_matches(records[0],receipt)):
        raise ValueError('Timing runs differ in protocol or hardware')
    values={r['backend']:r for r in records}
    if len(values)!=len(records) or not {TORCH,TRT32,TRT16}<=set(values):
        raise ValueError('Expected unique PyTorch and both TensorRT runs')
    receipt['median_wall_speedup']={n:{part:values[TORCH][part]['wall']['p50']/r[part]['wall']['p50']
                                      for part in ('dense','end_to_end')} for n,r in values.items()}
    receipt['runs']={r['backend']:str(p) for p,r in zip(args.runs,records)}


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    commands=ap.add_subparsers(dest='command',required=True)
    dispatch={'export':export,'build':build,'benchmark':benchmark,'predict':predict,'score':score,'compare-timing':compare_timing}
    for name in dispatch:
        cmd=commands.add_parser(name)
        for key in ('paired-dir','paired-scores-dir','output'):
            cmd.add_argument('--'+key,required=True,type=Path)
        if name in ('export','benchmark','predict'):
            for key in ('dataroot','tools-dir','checkpoint','smoke','metadata'):
                cmd.add_argument('--'+key,type=Path,required=key!='metadata')
        if name in ('build','benchmark','predict','score'):
            cmd.add_argument('--export-dir',type=Path,required=True)
        if name in ('benchmark','predict'):
            for key in (TRT32,TRT16):
                cmd.add_argument('--'+key.replace('_','-'),type=Path,required=name=='predict')
        if name=='export':
            cmd.add_argument('--numeric-limits',type=Path,help='Optional predeclared JSON keyed by trt_fp32/trt_fp16, each with max_abs, mean_abs, min_cosine; without limits only measure differences.')
        if name=='build': cmd.add_argument('--precision',choices=('fp32','fp16'),required=True)
        if name=='benchmark': cmd.add_argument('--backend',choices=BACKENDS,required=True)
        if name=='predict': cmd.add_argument('--include-ort',action='store_true')
        if name=='score':
            cmd.add_argument('--dataroot',required=True,type=Path); cmd.add_argument('--predictions-dir',required=True,type=Path)
            cmd.add_argument('--metadata-receipt',required=True,type=Path)
        if name=='compare-timing': cmd.add_argument('--runs',type=Path,nargs='+',required=True)
    args=ap.parse_args(argv); args.output.mkdir(parents=True,exist_ok=False)
    receipt=dict(command=args.command,argv=sys.argv,status='failed',runner_sha256=frozen.sha256(Path(__file__)),
                 fp16_map_equivalence=fp16_equivalence(None,None),numeric_preregistration='not_assessed',
                 numerical_assessment={n:numerical_assessment(None,None) for n in BACKENDS if n != TORCH})
    try:
        audit = subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'_check_scores',
                                str(args.paired_dir.resolve()),str(args.paired_scores_dir.resolve())],
                               capture_output=True,text=True)
        if audit.returncode:
            detail = audit.stderr.strip().splitlines()
            raise ValueError('Full five-arm deployment gate failed: '+(detail[-1] if detail else 'no audit receipt'))
        receipt.update(json.loads(audit.stdout))
        if args.command in ('export','benchmark','predict'):
            verify_sensor_tables(args)
            paired.deterministic_torch()
            receipt['pytorch_execution'] = dict(paired.DETERMINISTIC, allow_tf32=False)
        if args.command in ('build','export','benchmark','predict'):
            receipt.update(hardware())
        dispatch[args.command](args,receipt); receipt['status']='completed'
    except (ImportError,NotImplementedError) as exc:
        receipt.update(status='unsupported',error=f'{type(exc).__name__}: {exc}')
    except Exception as exc:
        receipt['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        frozen.write_json(args.output/'receipt.json',receipt)
    return 0 if receipt['status']=='completed' else 2


if __name__=='__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '_check_scores':
        print(json.dumps(verify_scored_run(Path(sys.argv[2]),Path(sys.argv[3]))))
        raise SystemExit(0)
    raise SystemExit(main())
