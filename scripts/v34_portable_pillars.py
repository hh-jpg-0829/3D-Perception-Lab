"""Run a checkpoint-complete Windows inference assembly on real KITTI 04 scans."""
import argparse
import ast
import csv
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

# Use Pillow/PyYAML already installed in the stable project environment. Keep
# the executing interpreter's Torch and NumPy first in the resolution order.
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / ".venv/Lib/site-packages"))
sys.path.insert(0, str(ROOT / "src"))
import yaml
from PIL import Image

from perception_lab.fusion.projection import project_lidar, read_odometry_calibration
from perception_lab.pointcloud import load_kitti_bin
from v34_pointpillars_real import CHECKPOINT, overlay
from v34_portable_pillars_nms import CompiledNMS


SOURCE_HASH = "eb767262614aa85d4561f92d81c76d9aa5a8de3cbcb81b26ee0ca59cb96b8c7a"
COMMIT = "2cb28fd7614331094f5f93f991535f5c3ca34e1a"


class Config(dict):
    __getattr__ = dict.__getitem__


def config(value):
    if isinstance(value, dict):
        return Config({k: config(v) for k, v in value.items()})
    if isinstance(value, list):
        return [config(v) for v in value]
    return value


class Upstream:
    def __init__(self, path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_HASH:
            raise ValueError("Unknown upstream source archive")
        self.archive = zipfile.ZipFile(path)

    def read(self, member):
        return self.archive.read(f"OpenPCDet-{COMMIT}/{member}").decode("utf8")

    def definitions(self, member, names, **dependencies):
        # Execute verbatim pinned Python definitions, supplying imports explicitly.
        # The upstream package initializer imports training-only Linux extensions.
        tree = ast.parse(self.read(member), member)
        nodes = [node for node in tree.body if getattr(node, "name", None) in names]
        if len(nodes) != len(names):
            raise ValueError(f"Missing author definitions {member}")
        namespace = dict(torch=torch, nn=nn, np=np, F=torch.nn.functional, **dependencies)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), member, "exec"), namespace)
        return SimpleNamespace(**{k: namespace[k] for k in names})


def build(up, spec, checkpoint):
    model = spec.MODEL
    data = spec.DATA_CONFIG
    proc = data.DATA_PROCESSOR[-1]
    lo, hi = np.split(np.asarray(data.POINT_CLOUD_RANGE), 2)
    grid = np.rint((hi - lo) / proc.VOXEL_SIZE).astype(int)
    vfe_dir = "pcdet/models/backbones_3d/vfe/"
    base = up.definitions(vfe_dir + "vfe_template.py", ["VFETemplate"])
    vfe = up.definitions(vfe_dir + "pillar_vfe.py", ["PFNLayer", "PillarVFE"], **vars(base))
    scat = up.definitions("pcdet/models/backbones_2d/map_to_bev/pointpillar_scatter.py", ["PointPillarScatter"])
    bev = up.definitions("pcdet/models/backbones_2d/base_bev_backbone.py", ["BaseBEVBackbone"])
    dense = "pcdet/models/dense_heads/"
    anchors = up.definitions(dense + "target_assigner/anchor_generator.py", ["AnchorGenerator"])
    coder = up.definitions("pcdet/utils/box_coder_utils.py", ["ResidualCoder", "PreviousResidualDecoder"])
    common = up.definitions("pcdet/utils/common_utils.py", ["check_numpy_to_torch", "limit_period"])
    template = up.definitions(dense + "anchor_head_template.py", ["AnchorHeadTemplate"],
                              **vars(anchors), box_coder_utils=coder, common_utils=common)
    head = up.definitions(dense + "anchor_head_single.py", ["AnchorHeadSingle"], **vars(template))

    class InferenceHead(head.AnchorHeadSingle):
        def get_target_assigner(self, *args):
            return None

        def build_losses(self, *args):
            pass

    net = nn.Module()
    net.register_buffer("global_step", torch.zeros(1, dtype=torch.long))
    net.vfe = vfe.PillarVFE(model.VFE, 4, proc.VOXEL_SIZE, data.POINT_CLOUD_RANGE)
    net.map_to_bev_module = scat.PointPillarScatter(model.MAP_TO_BEV, grid)
    net.backbone_2d = bev.BaseBEVBackbone(model.BACKBONE_2D, model.MAP_TO_BEV.NUM_BEV_FEATURES)
    net.dense_head = InferenceHead(model.DENSE_HEAD, net.backbone_2d.num_bev_features,
                                   len(spec.CLASS_NAMES), spec.CLASS_NAMES, grid, data.POINT_CLOUD_RANGE)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("Unknown model")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state"]
    net.load_state_dict(state, strict=True)
    if any(not torch.equal(value, net.state_dict()[key]) for key, value in state.items()):
        raise ValueError("Loaded tensors differ from checkpoint")
    net.eval().cuda()
    nms = CompiledNMS(up.read("pcdet/ops/iou3d_nms/src/iou3d_nms_kernel.cu"))
    post = up.definitions("pcdet/models/model_utils/model_nms_utils.py", ["class_agnostic_nms"], iou3d_nms_utils=nms)
    return net, nms, post.class_agnostic_nms, dict(keys=len(state), elements=sum(t.numel() for t in state.values()))


def pillars(points, data):
    proc = data.DATA_PROCESSOR[-1]
    lo, hi = np.split(np.asarray(data.POINT_CLOUD_RANGE, dtype=np.float32), 2)
    step = np.asarray(proc.VOXEL_SIZE, dtype=np.float32)
    dims = np.rint((hi - lo) / step).astype(int)
    cells = np.floor((points[:, :3] - lo) / step).astype(np.int32)
    valid = ((cells >= 0) & (cells < dims)).all(1)
    cells, points = cells[valid], points[valid]
    keys = (cells[:, 2] * dims[1] + cells[:, 1]) * dims[0] + cells[:, 0]
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(first)
    ids = np.argsort(order)[inverse]
    g = np.argsort(ids, kind="stable")
    counts = np.bincount(ids)
    ranks = np.empty_like(ids)
    ranks[g] = np.arange(len(g)) - np.repeat(np.cumsum(counts) - counts, counts)
    limit = min(len(counts), proc.MAX_NUMBER_OF_VOXELS["test"])
    occupancy = proc.MAX_POINTS_PER_VOXEL
    keep = (ids < limit) & (ranks < occupancy)
    values = np.zeros((limit, occupancy, 4), np.float32)
    values[ids[keep], ranks[keep]] = points[keep]
    coords = np.zeros((limit, 4), dtype=np.int32)
    coords[:, 1:] = cells[first[order[:limit]], ::-1]
    return values, coords, counts[:limit].clip(max=occupancy).astype(np.int32)


def verify_pillars(points, tensors, data):
    # Independent streaming reference with first-seen cell and point truncation.
    proc = data.DATA_PROCESSOR[-1]
    lo, hi = np.split(np.asarray(data.POINT_CLOUD_RANGE, dtype=np.float32), 2)
    step = np.asarray(proc.VOXEL_SIZE, dtype=np.float32)
    dims = np.rint((hi - lo) / step).astype(int)
    cells = np.floor((points[:, :3] - lo) / step).astype(np.int32)
    groups = {}
    for row, (x, y, z) in enumerate(cells.tolist()):
        if 0 <= x < dims[0] and 0 <= y < dims[1] and 0 <= z < dims[2]:
            key = (0, z, y, x)
            if key not in groups and len(groups) == proc.MAX_NUMBER_OF_VOXELS["test"]:
                continue
            selected = groups.setdefault(key, [])
            if len(selected) < proc.MAX_POINTS_PER_VOXEL:
                selected.append(row)
    vox, coords, counts = tensors
    if list(groups) != list(map(tuple, coords.tolist())) or len(counts) != len(groups):
        raise ValueError("Independent voxel coordinate/order check failed")
    for i, rows in enumerate(groups.values()):
        if counts[i] != len(rows) or not np.array_equal(vox[i, :len(rows)], points[rows]) or vox[i, len(rows):].any():
            raise ValueError("Independent voxel points/padding check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source-zip", "checkpoint", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--frames", type=int, choices=(1, 30), required=True)
    a = parser.parse_args()
    dest = a.out
    dest.mkdir(parents=True, exist_ok=False)
    up = Upstream(a.source_zip)
    spec = config(yaml.safe_load(up.read("tools/cfgs/kitti_models/pointpillar.yaml")))
    dataset = yaml.safe_load(up.read("tools/cfgs/dataset_configs/kitti_dataset.yaml"))
    if dataset["FOV_POINTS_ONLY"] is not True:
        raise ValueError("Unexpected author FOV config")
    start_build = perf_counter()
    net, kernel, nms, receipt = build(up, spec, a.checkpoint)
    torch.cuda.synchronize()
    setup_s = perf_counter() - start_build
    post = spec.MODEL.POST_PROCESSING
    folder = a.data / "sequences/04"
    calibration = read_odometry_calibration(folder / "calib.txt")
    frames, class_counts = [], Counter()
    with torch.inference_mode():
        for i in range(a.frames):
            stem = f"{i:06}"
            record = dict(frame=stem, status="failed", error="", raw=None, fov=None, pillars=None,
                          retained_points=None, candidates=None, boxes=None, network_nms_ms=None, e2e_ms=None,
                          gpu_allocated=None, gpu_reserved=None)
            try:
                torch.cuda.reset_peak_memory_stats()
                begin = perf_counter()
                scan = load_kitti_bin(folder / "velodyne" / f"{stem}.bin")
                image = folder / "image_2" / f"{stem}.png"
                with Image.open(image) as im:
                    points = scan[project_lidar(scan[:, :3], calibration, im.size, min_depth=1e-6).rows]
                tensors = pillars(points, spec.DATA_CONFIG)
                v, c, k = [torch.from_numpy(t).cuda() for t in tensors]
                batch = dict(voxels=v, voxel_coords=c, voxel_num_points=k, batch_size=1)
                torch.cuda.synchronize()
                start_net = perf_counter()
                for layer in (net.vfe, net.map_to_bev_module, net.backbone_2d, net.dense_head):
                    batch = layer(batch)
                prob, label = batch["batch_cls_preds"][0].sigmoid().max(dim=-1)
                boxes = batch["batch_box_preds"][0]
                kernel.last_mask = None
                chosen, selected_scores = nms(prob, boxes, post.NMS_CONFIG, post.SCORE_THRESH)
                boxes = boxes[chosen].cpu().numpy()
                scores, labels = selected_scores.cpu().numpy(), label[chosen].cpu().tolist()
                if not np.isfinite(boxes).all() or not np.isfinite(scores).all() or np.any(boxes[:, 3:6] <= 0):
                    raise ValueError("Invalid detections")
                objects = [dict(box_lidar=box.tolist(), score=float(score), **{"class": spec.CLASS_NAMES[cls]})
                           for box, score, cls in zip(boxes, scores, labels)]
                end = perf_counter()
                memory = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
                n_candidates = kernel.check_host_reduction()
                verify_pillars(points, tensors, spec.DATA_CONFIG)
                with Image.open(image) as im:
                    overlay(im.convert("RGB"), objects, calibration).save(dest / f"{stem}.png")
                (dest / f"{stem}.json").write_text(json.dumps(objects), encoding="utf8")
                class_counts.update(o["class"] for o in objects)
                record.update(status="ok", raw=len(scan), fov=len(points), pillars=len(k),
                              retained_points=int(tensors[2].sum()), candidates=n_candidates, boxes=len(objects),
                              network_nms_ms=1000*(end-start_net), e2e_ms=1000*(end-begin),
                              gpu_allocated=memory[0], gpu_reserved=memory[1])
            except (OSError, ValueError, RuntimeError) as error:
                record["error"] = repr(error)
            frames.append(record)
            print(json.dumps(record), flush=True)
    with (dest / "frames.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, frames[0])
        writer.writeheader()
        writer.writerows(frames)
    valid = [r for r in frames if r["status"] == "ok"]
    warm = [r for r in valid if r["frame"] != "000000"]
    summary = dict(argv=sys.argv, commit=COMMIT, source_sha256=SOURCE_HASH, checkpoint_sha256=CHECKPOINT,
                   checkpoint=receipt, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0), setup_s=setup_s,
                   requested=a.frames, succeeded=len(valid), failed=len(frames)-len(valid), classes=dict(class_counts),
                   cold=frames[0], warm_frames=len(warm), verified_pillars=sum(r["pillars"] for r in valid),
                   verified_candidates=sum(r["candidates"] for r in valid))
    for key in ("network_nms_ms", "e2e_ms", "gpu_allocated", "gpu_reserved"):
        x = [r[key] for r in warm]
        summary[key] = dict(mean=np.mean(x), median=np.median(x), p95=np.percentile(x,95), max=max(x)) if x else None
    (dest / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    if summary["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
