"""Run the pinned official detector on 04/000000-000029. Use a fresh output directory."""

import argparse
import csv
import json
import os
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from perception_lab.fusion.projection import project_lidar, read_odometry_calibration
from perception_lab.pointcloud import load_kitti_bin


CHECKPOINT = "4c83fc0fa02575b9b3e9dec676f698e7a70bb5a795e89f91df8a96b916fa19e2"
COLORS = {"Car": "#f5ad43", "Pedestrian": "#57e3be", "Cyclist": "#f886e3"}


def overlay(image, objects, calibration):
    draw = ImageDraw.Draw(image)
    # Four bottom corners in cyclic order, followed by corresponding top corners.
    template = np.array([[x, y, z] for z in (-.5, .5) for x, y in
                         ((.5, .5), (-.5, .5), (-.5, -.5), (.5, -.5))])
    for obj in objects:
        x, y, z, dx, dy, dz, yaw = obj["box_lidar"]
        c, s = np.cos(yaw), np.sin(yaw)
        corners = (template * [dx, dy, dz]) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, z]
        pixels = np.c_[corners, np.ones(8)] @ (calibration.p2 @ calibration.tr).T
        visible = pixels[:, 2] > .1
        if not visible.any():
            continue
        uv = np.zeros((8, 2))
        uv[visible] = pixels[visible, :2] / pixels[visible, 2, None]
        color = COLORS[obj["class"]]
        for i in range(4):
            j = (i + 1) % 4
            for a, b in ((i, j), (i + 4, j + 4), (i, i + 4)):
                if visible[a] and visible[b]:
                    draw.line([tuple(uv[a]), tuple(uv[b])], fill=color, width=2)
        inside = visible & (uv >= 0).all(1) & (uv < image.size).all(1)
        if inside.any():
            draw.text(tuple(uv[inside].min(0)), f"{obj['class']} {obj['score']:.2f}", fill=color,
                      stroke_width=1, stroke_fill="black")
    return image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("openpcdet", "checkpoint", "data", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--frames", type=int, choices=(1, 30), default=30)
    args = p.parse_args()
    import torch
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import DatasetTemplate
    from pcdet.models import build_network, load_data_to_gpu

    source = args.openpcdet.resolve()
    sequence = args.data.resolve() / "sequences/04"
    ckpt = args.checkpoint.resolve()
    dest = args.out.resolve()
    with ckpt.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != CHECKPOINT:
            raise ValueError("Unexpected model checksum")
    import pcdet
    if not Path(pcdet.__file__).resolve().is_relative_to(source):
        raise ValueError("pcdet must import from the specified editable source tree")
    os.chdir(source / "tools")
    for path, expected in (("cfgs/kitti_models/pointpillar.yaml", "170a9ffe76cfd8509d1044cfbcf1cbd44c5d320fda81bf0089a8d5efaf1c91c8"),
                           ("cfgs/dataset_configs/kitti_dataset.yaml", "a6c44a7b0f15b94e135946cecbd8b5541906a69d37811705e9884a411e7b1797")):
        with open(path, "rb") as f:
            if file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected upstream config {path}")
    cfg_from_yaml_file("cfgs/kitti_models/pointpillar.yaml", cfg)
    dataset = DatasetTemplate(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False, root_path=sequence)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    state = torch.load(ckpt, weights_only=True, map_location="cpu")["model_state"]
    model.load_state_dict(state, strict=True)
    model.cuda().eval()
    calibration = read_odometry_calibration(sequence / "calib.txt")
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    with torch.inference_mode():
        for i in range(args.frames):
            stem = f"{i:06d}"
            row = dict(frame=stem, status="failed", error="", boxes="", detector_ms="", e2e_ms="",
                       peak_allocated_bytes="", peak_reserved_bytes="", raw="", fov="", pillars="",
                       retained_points="", fov_rows_sha256="", pillar_coords_sha256="",
                       pillar_counts_sha256="", pillar_values_sha256="")
            try:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                points = load_kitti_bin(sequence / f"velodyne/{stem}.bin")
                raw_count = len(points)
                with Image.open(sequence / f"image_2/{stem}.png") as im:
                    size = im.size
                if cfg.DATA_CONFIG.FOV_POINTS_ONLY:
                    visible_rows = project_lidar(points[:, :3], calibration, size, min_depth=1e-6).rows
                    points = points[visible_rows]
                else:
                    visible_rows = np.arange(raw_count)
                sample = dataset.prepare_data(data_dict={"points": points, "frame_id": i})
                batch = dataset.collate_batch([sample])
                load_data_to_gpu(batch)
                torch.cuda.synchronize()
                begin_gpu = perf_counter()
                pred, _ = model(batch)
                torch.cuda.synchronize()
                finish_gpu = perf_counter()
                data = {k: v.detach().cpu().numpy() for k, v in pred[0].items() if k in ("pred_boxes", "pred_scores", "pred_labels")}
                boxes, scores, labels = (data[k] for k in ("pred_boxes", "pred_scores", "pred_labels"))
                if (boxes.shape != (len(scores), 7) or labels.shape != scores.shape
                        or not np.isfinite(boxes).all() or not np.isfinite(scores).all()
                        or (boxes[:, 3:6] <= 0).any() or ((scores < 0) | (scores > 1)).any()
                        or not np.isin(labels, [1, 2, 3]).all()):
                    raise ValueError("Invalid detections")
                objects = [dict(box_lidar=b.tolist(), score=float(s), **{"class": cfg.CLASS_NAMES[int(l)-1]})
                           for b, s, l in zip(boxes, scores, labels)]
                end = perf_counter()
                (dest / f"{stem}.json").write_text(json.dumps(objects), encoding="utf-8")
                with Image.open(sequence / f"image_2/{stem}.png") as im:
                    overlay(im.convert("RGB"), objects, calibration).save(dest / f"{stem}.png")
                row.update(status="ok", boxes=len(objects), detector_ms=(finish_gpu-begin_gpu)*1000,
                           e2e_ms=(end-start)*1000, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(), raw=raw_count,
                           fov=len(points), pillars=len(sample["voxel_num_points"]),
                           retained_points=int(sample["voxel_num_points"].sum()),
                           fov_rows_sha256=sha256(visible_rows.astype("<i8").tobytes()).hexdigest(),
                           pillar_coords_sha256=sha256(sample["voxel_coords"].astype("<i4", copy=False).tobytes()).hexdigest(),
                           pillar_counts_sha256=sha256(sample["voxel_num_points"].astype("<i4", copy=False).tobytes()).hexdigest(),
                           pillar_values_sha256=sha256(sample["voxels"].astype("<f4", copy=False).tobytes()).hexdigest())
            except (ValueError, OSError, RuntimeError) as exc:
                row["error"] = repr(exc)
            rows.append(row)
            print(json.dumps(row), flush=True)
    with (dest / "frames.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    valid = [r for r in rows if r["status"] == "ok"]
    report = dict(requested=len(rows), succeeded=len(valid), failed=len(rows)-len(valid),
                  cold_frame=rows[0], warm_excludes_frame_zero=True, checkpoint_sha256=CHECKPOINT,
                  strict_loaded_state_entries=len(state), pcdet_source=str(Path(pcdet.__file__).resolve()),
                  torch=str(torch.__version__), cuda=torch.version.cuda, numpy=version("numpy"),
                  gpu=torch.cuda.get_device_name(), cudnn=torch.backends.cudnn.version(),
                  cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                  matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    for key in ("detector_ms", "e2e_ms", "peak_allocated_bytes", "peak_reserved_bytes"):
        vals = [r[key] for r in valid if r["frame"] != "000000"]
        report[key] = (dict(mean=float(np.mean(vals)), median=float(np.median(vals)),
                            p95=float(np.percentile(vals, 95)), maximum=float(max(vals))) if vals else None)
    (dest / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if len(valid) != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
