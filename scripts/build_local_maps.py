"""Build paired local maps using archived point-to-plane odometry and KITTI poses."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from perception_lab.evaluation.odometry import lidar_reference
from perception_lab.fusion.projection import read_odometry_calibration
from perception_lab.mapping import accumulate_local_map
from perception_lab.pointcloud.kitti import load_kitti_bin
from perception_lab.pointcloud.pipeline import load_pipeline_config
from perception_lab.pointcloud.processing import crop_roi, voxel_downsample

PROJECT = Path(__file__).resolve().parents[1]
SCOPE = PROJECT / "configs/v2_dataset_scope.json"
PERCEPTION = PROJECT / "configs/perception_kitti.yaml"
SWEEP_VOXEL_M = 0.25
MAP_VOXEL_M = 0.25


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_cloud(path, points, counts):
    """Binary little-endian PLY with XYZI and contributing sweep-cell count."""
    layout = [(name, "<f8") for name in ("x", "y", "z", "intensity")] + [("observations", "<u4")]
    if int(counts.max()) > np.iinfo(np.uint32).max:
        raise ValueError("Observation count exceeds the PLY property size")
    vertices = np.empty(len(points), dtype=layout)
    for index, name in enumerate(("x", "y", "z", "intensity")):
        vertices[name] = points[:, index]
    vertices["observations"] = counts
    header = ("ply\nformat binary_little_endian 1.0\ncomment Coordinates in window-first LiDAR frame, metres\n"
              f"element vertex {len(points)}\nproperty double x\nproperty double y\nproperty double z\n"
              "property double intensity\nproperty uint observations\nend_header\n")
    with path.open("xb") as out:
        out.write(header.encode("ascii"))
        vertices.tofile(out)
    if path.stat().st_size != len(header) + vertices.nbytes:
        raise IOError(f"Incomplete PLY: {path}")


def plot_pair(path, sequence, ids, maps, trajectories):
    """Top views of the highest occupied centroid per XY cell, on shared axes."""
    xy = np.vstack([points[:, :2] for points in maps])
    lo = np.floor(xy.min(axis=0) / MAP_VOXEL_M).astype(int) - 1
    hi = np.floor(xy.max(axis=0) / MAP_VOXEL_M).astype(int) + 2
    width, height = hi - lo
    # Long straight roads read best on stacked horizontal axes.
    stacked = width / height >= 1.5
    figure = Figure(figsize=(11, 6.5) if stacked else (12, 7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2 if stacked else 1, 1 if stacked else 2, squeeze=False,
                           sharex=True, sharey=True).ravel()
    norm = Normalize(min(p[:, 2].min() for p in maps), max(p[:, 2].max() for p in maps))
    extent = [lo[0] * MAP_VOXEL_M, hi[0] * MAP_VOXEL_M, lo[1] * MAP_VOXEL_M, hi[1] * MAP_VOXEL_M]
    for ax, title, points, poses in zip(axes, ("Estimated poses | point-to-plane ICP, C",
                                               "Reference poses | KITTI"), maps, trajectories, strict=True):
        cells = np.floor(points[:, :2] / MAP_VOXEL_M).astype(int) - lo
        pixels = np.full((height, width), -np.inf)
        np.maximum.at(pixels, (cells[:, 1], cells[:, 0]), points[:, 2])
        image = ax.imshow(np.ma.masked_invalid(pixels), norm=norm, cmap="viridis", origin="lower",
                          extent=extent, interpolation="nearest", aspect="equal")
        ax.plot(poses[:, 0, 3], poses[:, 1, 3], color="white", lw=2)
        ax.plot(poses[:, 0, 3], poses[:, 1, 3], color="#232323", lw=0.9, label="LiDAR path")
        ax.plot(0, 0, "o", markersize=5, color="white", markeredgecolor="#161616", label="Start")
        ax.set(title=title, xlabel="First LiDAR X (m)", ylabel="First LiDAR Y (m)",
               xlim=extent[:2], ylim=extent[2:])
        ax.legend(loc="upper left", fontsize=8, ncols=2, framealpha=.92)
    figure.colorbar(image, ax=list(axes), shrink=.85, label="Topmost map centroid Z (m)")
    figure.suptitle(f"KITTI {sequence}  |  Local maps from {len(ids)} consecutive scans "
                    f"({ids[0]:06d}–{ids[-1]:06d})")
    figure.savefig(path, dpi=145)


def build_sequence(root, tracks, manifest, scope, roi, sequence, output):
    start_time = perf_counter()
    first, last = scope["stage_4_trajectories"][sequence]
    ids = np.arange(first, last + 1)
    layout = scope["dataset_layout"]
    key = f"{sequence}_point_to_plane_C"
    np.testing.assert_array_equal(tracks[f"{sequence}_ids"], ids)
    estimate, segments = tracks[key + "_poses"], tracks[key + "_segments"]
    links = tracks[key + "_links"]
    np.testing.assert_allclose(estimate[:-1] @ links[1:], estimate[1:], atol=1e-10, rtol=0)
    calib_file = layout["calib"].format(sequence=sequence)
    pose_file = layout["poses"].format(sequence=sequence)
    for name in (calib_file, pose_file):
        if sha256(root / name) != manifest[name]:
            raise ValueError(f"Official member fingerprint differs for {name}")
    calib = read_odometry_calibration(root / calib_file)
    reference = lidar_reference(np.loadtxt(root / pose_file, ndmin=2)[ids], calib.tr)
    np.testing.assert_allclose(reference, tracks[f"{sequence}_reference"], atol=1e-12, rtol=0)

    scans, rows = [], []
    for i, frame in enumerate(ids):
        name = layout["scan"].format(sequence=sequence, frame=frame)
        raw = load_kitti_bin(root / name)
        digest = hashlib.sha256(memoryview(raw).cast("B")).hexdigest()
        if digest != manifest[name]:
            raise ValueError(f"Official member fingerprint differs for {name}")
        selected = crop_roi(raw, **roi)
        sweep = voxel_downsample(selected, SWEEP_VOXEL_M)
        scans.append(sweep)
        rows.append(dict(sequence=sequence, frame=int(frame), scan_path=name, sha256=digest,
                         raw_points=len(raw), roi_points=len(selected), sweep_voxels=len(sweep),
                         sensor_position_error_m=float(np.linalg.norm(estimate[i, :3, 3] - reference[i, :3, 3]))))

    maps, results = [], {}
    for name, poses in (("estimated", estimate), ("reference", reference)):
        points, counts = accumulate_local_map(scans, ids, poses, segments, voxel_size=MAP_VOXEL_M)
        if not len(points) or counts.sum() != sum(len(scan) for scan in scans):
            raise ValueError(f"Observation totals disagree for {sequence}/{name}")
        path = output / f"{sequence}_{name}.ply"
        write_cloud(path, points, counts)
        results[name] = dict(points=len(points), observations=int(counts.sum()),
                             path=path.name, sha256=sha256(path))
        maps.append(points)
    plot_pair(output / f"{sequence}_local_maps.png", sequence, ids, maps, (estimate, reference))
    np.savez_compressed(output / f"{sequence}_poses.npz", ids=ids, estimate=estimate, reference=reference)
    with (output / f"{sequence}_frames.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    errors = [r["sensor_position_error_m"] for r in rows]
    return dict(range=[int(first), int(last)], frames=len(ids), raw_points=sum(r["raw_points"] for r in rows),
                roi_points=sum(r["roi_points"] for r in rows), maps=results, failed_frames=0,
                sensor_position_ate_rmse_m=float(np.sqrt(np.mean(np.square(errors)))),
                last_sensor_error_m=errors[-1], elapsed_s=perf_counter() - start_time)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "tracks", "manifest", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    roi = load_pipeline_config(PERCEPTION)["roi"]
    scope = json.loads(SCOPE.read_bytes())
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        manifest = {r["path"]: r["sha256"] for r in csv.DictReader(stream)}
    metadata = dict(data_root=str(args.data_root), trajectory_archive=str(args.tracks),
                    original_manifest=str(args.manifest), roi_xyz_m=roi, sweep_voxel_m=SWEEP_VOXEL_M,
                    map_voxel_m=MAP_VOXEL_M, aggregation="One vote per sensor-frame voxel centroid. "
                    "Apply T_first_from_i before averaging in first-LiDAR map voxels. All ROI returns "
                    "included, including moving objects. No pose refinement or loop closure.",
                    estimate="v2.1 point_to_plane_C, constant_velocity",
                    figure="Shared XY and Z scales within each sequence; topmost centroid per XY cell. "
                    "White background represents unobserved cells. Both origins are the first LiDAR.",
                    input_sha256={str(p): sha256(p) for p in (args.tracks, args.manifest, SCOPE, PERCEPTION,
                        Path(__file__), PROJECT / "src/perception_lab/mapping/local_map.py")}, sequences={})
    with np.load(args.tracks, allow_pickle=False) as tracks:
        for sequence in scope["stage_4_trajectories"]:
            result = build_sequence(args.data_root, tracks, manifest, scope, roi, sequence, output)
            metadata["sequences"][sequence] = result
            print(json.dumps({sequence: result}), flush=True)
    (output / "map_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
