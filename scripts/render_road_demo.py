"""Render the matched KITTI 04 road sequence with causal trajectory prefixes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from perception_lab.evaluation.odometry import lidar_reference
from perception_lab.fusion.projection import project_lidar, read_odometry_calibration
from perception_lab.pointcloud import load_kitti_bin
from perception_lab.pointcloud.pipeline import load_pipeline_config, run_pipeline
from perception_lab.visualization.bev import map_points_to_bev
from perception_lab.visualization.bev_layers import bev_density_grid

if __package__:
    from .run_fusion_perturbation import DEPTH_MAX_M, display_samples
else:
    from run_fusion_perturbation import DEPTH_MAX_M, display_samples


PROJECT = Path(__file__).resolve().parents[1]
FRAME_COUNT = 30
FRAME_MS = 200
CELL_M = 0.20
INK, GREEN, ORANGE = "#263746", "#00816f", "#ba4b12"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_tracks(path, reference):
    """Use the original frame IDs and refuse to draw across a break or new origin."""
    n = len(reference)
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["04_ids"][:n], np.arange(n)):
            raise ValueError("Missing or shifted 04 trajectory frames")
        segments = data["04_point_to_plane_C_segments"][:n]
        if segments.shape != (n,) or np.any(segments != 0):
            raise ValueError("A gap or restart breaks the first trajectory segment")
        if not np.allclose(data["04_reference"][:n], reference, atol=1e-10, rtol=0):
            raise ValueError("Archived reference differs from the calibrated KITTI poses")
        estimate = data["04_point_to_plane_C_poses"][:n]
        if (estimate.shape != reference.shape or not np.isfinite(estimate).all()
                or not np.allclose(estimate[0], np.eye(4), atol=1e-10, rtol=0)):
            raise ValueError("Invalid first-frame-aligned estimated poses")
    return estimate


def render_frame(rgb, groups, projection, estimate, reference, roi_limits, frame_id, path):
    # Each array of poses supplied here stops at this frame. Axis bounds stay fixed.
    width, height = rgb.size
    pix, nearest = display_samples(projection, width, height)
    image = np.array(rgb)
    viridis = matplotlib.colormaps["viridis"]
    image.reshape(-1, 3)[pix] = viridis(
        np.clip(projection.depth[nearest] / DEPTH_MAX_M, 0, 1), bytes=True
    )[:, :3]
    fig = Figure(figsize=(13.8, 7.6), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.045, .955, "Road perception in motion", fontsize=22, weight="bold", color=INK)
    fig.text(.96, .960, f"KITTI 04    /    FRAME {frame_id:06d}", fontsize=14,
             ha="right", color=INK, family="monospace")

    camera = fig.add_axes([.045, .55, .606, .34])
    camera.imshow(image)
    camera.set_axis_off()
    camera.set_title("LiDAR depth on the rectified left image", loc="left", weight="bold")
    scale = fig.add_axes([.045, .509, .19, .012])
    scale.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=viridis,
                 extent=(0, DEPTH_MAX_M, 0, 1))
    scale.set(xticks=[0, 30, 60], yticks=[])
    scale.set_xticklabels(["0", "30", "60+ m"])
    scale.tick_params(labelsize=9, length=2)
    fig.text(.29, .509, f"{len(projection.rows):,} visible returns", fontsize=10, color=INK)

    track = fig.add_axes([.715, .56, .248, .32])
    track.set_title("Trajectory through this frame", loc="left", weight="bold")
    for path_xy, fmt, color, marker, name in (
        (reference, "-", INK, "o", "KITTI reference"),
        (estimate, "--", ORANGE, "x", "Point-to-plane ICP · C"),
    ):
        track.plot(path_xy[:, 0], path_xy[:, 1], fmt, color=color, lw=2, label=name)
        track.plot(*path_xy[-1], marker=marker, color=color, markersize=6)
    track.set(xlabel="Initial LiDAR X (m)", ylabel="Y (m)", aspect="equal",
              xlim=(-3, 45), ylim=(-8, 8))
    track.legend(loc="upper left", bbox_to_anchor=(0, -.35), fontsize=9, frameon=False)

    (xmin, ymin, zmin), (xmax, ymax, zmax) = roi_limits
    indices, _, shape = map_points_to_bev(groups.roi, (xmin, xmax), (ymin, ymax), CELL_M)
    density = bev_density_grid(indices, shape)
    bev = fig.add_axes([.055, .092, .394, .305])
    bev.imshow(np.clip(density, 0, 12), origin="lower", cmap="Greys", interpolation="nearest",
               vmin=0, vmax=12, extent=(xmin, xmin + shape[1] * CELL_M,
                                        ymin, ymin + shape[0] * CELL_M))
    for box in groups.boxes:
        bev.add_patch(Rectangle(box.minimum[:2], *box.size[:2], fill=False,
                                edgecolor=ORANGE, linewidth=1.1))
    bev.set_title(f"BEV density · {len(groups.boxes)} geometric AABBs",
                  loc="left", weight="bold")
    bev.set(xlim=(xmin, xmax), ylim=(ymin, ymax), xlabel="LiDAR X forward (m)",
            ylabel="Y left (m)", aspect="equal")
    bev.text(.015, .022, "0.20 m cells   ·   white = 0, black = 12+",
             transform=bev.transAxes, fontsize=8, bbox=dict(facecolor="white", alpha=.92, lw=0))

    ground = fig.add_axes([.530, .092, .43, .305])
    ground.set_title("Ground profile · three fitted planes", loc="left", weight="bold")
    for mask, color, name in ((~groups.ground_mask, "#697884", "Other ROI points"),
                              (groups.ground_mask, GREEN, "Predicted ground")):
        pts = groups.roi[mask]
        ground.scatter(pts[:, 0], pts[:, 2], s=.6, color=color, linewidths=0, label=name)
    ground.set(xlim=(xmin, xmax), ylim=(zmin, zmax), xlabel="LiDAR X forward (m)",
               ylabel="Z up (m) · vertically enlarged")
    ground.legend(loc="upper right", markerscale=5, fontsize=9)
    for ax in (ground, track):
        ax.grid(alpha=.17)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path)
    fig.clear()
    return int(density.sum())


def render(data_root, trajectory, config, output):
    settings = load_pipeline_config(config)
    if settings["ground"]["method"] != "piecewise":
        raise ValueError("Road demo requires the three-plane pipeline")
    roi_limits = (settings["roi"]["min_bound"], settings["roi"]["max_bound"])
    scene = data_root / "sequences" / "04"
    calib_path = scene / "calib.txt"
    pose_path = data_root / "poses" / "04.txt"
    calib = read_odometry_calibration(calib_path)
    pose_rows = np.loadtxt(pose_path, ndmin=2)[:FRAME_COUNT]
    if len(pose_rows) != FRAME_COUNT:
        raise ValueError("Missing reference poses in the 30-frame demo")
    reference = lidar_reference(pose_rows, calib.tr)
    estimate = read_tracks(trajectory, reference)
    # The displayed region is frozen in metres. Check it contains both trajectories.
    ends = np.concatenate((reference[:, :2, 3], estimate[:, :2, 3]))
    if np.any(ends < [-3, -8]) or np.any(ends > [45, 8]):
        raise ValueError("Trajectory would be clipped by the fixed display limits")
    output.mkdir(exist_ok=False)
    stills = output / "frames"
    stills.mkdir()
    rows = []
    for frame_id in range(FRAME_COUNT):
        key = f"{frame_id:06d}"
        scan_path = scene / "velodyne" / (key + ".bin")
        image_path = scene / "image_2" / (key + ".png")
        raw = load_kitti_bin(scan_path)
        groups = run_pipeline(raw, settings)
        png = stills / f"04_{key}.png"
        with Image.open(image_path) as image:
            proj = project_lidar(raw[:, :3], calib, image.size)
            bev_rows = render_frame(image.convert("RGB"), groups, proj,
                                    estimate[:frame_id+1, :2, 3], reference[:frame_id+1, :2, 3],
                                    roi_limits, frame_id, png)
        rows.append(dict(sequence="04", frame=key, scan_sha256=file_hash(scan_path),
                         image_sha256=file_hash(image_path), png_sha256=file_hash(png),
                         raw_points=len(raw), roi_points=len(groups.roi), bev_points=bev_rows,
                         ground_points=int(groups.ground_mask.sum()), aabbs=len(groups.boxes),
                         visible_points=len(proj.rows), trajectory_poses=frame_id + 1,
                         estimate_x=estimate[frame_id,0,3], estimate_y=estimate[frame_id,1,3],
                         reference_x=reference[frame_id,0,3], reference_y=reference[frame_id,1,3]))
    with (output / "frames.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    frames = []
    for png in sorted(stills.glob("*.png")):
        with Image.open(png) as image:
            frames.append(image.convert("RGB").quantize(colors=256))
    gif = output / "04_road_perception.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0)
    with Image.open(gif) as decoded:
        if decoded.n_frames != FRAME_COUNT:
            raise ValueError("Encoded animation lost frames")
        for index in range(FRAME_COUNT):
            decoded.seek(index)
            decoded.load()
            if decoded.info["duration"] != FRAME_MS or decoded.size != frames[index].size:
                raise ValueError("Unexpected GIF dimensions or playback timing")
    manifest = dict(sequence="04", first=0, last=29, frames=len(frames), failed=0,
                    playback_fps=1000/FRAME_MS, dimensions=frames[0].size,
                    source="KITTI Odometry / image_2, Velodyne, calibration, poses",
                    trajectory="Archived v2.1 point-to-plane mixed voxels (C), constant velocity, first-frame alignment",
                    source_sha256={str(p.resolve()): file_hash(p) for p in
                                   (Path(__file__), config, trajectory, calib_path, pose_path)},
                    bev="0.20 m half-open XY grid after closed XYZ ROI; density capped at 12 for display",
                    camera="Visible points, nearest cam0 depth per marker pixel, viridis [0, 60] m",
                    ground="All original ROI rows; projected side profile, vertically enlarged",
                    boxes="XY footprints of geometric DBSCAN axis-aligned bounding boxes",
                    animation_sha256=file_hash(gif), per_frame="frames.csv",
                    versions=dict(numpy=np.__version__, matplotlib=matplotlib.__version__, pillow=Image.__version__),
                    command=[sys.executable, "-B", "-W", "error", __file__, "--data-root", str(data_root),
                             "--trajectory", str(trajectory), "--config", str(config),
                             "--output-dir", "NEW_OUTPUT_DIRECTORY"])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/perception_kitti.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.data_root, args.trajectory, args.config, args.output_dir), indent=2))
