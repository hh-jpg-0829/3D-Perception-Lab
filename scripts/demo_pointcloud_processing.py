"""用本地 KITTI 点云演示 ROI 裁剪与体素降采样。"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from perception_lab.pointcloud import crop_roi, load_kitti_bin, voxel_downsample

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SCAN = PROJECT_DIR / "data/kitti_odometry/sequences/04/velodyne/000000.bin"
ROI_MIN = (-10, -12, -2.5)
ROI_MAX = (35, 12, 2.0)
VOXEL_SIZE = 0.5


def save_comparison(
    raw: np.ndarray,
    cropped: np.ndarray,
    sampled: np.ndarray,
    source: str,
    output_path: Path,
) -> None:
    figure = Figure(figsize=(12, 7.5), layout="constrained", facecolor="white")
    figure.get_layout_engine().set(w_pad=0.10, h_pad=0.10, hspace=0.08)
    FigureCanvasAgg(figure)
    figure.suptitle(f"ROI crop and voxel downsampling  |  {source}", fontsize=16)
    figure.supxlabel(
        f"ROI bounds (m)    X [{ROI_MIN[0]:g}, {ROI_MAX[0]:g}]    "
        f"Y [{ROI_MIN[1]:g}, {ROI_MAX[1]:g}]    Z [{ROI_MIN[2]:g}, {ROI_MAX[2]:g}]",
        fontsize=10,
    )

    grid = figure.add_gridspec(2, 2, width_ratios=(1.05, 1.15))
    overview = figure.add_subplot(grid[:, 0])
    roi_view = figure.add_subplot(grid[0, 1])
    voxel_view = figure.add_subplot(grid[1, 1], sharex=roi_view, sharey=roi_view)
    intensity_scale = Normalize(vmin=float(raw[:, 3].min()), vmax=float(raw[:, 3].max()))

    views = (
        (overview, raw, "Full scan (wide view)"),
        (roi_view, cropped, "ROI crop (shared zoom)"),
        (voxel_view, sampled, f"ROI + {VOXEL_SIZE:g} m voxels (shared zoom)"),
    )
    for axis, points, title in views:
        markers = axis.scatter(
            points[:, 0], points[:, 1], c=points[:, 3], norm=intensity_scale,
            cmap="viridis", s=1.8, linewidths=0,
        )
        axis.set(title=f"{title}\n{len(points):,} points", ylabel="Y (m)", aspect="equal")
        axis.set_axisbelow(True)
        axis.grid(color="#d8e0e8", linewidth=0.65)
        axis.tick_params(labelsize=9)

    overview.add_patch(Rectangle(
        ROI_MIN[:2], ROI_MAX[0] - ROI_MIN[0], ROI_MAX[1] - ROI_MIN[1],
        fill=False, edgecolor="#c25116", linestyle="--", linewidth=1.7,
        label="ROI footprint in XY",
    ))
    overview.legend(loc="lower left", fontsize=8)
    overview.set_xlabel("X (m)")
    roi_view.set(
        xlim=(ROI_MIN[0] - 1, ROI_MAX[0] + 1),
        ylim=(ROI_MIN[1] - 1, ROI_MAX[1] + 1),
    )
    roi_view.tick_params(labelbottom=False)
    voxel_view.set_xlabel("X (m)")
    figure.colorbar(
        markers, ax=[overview, roi_view, voxel_view],
        label="Intensity (voxel color is the mean)", shrink=0.82,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti-bin", type=Path, default=DEFAULT_SCAN, help="本地 Velodyne 帧路径")
    args = parser.parse_args()
    path = args.kitti_bin

    raw = load_kitti_bin(path)
    cropped = crop_roi(raw, ROI_MIN, ROI_MAX)
    sampled = voxel_downsample(cropped, VOXEL_SIZE)
    source = path.name
    if path.parent.name == "velodyne":
        source = f"{path.parent.parent.name}/{path.name}"

    output_path = PROJECT_DIR / "outputs" / f"point_cloud_processing_{path.stem}.png"
    print(f"Input: {source} ({raw.dtype})")
    print(f"ROI bounds (m): {ROI_MIN} to {ROI_MAX}")
    print(f"Voxel size (m): {VOXEL_SIZE:g}")
    print(f"Points: {len(raw):,} raw -> {len(cropped):,} ROI -> {len(sampled):,} voxel centroids")
    save_comparison(raw, cropped, sampled, source, output_path)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
