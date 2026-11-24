"""从一帧本地 KITTI 点云生成单个 BEV 属性图。"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from matplotlib.figure import Figure

from demo_bev_mapping import (
    CELL_SIZE, DEFAULT_SCAN, PROJECT_DIR, ROI_MAX, ROI_MIN, add_source_option, save_figure, source_label,
)
from perception_lab.pointcloud import crop_roi, load_kitti_bin
from perception_lab.visualization import (
    bev_density_grid,
    bev_height_grid,
    bev_intensity_grid,
    map_points_to_bev,
)

EXTENT = (ROI_MIN[0], ROI_MAX[0], ROI_MIN[1], ROI_MAX[1])
EMPTY_COLOR = "#b9c0c7"


def load_bev_inputs(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """返回同序的有效点、行列索引和网格尺寸。"""
    roi = crop_roi(load_kitti_bin(path), ROI_MIN, ROI_MAX)
    indices, valid, shape = map_points_to_bev(roi, EXTENT[:2], EXTENT[2:], CELL_SIZE)
    return roi[valid], indices, shape


def draw_layer(figure, axis, data, title, label, color_map, norm) -> None:
    palette = colormaps[color_map].with_extremes(bad=EMPTY_COLOR)
    image = axis.imshow(
        data, origin="lower", extent=EXTENT, interpolation="nearest",
        cmap=palette, norm=norm,
    )
    axis.set(title=title, xlabel="X (m)", ylabel="Y (m)", aspect="equal")
    figure.colorbar(image, ax=axis, label=label, pad=0.03, shrink=0.85)


def draw_height(figure, axis, height) -> None:
    norm = TwoSlopeNorm(vmin=ROI_MIN[2], vcenter=0, vmax=ROI_MAX[2])
    draw_layer(figure, axis, height, "Maximum height", "Maximum Z (m)", "RdBu_r", norm)


def intensity_limits(data: np.ndarray, bounds: tuple[float, float] = (0.0, 1.0)) -> tuple[float, float]:
    present = data[np.isfinite(data)]
    if present.size == 0:
        return bounds
    return min(bounds[0], float(present.min())), max(bounds[1], float(present.max()))


def draw_intensity(figure, axis, intensity, bounds=None) -> None:
    lower, upper = intensity_limits(intensity) if bounds is None else bounds
    draw_layer(
        figure, axis, intensity, "Mean intensity", "Mean intensity (stored scale)",
        "cividis", Normalize(vmin=lower, vmax=upper),
    )


def draw_density(figure, axis, counts, max_count=None) -> None:
    upper = int(counts.max()) if max_count is None else max_count
    draw_layer(
        figure, axis, np.ma.masked_equal(counts, 0), "Points per cell",
        "Point count (log color scale)", "viridis", LogNorm(vmin=1, vmax=max(2, upper)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", choices=("height", "intensity", "density"), default="height")
    parser.add_argument("--kitti-bin", type=Path, default=DEFAULT_SCAN)
    parser.add_argument("--output", type=Path)
    add_source_option(parser)
    args = parser.parse_args()

    points, indices, shape = load_bev_inputs(args.kitti_bin)
    if args.layer == "density":
        grid = bev_density_grid(indices, shape)
        present = grid[grid > 0]
        draw = draw_density
    else:
        layers = {
            "height": (bev_height_grid, 2, draw_height),
            "intensity": (bev_intensity_grid, 3, draw_intensity),
        }
        aggregate, column, draw = layers[args.layer]
        grid = aggregate(indices, points[:, column], shape)
        present = grid[np.isfinite(grid)]
    value_range = (float(present.min()), float(present.max())) if present.size else None
    source = source_label(args.kitti_bin, args.source)
    print(f"{source} {shape}: {len(points)} points, "
          f"{len(present)} occupied cells, {args.layer} range {value_range}")

    figure = Figure(figsize=(8.8, 5.5), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    figure.suptitle(f"BEV  |  {source}", fontsize=15)
    figure.supxlabel(f"{CELL_SIZE:g} m cells  |  Gray cells contain no returns", fontsize=10)
    draw(figure, figure.subplots(), grid)
    output = args.output or PROJECT_DIR / "outputs" / f"bev_{args.layer}_{args.kitti_bin.stem}.png"
    save_figure(figure, output)
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
