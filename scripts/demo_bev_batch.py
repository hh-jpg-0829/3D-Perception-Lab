"""批量生成 KITTI BEV 四联图和逐帧统计。"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from demo_bev_layers import (
    EMPTY_COLOR,
    EXTENT,
    draw_density,
    draw_height,
    draw_intensity,
    intensity_limits,
    load_bev_inputs,
)
from demo_bev_mapping import CELL_SIZE, DEFAULT_SCAN, PROJECT_DIR, add_source_option, save_figure, source_label
from perception_lab.visualization import bev_density_grid, bev_height_grid, bev_intensity_grid
from perception_lab.run_artifacts import publish_directory

DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "bev_kitti_04"
CSV_FIELDS = ("frame", "rows", "columns", "mapped_points", "occupied_cells",
              "max_points_per_cell", "figure", "source")


def shared_limits(paths: list[Path]) -> tuple[tuple[float, float], int]:
    intensity_range = (0.0, 1.0)
    max_count = 2
    for path in paths:
        points, indices, shape = load_bev_inputs(path)
        intensity = bev_intensity_grid(indices, points[:, 3], shape)
        counts = bev_density_grid(indices, shape)
        intensity_range = intensity_limits(intensity, intensity_range)
        max_count = max(max_count, int(counts.max()))
    return intensity_range, max_count


def draw_occupancy(figure, axis, counts: np.ndarray) -> None:
    palette = ListedColormap([EMPTY_COLOR, "#155775"])
    occupied = counts > 0
    picture = axis.imshow(
        occupied, origin="lower", extent=EXTENT, interpolation="nearest",
        cmap=palette, norm=BoundaryNorm([-0.5, 0.5, 1.5], palette.N),
    )
    axis.set(title=f"Occupied cells · {np.count_nonzero(occupied):,}",
             xlabel="X (m)", ylabel="Y (m)", aspect="equal")
    key = figure.colorbar(picture, ax=axis, ticks=[0, 1], pad=0.03, shrink=0.85)
    key.ax.set_yticklabels(["Empty", "Occupied"])


def render_frame(
    path: Path, output: Path, intensity_range: tuple[float, float], max_count: int, source: str = "auto"
) -> tuple:
    points, indices, shape = load_bev_inputs(path)
    height = bev_height_grid(indices, points[:, 2], shape)
    intensity = bev_intensity_grid(indices, points[:, 3], shape)
    counts = bev_density_grid(indices, shape)

    figure = Figure(figsize=(12, 7.6), layout="constrained", facecolor="white")
    figure.get_layout_engine().set(w_pad=0.13, h_pad=0.10, wspace=0.08, hspace=0.07)
    FigureCanvasAgg(figure)
    label = source_label(path, source)
    figure.suptitle(f"BEV  |  {label}  |  {len(points):,} mapped points", fontsize=16)
    figure.supxlabel(f"{CELL_SIZE:g} m cells  |  Gray cells contain no returns", fontsize=10)
    axes = figure.subplots(2, 2, sharex=True, sharey=True)
    draw_occupancy(figure, axes[0, 0], counts)
    draw_height(figure, axes[0, 1], height)
    draw_intensity(figure, axes[1, 0], intensity, intensity_range)
    draw_density(figure, axes[1, 1], counts, max_count)
    for axis in axes.flat:
        axis.label_outer()
    save_figure(figure, output)
    return (path.name, *shape, len(points), int(np.count_nonzero(counts)),
            int(counts.max()), output.name, label)


def render_batch(kitti_dir: Path, output_dir: Path, source: str = "auto") -> int:
    """按文件名排序处理帧，全部生成后发布新的输出目录。"""
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    paths = sorted(path for path in kitti_dir.glob("*.bin") if path.is_file())
    if not paths:
        raise ValueError(f"No .bin frames found in {kitti_dir}")
    intensity_range, max_count = shared_limits(paths)
    print(f"Intensity color range: {intensity_range[0]:g} to {intensity_range[1]:g}; "
          f"point count color range: 1 to {max_count}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bev-batch-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "results"
        staging.mkdir()
        with (staging / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(CSV_FIELDS)
            for path in paths:
                row = render_frame(path, staging / f"bev_{path.stem}.png", intensity_range, max_count, source)
                writer.writerow(row)
                _, rows, columns, mapped, occupied, peak, _, label = row
                print(f"{label}: {rows}x{columns}, {mapped:,} mapped, "
                      f"{occupied:,} occupied, max {peak} points/cell")
        publish_directory(staging, output_dir)
    return len(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti-dir", type=Path, default=DEFAULT_SCAN.parent)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    add_source_option(parser)
    args = parser.parse_args()
    start = perf_counter()
    try:
        frames = render_batch(args.kitti_dir, args.output_dir, args.source)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {frames} figures and summary.csv to {args.output_dir.resolve()} "
          f"in {perf_counter() - start:.3f} s")


if __name__ == "__main__":
    main()
