"""把一帧 KITTI 点云映射到 BEV，并保存 XY 散点与布尔占用网格。"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from perception_lab.pointcloud import crop_roi, load_kitti_bin
from perception_lab.visualization import map_points_to_bev

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SCAN = PROJECT_DIR / "data/kitti_odometry/sequences/04/velodyne/000000.bin"
ROI_MIN = (-10, -12, -2.5)
ROI_MAX = (35, 12, 2.0)
CELL_SIZE = 0.25


def source_label(path: Path, source: str = "auto") -> str:
    """项目已知数据用 KITTI 标识，其余文件按调用者声明的来源标记。"""
    path = path.resolve()
    sequence_root = PROJECT_DIR / "data" / "kitti_odometry" / "sequences"
    if source == "auto":
        if (path.parent.name == "velodyne" and path.parent.parent.parent == sequence_root
                and path.parent.parent.name.isdigit()):
            source = "kitti"
        else:
            source = "local"
    labels = {"kitti": "KITTI Odometry", "simulated": "Simulated", "local": "Local XYZI"}
    frame = f"{path.parent.parent.name}/{path.name}" if path.parent.name == "velodyne" else path.name
    return f"{labels[source]} | {frame}"


def add_source_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source", choices=("auto", "kitti", "simulated"), default="auto",
        help="可指定 KITTI Odometry 或模拟数据，默认仅识别项目内的 KITTI 序列目录",
    )


def save_figure(figure: Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=160, metadata={"Title": figure.get_suptitle()})


def save_mapping_figure(points: np.ndarray, occupied: np.ndarray, source: str, output: Path) -> None:
    x_range = (ROI_MIN[0], ROI_MAX[0])
    y_range = (ROI_MIN[1], ROI_MAX[1])
    height, width = occupied.shape
    figure = Figure(figsize=(12, 4.8), layout="constrained", facecolor="white")
    figure.get_layout_engine().set(w_pad=0.10, h_pad=0.12, wspace=0.07)
    FigureCanvasAgg(figure)
    figure.suptitle(f"BEV grid mapping  |  {source}", fontsize=16)
    figure.supxlabel(
        f"Grid {height} rows × {width} columns  |  {CELL_SIZE:g} m cells  |  "
        f"Row 0 starts at Y = {y_range[0]:g} m  |  Z filter [{ROI_MIN[2]:g}, {ROI_MAX[2]:g}] m",
        fontsize=10,
    )

    scatter, grid = figure.subplots(1, 2, sharex=True, sharey=True)
    scatter.scatter(points[:, 0], points[:, 1], s=1.0, linewidths=0, color="#155775")
    scatter.set_title(f"Valid XY points · {len(points):,}")

    palette = ListedColormap(["#eef2f5", "#155775"])
    image = grid.imshow(
        occupied, origin="lower", extent=(*x_range, *y_range), interpolation="nearest",
        cmap=palette, norm=BoundaryNorm([-0.5, 0.5, 1.5], palette.N),
    )
    grid.set_title(f"BEV cells · {np.count_nonzero(occupied):,} occupied")
    scatter.set_ylabel("Y (m) · rows")
    for axis in (scatter, grid):
        axis.set(xlabel="X (m) · columns", xlim=x_range, ylim=y_range, aspect="equal")
        axis.tick_params(labelsize=9)
    key = figure.colorbar(image, ax=grid, ticks=[0, 1], shrink=0.67, pad=0.04)
    key.ax.set_yticklabels(["Empty", "Occupied"])
    key.ax.tick_params(labelsize=9)

    save_figure(figure, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti-bin", type=Path, default=DEFAULT_SCAN, help="本地 Velodyne 帧路径")
    parser.add_argument("--output", type=Path, help="新建的 PNG 路径")
    add_source_option(parser)
    args = parser.parse_args()
    path = args.kitti_bin
    output = args.output or PROJECT_DIR / "outputs" / f"bev_mapping_{path.stem}.png"

    raw = load_kitti_bin(path)
    roi = crop_roi(raw, ROI_MIN, ROI_MAX)
    x_range = (ROI_MIN[0], ROI_MAX[0])
    y_range = (ROI_MIN[1], ROI_MAX[1])
    indices, valid, shape = map_points_to_bev(roi, x_range, y_range, CELL_SIZE)
    occupied = np.zeros(shape, dtype=bool)
    occupied[indices[:, 0], indices[:, 1]] = True

    source = source_label(path, args.source)
    print(f"Input: {source}")
    print(f"Grid: {shape[0]} rows x {shape[1]} columns, cell size {CELL_SIZE:g} m")
    print(f"Points: {len(raw):,} raw -> {len(roi):,} ROI -> {len(indices):,} mapped")
    print(f"BEV outside: {len(roi) - len(indices):,}; occupied cells: {np.count_nonzero(occupied):,}")
    save_mapping_figure(roi[valid], occupied, source, output)
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
