"""把模拟点云或本地 KITTI Velodyne 单帧保存为 PNG。"""

import argparse
from pathlib import Path
from pprint import pprint
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray

from perception_lab.pointcloud import get_point_cloud_info, load_kitti_bin


def make_simulated_points() -> NDArray[np.float32]:
    """用规则网格生成相交的水平面与竖直面。"""
    floor_x, floor_y = np.meshgrid(np.linspace(0, 20, 45), np.linspace(-6, 6, 31))
    floor = np.column_stack((
        floor_x.ravel(), floor_y.ravel(), np.zeros(floor_x.size),
        np.full(floor_x.size, 0.25),
    ))

    wall_x, wall_z = np.meshgrid(np.linspace(5, 17, 37), np.linspace(0, 4, 17))
    wall = np.column_stack((
        wall_x.ravel(), np.full(wall_x.size, 4), wall_z.ravel(),
        0.4 + 0.1 * wall_z.ravel(),
    ))
    return np.vstack((floor, wall)).astype("<f4")


def save_plot(points: NDArray[np.float32], title: str, output_path: Path) -> None:
    x, y, z, intensity = points.T
    marker_size = 1.5 if len(points) > 10_000 else 8

    figure = Figure(figsize=(11, 5.6), layout="constrained", facecolor="white")
    figure.get_layout_engine().set(w_pad=0.16, h_pad=0.15, wspace=0.12)
    FigureCanvasAgg(figure)
    figure.suptitle(f"{title}  |  {len(points):,} points", fontsize=14)
    axes_3d = figure.add_subplot(1, 2, 1, projection="3d", proj_type="ortho")
    axes_xy = figure.add_subplot(1, 2, 2)

    markers = axes_3d.scatter(
        x, y, z, c=intensity, cmap="viridis", s=marker_size,
        linewidths=0, depthshade=False,
    )
    axes_3d.set_title("3D orthographic view")
    axes_3d.set_xlabel("X (m)", labelpad=10)
    axes_3d.set_ylabel("Y (m)", labelpad=10)
    axes_3d.set_zlabel("Z (m)", labelpad=7)
    axes_3d.tick_params(labelsize=8, pad=2)
    axes_3d.xaxis.set_major_locator(MaxNLocator(5))
    axes_3d.yaxis.set_major_locator(MaxNLocator(5))
    axes_3d.zaxis.set_major_locator(MaxNLocator(2))
    axes_3d.set_aspect("equal", adjustable="box")

    axes_xy.scatter(
        x, y, c=intensity, cmap=markers.cmap, norm=markers.norm,
        s=marker_size, linewidths=0,
    )
    axes_xy.set(title="XY top view", xlabel="X (m)", ylabel="Y (m)", aspect="equal")
    figure.colorbar(markers, ax=[axes_3d, axes_xy], label="Intensity (stored value)", shrink=0.75)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti-bin", type=Path, help="本地 KITTI 格式 .bin 的路径")
    args = parser.parse_args()

    if args.kitti_bin is None:
        with TemporaryDirectory(prefix="perception_lab_simulated_") as directory:
            simulated_path = Path(directory) / "simulated_points.bin"
            make_simulated_points().tofile(simulated_path)
            points = load_kitti_bin(simulated_path)
        source = "Simulated point cloud"
        filename = "point_cloud_simulated.png"
    else:
        points = load_kitti_bin(args.kitti_bin)
        source = f"KITTI-format input: {args.kitti_bin.name}"
        filename = f"point_cloud_input_{args.kitti_bin.stem}.png"

    output_path = Path(__file__).resolve().parents[1] / "outputs" / filename
    print(source)
    pprint(get_point_cloud_info(points), sort_dicts=False)
    save_plot(points, source, output_path)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
