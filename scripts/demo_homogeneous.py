"""用已知教学变换核对 KITTI 04 本地三帧，并保存首帧的 XY 对照图。"""

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from perception_lab.geometry import (
    apply_homogeneous_transform,
    invert_homogeneous_transform,
    make_homogeneous_transform,
    rotation_z,
)
from perception_lab.pointcloud.kitti import load_kitti_bin


PROJECT_DIR = Path(__file__).resolve().parents[1]


def save_comparison(path: Path, original: np.ndarray, transformed: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), sharex=True, sharey=True, layout="constrained")
    try:
        radius = np.ceil(max(abs(original[:, :2]).max(), abs(transformed[:, :2]).max()) / 10) * 10
        for ax, points, title in zip(axes, (original, transformed), ("A | Original XYZ", "B | Transformed XYZ")):
            ax.scatter(points[:, 0], points[:, 1], s=0.4, color="#235984", linewidths=0)
            ax.set(xlim=(-radius, radius), ylim=(-radius, radius), xlabel="X (m)", title=title)
            ax.set_aspect("equal")
        axes[0].set_ylabel("Y (m)")
        fig.suptitle("KITTI 04 / 000000   |   XY view of all returns\n"
                     "Teaching transform: +90° about Z, translation (2, 3, 4) m")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=160, facecolor="white")
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "outputs/homogeneous_04_000000.png",
                        help="新 PNG 路径，保留已有文件")
    args = parser.parse_args()
    scans = PROJECT_DIR / "data/kitti_odometry/sequences/04/velodyne"
    b_from_a = make_homogeneous_transform(rotation_z(np.pi / 2), [2, 3, 4])
    a_from_b = invert_homogeneous_transform(b_from_a)
    for frame in ("000000", "000001", "000002"):
        cloud = load_kitti_bin(scans / f"{frame}.bin")
        cloud.setflags(write=False)
        points = cloud[:, :3]
        start = perf_counter()
        result = apply_homogeneous_transform(points, b_from_a)
        elapsed_ms = (perf_counter() - start) * 1000
        recovered = apply_homogeneous_transform(result, a_from_b)
        x, y, z = points.T.astype(np.float64)
        expected = np.column_stack((2 - y, 3 + x, 4 + z))
        reference_error = np.abs(result - expected).max()
        roundtrip_error = np.abs(recovered - points).max()
        if result.shape != points.shape or max(roundtrip_error, reference_error) > 1e-12:
            raise RuntimeError(f"Reference check failed for {frame}")
        print(f"{frame}  points={len(points)}  reference_max_m={reference_error:.3e}  "
              f"roundtrip_max_m={roundtrip_error:.3e}  forward_ms={elapsed_ms:.3f}")
        if frame == "000000":
            first_pair = points, result
    save_comparison(args.output, *first_pair)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
