"""用 KITTI 07 相机 0 的参考位姿，核查连续转弯窗口。"""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


PROJECT = Path(__file__).resolve().parents[1]
WINDOW = 150
POSE_PATH = PROJECT / "data/kitti_odometry/poses/07.txt"
OUTPUT_DIR = PROJECT / "outputs/stage0_20261124/seq07_window"


def analyze(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回全部窗口首帧、净转角、累计绝对转角和三维路程。"""
    forward = poses[:, :, 2]
    if np.any(np.hypot(forward[:, 0], forward[:, 2]) < 1e-8):
        raise ValueError("Camera forward direction lacks a horizontal projection")
    yaw_deg = np.rad2deg(np.unwrap(np.arctan2(forward[:, 0], forward[:, 2])))
    cumulative_turn = np.r_[0.0, np.cumsum(np.abs(np.diff(yaw_deg)))]
    steps = np.linalg.norm(np.diff(poses[:, :, 3], axis=0), axis=1)
    distance = np.r_[0.0, np.cumsum(steps)]
    start = np.arange(len(poses) - WINDOW + 1)
    end = start + WINDOW - 1
    return start, yaw_deg[end] - yaw_deg[start], cumulative_turn[end] - cumulative_turn[start], distance[end] - distance[start]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, default=POSE_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="新的输出目录")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")

    raw = args.poses.read_bytes()
    if len(raw) != 176684 or crc32(raw) != 0x9D55E89E:
        raise ValueError("KITTI 07 reference file length or CRC32 differs from the official archive")
    rows = np.loadtxt(raw.splitlines(), dtype=np.float64)
    if rows.shape != (1101, 12) or not np.isfinite(rows).all():
        raise ValueError("Expected 1,101 finite camera poses of 12 values each")
    poses = rows.reshape(-1, 3, 4)
    rotation = poses[:, :, :3]
    if (not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), rtol=0, atol=1e-5)
            or not np.allclose(np.linalg.det(rotation), 1.0, rtol=0, atol=1e-5)):
        raise ValueError("Invalid camera rotation")
    starts, net_turn, abs_turn, path_m = analyze(poses)
    ranked = np.argsort(-np.abs(net_turn), kind="stable")
    start = int(ranked[0])
    end = start + WINDOW - 1
    forward = poses[:, :, 2]
    principal = np.rad2deg(np.arctan2(forward[:, 0], forward[:, 2]))
    second = int(ranked[1])
    lines = [
        f"poses/07.txt bytes={len(raw)} CRC32={crc32(raw):08x} SHA256={sha256(raw).hexdigest()}",
        f"poses={len(poses)} windows={len(starts)} frames/window={WINDOW}",
        f"selected={start:06d}..{end:06d} wrapped_endpoint_heading_deg={principal[start]:.6f},{principal[end]:.6f}",
        f"net_turn_deg={net_turn[start]:.6f} cumulative_abs_turn_deg={abs_turn[start]:.6f} travel_m={path_m[start]:.6f}",
        f"runner_up={second:06d}..{second + WINDOW - 1:06d} net_turn_deg={net_turn[second]:.6f}",
    ]

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        product = Path(temporary) / "window"
        product.mkdir()
        with (product / "windows.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("start", "end", "net_turn_deg", "cumulative_abs_turn_deg", "travel_m"))
            for i in starts:
                writer.writerow((i, i + WINDOW - 1, net_turn[i], abs_turn[i], path_m[i]))
        (product / "selection.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        x, z = poses[:, 0, 3], poses[:, 2, 3]
        fig, ax = plt.subplots(figsize=(6.8, 5.2), layout="constrained")
        ax.plot(x, z, color="#758089", linewidth=1, label="Full reference trajectory")
        ax.plot(x[start:end+1], z[start:end+1], color="#b24920", linewidth=2, label=f"Frames {start:06d}–{end:06d}")
        ax.scatter([x[start]], [z[start]], marker="o", color="#135780", label="Start")
        ax.scatter([x[end]], [z[end]], marker="x", color="#222222", label="End")
        ax.set(xlabel="Camera 0 initial X (m)", ylabel="Camera 0 initial Z (m)",
               title="KITTI Odometry 07 · selected turn window", aspect="equal")
        ax.legend(fontsize=8)
        fig.savefig(product / "window.png", dpi=150)
        plt.close(fig)
        product.rename(args.output_dir)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
