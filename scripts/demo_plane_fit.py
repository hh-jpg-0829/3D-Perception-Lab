"""在本地 KITTI 04 的前三帧上拟合主平面，保存参数、支持率和距离分布。"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from perception_lab.pointcloud import crop_roi, fit_plane_ransac, load_kitti_bin
from perception_lab.run_artifacts import publish_directory

PROJECT = Path(__file__).resolve().parents[1]
SCANS = PROJECT / "data/kitti_odometry/sequences/04/velodyne"
FRAMES = ("000000", "000001", "000002")
LOWER = (-10, -12, -2.5)
UPPER = (35, 12, 2)
THRESHOLD = 0.10
ITERATIONS = 100
SEED = 7


def render(output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    fig = Figure(figsize=(11.6, 4.8), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    profile, cdf = fig.subplots(1, 2)
    fig.suptitle("Dominant plane fit  |  KITTI Odometry 04", fontsize=16)
    rows = []
    for i, frame in enumerate(FRAMES):
        raw = load_kitti_bin(SCANS / f"{frame}.bin")
        xyz = crop_roi(raw, LOWER, UPPER)[:, :3]
        start = perf_counter()
        plane, mask = fit_plane_ransac(xyz, distance_threshold=THRESHOLD,
                                       max_iterations=ITERATIONS, seed=SEED)
        fit_ms = 1000 * (perf_counter() - start)
        distances = np.abs(xyz @ plane[:3] + plane[3])
        if not np.array_equal(mask, distances <= THRESHOLD):
            raise RuntimeError("Returned mask disagrees with the plane distances.")
        support = np.count_nonzero(mask)
        fraction = support / len(xyz)
        rmse = np.sqrt(np.mean(distances[mask] ** 2))
        row = dict(frame=frame, raw=len(raw), roi=len(xyz), inliers=support,
                   support_fraction=fraction, inlier_rmse_m=rmse,
                   a=plane[0], b=plane[1], c=plane[2], d_m=plane[3],
                   threshold_m=THRESHOLD, iterations=ITERATIONS, seed=SEED, fit_ms=fit_ms)
        rows.append(row)
        print(f"{frame}: {len(xyz):,} ROI, {support:,} inliers ({fraction:.2%}), "
              f"RMSE {rmse:.5f} m, {fit_ms:.1f} ms, plane {plane}")

        if i == 0:
            strip = xyz[np.abs(xyz[:, 1]) <= 0.5]
            profile.scatter(strip[:, 0], strip[:, 2], s=3, linewidths=0,
                            color="#557581", label=f"Returns within |Y| ≤ 0.5 m (n={len(strip):,})")
            a, _, c, d = plane
            # 在切片中心 Y=0 作 XZ 交线。竖直平面的交线单独处理。
            if abs(c) > 1e-12:
                x = np.array([LOWER[0], UPPER[0]])
                profile.plot(x, -(a * x + d) / c, color="#a83623", label="Fit at Y = 0")
            elif abs(a) > 1e-12:
                profile.axvline(-d / a, color="#a83623", label="Fit at Y = 0")
        cdf.step(np.sort(distances), 100 * np.arange(1, len(xyz) + 1) / len(xyz),
                 where="post", color=("#135c80", "#9b4619", "#554281")[i],
                 linestyle=("-", "--", ":")[i], label=f"{frame}   {fraction:.2%}")

    profile.set(title="Frame 000000 · central longitudinal slice", xlabel="X (m)",
                ylabel="Z (m)", xlim=(LOWER[0], UPPER[0]), ylim=(LOWER[2], UPPER[2]))
    cdf.axvline(THRESHOLD, color="#333333", linewidth=1, label="0.10 m threshold")
    cdf.set_xscale("symlog", linthresh=0.15)
    cdf.set_xticks([0, 0.1, 0.3, 1, 3], labels=["0", "0.1", "0.3", "1", "3"])
    cdf.set(title="All ROI points · distance distribution", xlabel="Absolute plane distance (m)",
            ylabel="Cumulative share of ROI points (%)", ylim=(0, 102), xlim=(0, None))
    for axis in (profile, cdf):
        axis.grid(alpha=0.18)
        axis.legend(fontsize=8, loc="best")
    fig.supxlabel("Left: slice shown with independent axis scales.    "
                  "Right: linear distance axis to 0.15 m, logarithmic beyond.", fontsize=9)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        product = Path(tmp) / "result"
        product.mkdir()
        fig.savefig(product / "plane_residuals.png", dpi=160)
        with (product / "planes.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        publish_directory(product, output_dir)
    print(f"Saved: {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/plane_fit_04",
                        help="新建的结果目录")
    render(parser.parse_args().output_dir)
