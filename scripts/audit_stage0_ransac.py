"""按固定首帧、ROI 和种子比较 Stage 0 前后的 RANSAC，保存逐种子结果与掩码。"""

import argparse
import csv
import hashlib
import importlib.util
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zlib import crc32

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from perception_lab.pointcloud import crop_roi, load_kitti_bin
from perception_lab.pointcloud import plane as current_plane


ROOT = Path(__file__).resolve().parents[1]
SCAN = ROOT / "data/kitti_odometry/sequences/04/velodyne/000000.bin"
SEEDS = range(20)
THRESHOLD = 0.10
ITERATIONS = 100


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(directory: Path):
    rows = read_rows(directory / "seeds.csv")
    pairs = read_rows(directory / "pairs.csv")
    with np.load(directory / "roi_masks.npz") as archive:
        masks = archive["masks"]
    if masks.dtype != np.bool_ or masks.shape != (len(SEEDS), int(rows[0]["roi_points"])):
        raise ValueError("Unexpected mask dimensions or dtype.")
    np.testing.assert_equal([int(row["seed"]) for row in rows], list(SEEDS))
    count = masks.sum(axis=1)
    np.testing.assert_equal(count, [int(row["inliers"]) for row in rows])
    ious = []
    for (i, j), pair in zip(itertools.combinations(SEEDS, 2), pairs, strict=True):
        n = np.count_nonzero(masks[i] & masks[j])
        u = np.count_nonzero(masks[i] | masks[j])
        if (i, j, n, u) != tuple(int(pair[key]) for key in ("seed_i", "seed_j", "intersection", "union")):
            raise ValueError("Pair record disagrees with the archived masks.")
        ious.append(n / u)
    np.testing.assert_array_equal(ious, [float(row["iou"]) for row in pairs])
    rmse = np.array([float(row["rmse_m"]) for row in rows])
    times = np.array([float(row["fit_ms"]) for row in rows])
    return dict(version=directory.name, count_min=count.min(), count_max=count.max(),
                count_span=np.ptp(count), count_mean=count.mean(), rmse_min_m=rmse.min(),
                rmse_max_m=rmse.max(), rmse_mean_m=rmse.mean(), min_iou=min(ious),
                median_iou=np.median(ious), median_ms=np.median(times), min_ms=times.min(),
                max_ms=times.max(), total_fit_s=times.sum()/1000)


def run_sweep(output: Path, snapshot: Path | None):
    module = current_plane
    if snapshot is not None:
        spec = importlib.util.spec_from_file_location("stage0_plane_snapshot", snapshot)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    checksum = crc32(SCAN.read_bytes())
    if checksum != 0xCC8537D7:
        raise ValueError("Expected the archived KITTI 04/000000.bin CRC32.")
    raw = load_kitti_bin(SCAN)
    xyz = crop_roi(raw, (-10, -12, -2.5), (35, 12, 2))[:, :3]
    source_sha = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    print(f"04/000000 {len(raw)=} {len(xyz)=} crc32={checksum:08x} source_sha256={source_sha}")
    rows, masks = [], []
    for seed in SEEDS:
        start = perf_counter()
        plane, mask = module.fit_plane_ransac(xyz, distance_threshold=THRESHOLD,
                                              max_iterations=ITERATIONS, seed=seed)
        elapsed = (perf_counter() - start) * 1e3
        a, b, c, d = plane
        x, y, z = xyz.T.astype(np.float64)
        distances = np.abs(a * x + b * y + c * z + d)
        np.testing.assert_array_equal(mask, distances <= THRESHOLD)
        np.testing.assert_allclose(np.linalg.norm(plane[:3]), 1.0, atol=1e-12, rtol=0)
        count = int(mask.sum())
        rmse = float(np.sqrt(np.mean(distances[mask] ** 2)))
        rows.append(dict(seed=seed, inliers=count, rmse_m=rmse, fit_ms=elapsed,
                         a=a, b=b, c=c, d=d, roi_points=len(xyz), threshold_m=THRESHOLD,
                         iterations=ITERATIONS, source_sha256=source_sha))
        masks.append(mask)
        print(f"seed={seed:02d} count={count} rmse_m={rmse:.8f} fit_ms={elapsed:.3f}")
    pairs = []
    for i, j in itertools.combinations(SEEDS, 2):
        overlap = np.count_nonzero(masks[i] & masks[j])
        union = np.count_nonzero(masks[i] | masks[j])
        pairs.append(dict(seed_i=i, seed_j=j, intersection=overlap, union=union, iou=overlap/union))
    write_rows(output / "seeds.csv", rows)
    write_rows(output / "pairs.csv", pairs)
    np.savez_compressed(output / "roi_masks.npz", masks=np.stack(masks))
    print("minimum pairwise IoU:", min(pairs, key=lambda row: row["iou"]))


def plot_comparison(before: Path, after: Path, output: Path):
    fig = Figure(figsize=(12, 6.4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2).flat
    ax_count, ax_rmse, ax_time, ax_iou = axes
    for path, label, color, marker in ((before, "Before", "#365a91", "o"),
                                       (after, "After", "#a84a16", "x")):
        rows = read_rows(path / "seeds.csv")
        seeds = [int(r["seed"]) for r in rows]
        for axis, key, factor in ((ax_count, "inliers", 1), (ax_rmse, "rmse_m", 100),
                                  (ax_time, "fit_ms", 1)):
            axis.scatter(seeds, [float(r[key])*factor for r in rows], color=color,
                         marker=marker, label=label, s=26)
            axis.set_xlabel("Random seed")
            axis.set_xticks([0, 5, 10, 15, 19])
        ious = sorted(float(r["iou"]) for r in read_rows(path / "pairs.csv"))
        ax_iou.plot(range(1, len(ious)+1), ious, color=color,
                    linestyle="-" if path == before else "--", label=label)
    ax_count.set_ylabel("Inlier count")
    ax_rmse.set_ylabel("Inlier distance RMSE (cm)")
    ax_time.set_ylabel("Fit time (ms)")
    ax_iou.set(xlabel="Seed pairs ranked by IoU (190 pairs)", ylabel="Mask IoU", ylim=(0, 1.02))
    for axis in (ax_count, ax_rmse, ax_time, ax_iou):
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle("KITTI Odometry 04 / 000000   |   20 seeds, 100 samples, 0.10 m threshold")
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("output_dir", type=Path)
    run.add_argument("--snapshot", type=Path, help="可信的本地历史 plane.py 副本")
    plot = commands.add_parser("plot")
    plot.add_argument("before", type=Path)
    plot.add_argument("after", type=Path)
    plot.add_argument("output", type=Path)
    summary = commands.add_parser("summary")
    summary.add_argument("output", type=Path)
    summary.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "plot":
        plot_comparison(args.before, args.after, args.output)
    elif args.command == "summary":
        write_rows(args.output, [summarize(path) for path in args.directories])
        print(f"Checked all seed counts and pairwise IoUs. Saved {args.output}")
    else:
        if args.output_dir.exists():
            parser.error("Choose a new output directory.")
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir.parent) as tmp:
            staged = Path(tmp) / "results"
            staged.mkdir()
            run_sweep(staged, args.snapshot)
            staged.rename(args.output_dir)
