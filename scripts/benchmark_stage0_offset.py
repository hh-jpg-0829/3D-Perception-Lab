"""Compare four frozen/experimental RANSAC configurations on the three local KITTI 04 scans."""

import argparse
import csv
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from zlib import crc32

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import experiment_plane_offset
from perception_lab.pointcloud import crop_roi, load_kitti_bin, plane


FRAMES = {"000000": 0xCC8537D7, "000001": 0x0D1182C0, "000002": 0x56267EA9}
SEEDS = range(20)
OPTIONS = {"distance_threshold": 0.10, "max_iterations": 100}
ROI = ((-10, -12, -2.5), (35, 12, 2))


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def snapshot(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fit_plane_ransac


def table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def comparison_figure(rows, path):
    fig = Figure(figsize=(11, 7), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3, sharex=True, sharey="row")
    for col, frame in enumerate(FRAMES):
        axes[0, col].set_title(f"KITTI 04 / {frame}")
        for key, label, marker, color in (
            ("strict", "Strict SVD", "o", "#205982"),
            ("offset", "Offset fallback", "x", "#9b4300"),
        ):
            data = sorted((r for r in rows if r["frame"] == frame and r["method"] == key),
                          key=lambda r: r["seed"])
            for ax, metric in zip(axes[:, col], ("inliers", "fit_ms"), strict=True):
                ax.scatter([r["seed"] for r in data], [r[metric] for r in data],
                           marker=marker, color=color, s=28, label=label)
                ax.grid(alpha=0.2)
                ax.set_xticks([0, 5, 10, 15, 19])
        axes[1, col].set_xlabel("Random seed")
    axes[0, 0].set_ylabel("Geometric inliers (points)")
    axes[1, 0].set_ylabel("Fit time (ms)")
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Plane fitting on three consecutive scans | 100 draws per seed, threshold 0.10 m")
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=150)


def run(args):
    methods = {"legacy": snapshot(args.legacy), "strict_frozen": snapshot(args.frozen),
               "strict": plane.fit_plane_ransac, "offset": experiment_plane_offset.fit_plane_offset_experiment}
    sources = {key: {"path": str(Path(path).resolve()), "sha256": file_hash(path)}
               for key, path in zip(methods, (args.legacy, args.frozen, plane.__file__,
                                               experiment_plane_offset.__file__), strict=True)}
    args.output.mkdir(parents=True, exist_ok=False)
    rows, pairs, summary, scans = [], [], [], {}
    for frame_index, (frame, checksum) in enumerate(FRAMES.items()):
        scan = args.scan_dir / f"{frame}.bin"
        if crc32(scan.read_bytes()) != checksum:
            raise ValueError(f"Unexpected KITTI scan CRC32: {scan}")
        raw = load_kitti_bin(scan)
        xyz = np.ascontiguousarray(crop_roi(raw, *ROI)[:, :3], dtype=np.float64)
        scans[frame] = dict(path=str(scan.resolve()), sha256=file_hash(scan), crc32=f"{checksum:08x}",
                            raw_points=len(raw), roi_points=len(xyz))
        masks = {name: [] for name in methods}
        for fit in methods.values():
            fit(xyz, **OPTIONS, seed=20)  # Warm-up excluded from the experiment.
        for seed in SEEDS:
            order = list(methods)
            shift = (frame_index + seed) % len(order)
            for name in order[shift:] + order[:shift]:
                start = perf_counter_ns()
                result = methods[name](xyz, **OPTIONS, seed=seed)
                elapsed_ms = (perf_counter_ns() - start) / 1e6
                coeff, mask = result[:2]
                residuals = np.abs(xyz @ coeff[:3] + coeff[3])
                np.testing.assert_array_equal(mask, residuals <= OPTIONS["distance_threshold"])
                np.testing.assert_allclose(np.linalg.norm(coeff[:3]), 1.0, atol=1e-12, rtol=0)
                row = dict(frame=frame, method=name, seed=seed, inliers=int(mask.sum()),
                           rmse_m=float(np.sqrt(np.mean(residuals[mask] ** 2))), fit_ms=elapsed_ms)
                row.update(zip(("a", "b", "c", "d"), coeff, strict=True))
                if name == "offset":
                    row.update(result[2])
                rows.append(row)
                masks[name].append(mask)
            np.testing.assert_array_equal(masks["strict"][-1], masks["strict_frozen"][-1])
        np.savez_compressed(args.output / f"masks_{frame}.npz", **masks)
        for name, local in masks.items():
            frame_pairs = []
            for i, j in combinations(SEEDS, 2):
                intersection = np.count_nonzero(local[i] & local[j])
                union = np.count_nonzero(local[i] | local[j])
                frame_pairs.append(dict(frame=frame, method=name, seed_i=i, seed_j=j,
                                        intersection=intersection, union=union, iou=intersection / union))
            pairs.extend(frame_pairs)
            data = [r for r in rows if r["method"] == name and r["frame"] == frame]
            counts = [r["inliers"] for r in data]
            rmse = [r["rmse_m"] for r in data]
            ious = [r["iou"] for r in frame_pairs]
            worst = min(frame_pairs, key=lambda pair: pair["iou"])
            summary.append(dict(frame=frame, method=name, min_inliers=min(counts), max_inliers=max(counts),
                                span=max(counts) - min(counts), median_inliers=np.median(counts),
                                min_iou=min(ious), median_iou=np.median(ious),
                                worst_seed_i=worst["seed_i"], worst_seed_j=worst["seed_j"],
                                min_rmse_m=min(rmse), max_rmse_m=max(rmse), median_rmse_m=np.median(rmse),
                                median_fit_ms=np.median([r["fit_ms"] for r in data])))
        print(f"{frame}: {len(xyz)} ROI points, {len(SEEDS)} seeds, four methods verified", flush=True)
    table(args.output / "per_seed.csv", rows)
    table(args.output / "pairwise_iou.csv", pairs)
    table(args.output / "summary.csv", summary)
    comparison_figure(rows, args.output / "comparison.png")
    with (args.output / "protocol.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(python=sys.executable, numpy=np.__version__, module_sources=sources,
                       runner_sha256=file_hash(__file__), roi=ROI, scans=scans, seeds=list(SEEDS),
                       warmup_seed=20, timing="perf_counter_ns; cyclic order; fitting only",
                       **OPTIONS), stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-dir", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True, help="Trusted historical plane.py")
    parser.add_argument("--frozen", type=Path, required=True, help="Trusted pre-optimization strict SVD source")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
