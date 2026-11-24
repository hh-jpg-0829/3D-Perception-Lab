"""重现 KITTI 序列 04 三帧 ROI 与体素处理的验收实验。"""

import tracemalloc
from collections import defaultdict
from math import floor, fsum
from pathlib import Path
from statistics import median
from struct import iter_unpack
from time import perf_counter_ns
from zlib import crc32

import numpy as np

from demo_pointcloud_processing import ROI_MAX, ROI_MIN, VOXEL_SIZE
from perception_lab.pointcloud import crop_roi, crop_roi_mask, load_kitti_bin, voxel_downsample

FRAME_CRC32 = {
    "000000.bin": 0xCC8537D7,
    "000001.bin": 0x0D1182C0,
    "000002.bin": 0x56267EA9,
}
MEASURED_RUNS = 7


def compute_reference(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用标准库逐点实现参考计算，独立于 NumPy 中的分组代码。"""
    records = list(iter_unpack("<4f", raw_bytes))
    retained = []
    groups = defaultdict(list)
    for point in records:
        xyz = point[:3]
        if all(lower <= value <= upper for lower, value, upper in zip(ROI_MIN, xyz, ROI_MAX)):
            retained.append(point)
            key = tuple(floor(value / VOXEL_SIZE) for value in xyz)
            groups[key].append(point)

    centroids = []
    for key in sorted(groups):
        members = groups[key]
        centroids.append([fsum(column) / len(members) for column in zip(*members)])

    return (
        np.asarray(records, dtype=np.float32).reshape(-1, 4),
        np.asarray(retained, dtype=np.float32).reshape(-1, 4),
        np.asarray(centroids, dtype=np.float32).reshape(-1, 4),
    )


def measure(operation, *args) -> tuple[np.ndarray, float, float]:
    """先预热，测墙钟耗时中位数，再单独测分配峰值。"""
    result = operation(*args)
    elapsed_ms = []
    for _ in range(MEASURED_RUNS):
        start = perf_counter_ns()
        operation(*args)
        elapsed_ms.append((perf_counter_ns() - start) / 1_000_000)

    tracemalloc.start()
    try:
        operation(*args)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, median(elapsed_ms), peak_bytes / (1024**2)


def main() -> None:
    frames = Path(__file__).resolve().parents[1] / "data/kitti_odometry/sequences/04/velodyne"
    print(f"ROI {ROI_MIN} to {ROI_MAX}; voxel {VOXEL_SIZE:g} m; {MEASURED_RUNS} timed calls per function")
    print("frame,crc32,raw,roi,voxel,roi_ms,voxel_ms,roi_peak_MiB,voxel_peak_MiB,"
          "max_centroid_error,roi_mask_mismatches")

    for name, expected_crc in FRAME_CRC32.items():
        path = frames / name
        raw_bytes = path.read_bytes()
        checksum = crc32(raw_bytes)
        if checksum != expected_crc:
            raise ValueError(f"{name}: unexpected CRC32 {checksum:08x}")

        raw = load_kitti_bin(path)
        raw.flags.writeable = False
        mask = crop_roi_mask(raw, ROI_MIN, ROI_MAX)
        expected_mask = np.fromiter(
            (ROI_MIN[0] <= x <= ROI_MAX[0] and ROI_MIN[1] <= y <= ROI_MAX[1]
             and ROI_MIN[2] <= z <= ROI_MAX[2] for x, y, z, _ in iter_unpack("<4f", raw_bytes)),
            dtype=np.bool_, count=len(raw),
        )
        mismatches = np.count_nonzero(mask != expected_mask)
        np.testing.assert_array_equal(mask, expected_mask)
        roi, roi_ms, roi_peak = measure(crop_roi, raw, ROI_MIN, ROI_MAX)
        roi.flags.writeable = False
        voxel, voxel_ms, voxel_peak = measure(voxel_downsample, roi, VOXEL_SIZE)
        reference = compute_reference(raw_bytes)
        for actual, expected in zip((raw, roi, voxel), reference, strict=True):
            if actual.dtype != expected.dtype:
                raise ValueError(f"{name}: unexpected dtype {actual.dtype}")
            np.testing.assert_array_equal(actual, expected)

        centroid_error = np.max(np.abs(voxel - reference[2]), initial=0.0)
        print(
            f"{name},{checksum:08x},{len(raw)},{len(roi)},{len(voxel)},"
            f"{roi_ms:.3f},{voxel_ms:.3f},{roi_peak:.3f},{voxel_peak:.3f},{centroid_error:g},{mismatches}"
        )


if __name__ == "__main__":
    main()
