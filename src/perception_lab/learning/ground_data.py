"""Row-aligned SemanticKITTI input shared by training and complete-frame inference."""

from pathlib import Path

import numpy as np

from perception_lab.evaluation.ground_metrics import GROUND_IDS, IGNORE_IDS
from perception_lab.pointcloud.kitti import load_kitti_bin, load_semantickitti_label
from perception_lab.pointcloud.processing import crop_roi_mask


def split_frames(config):
    """Expand inclusive intervals, rejecting shared frame IDs and test drives."""
    result = {}
    used = set()
    for name in ("train", "buffer", "validation", "test"):
        frames = []
        for sequence, (first, last) in config["splits"][name].items():
            if len(sequence) != 2 or not sequence.isdecimal() or not 0 <= first <= last:
                raise ValueError(f"Invalid sequence or interval in {name}")
            frames.extend((sequence, frame) for frame in range(first, last + 1))
        if not frames or used.intersection(frames):
            raise ValueError(f"Empty or overlapping {name} split")
        used.update(frames)
        result[name] = frames
    development = {seq for seq, _ in result["train"] + result["validation"]}
    if any(seq in development for seq, _ in result["test"]):
        raise ValueError("Test sequence must be held out")
    return result


def load_roi_frame(root, key, config):
    """Return normalized float32 features, decoded semantic IDs and original row IDs."""
    sequence, frame = key
    directory = Path(root) / "sequences" / sequence
    scan = load_kitti_bin(directory / "velodyne" / f"{frame:06}.bin")
    ids = load_semantickitti_label(directory / "labels" / f"{frame:06}.label",
                                  expected_points=len(scan))
    lo = np.asarray(config["roi_min"], dtype=np.float32)
    hi = np.asarray(config["roi_max"], dtype=np.float32)
    if not np.all(hi > lo):
        raise ValueError("ROI normalization needs strictly positive side lengths")
    rows = np.flatnonzero(crop_roi_mask(scan, lo, hi))
    if not len(rows):
        raise ValueError(f"No ROI points in {sequence}/{frame:06}")
    features = scan[rows]
    features[:, :3] = (features[:, :3] - (hi + lo) / 2) / ((hi - lo) / 2)
    return features, ids[rows], rows


def ground_targets(semantic_ids, definition):
    """Return float32 targets with -1 marking labels excluded from the loss."""
    targets = np.isin(semantic_ids, GROUND_IDS[definition]).astype(np.float32)
    targets[np.isin(semantic_ids, IGNORE_IDS)] = -1
    return targets


def training_rows(n, size, seed, epoch, key):
    """Sample without labels; randomness is stable for each (epoch, drive, frame)."""
    if n < 1 or size < 1:
        raise ValueError("Expected positive ROI and sample sizes")
    sequence, frame = key
    rng = np.random.default_rng([seed, epoch, int(sequence), frame])
    return rng.choice(n, size, replace=n < size)


def overfit_rows(targets, size, seed):
    """Use both classes in the tiny training-only memorization check."""
    if size < 2 or size % 2:
        raise ValueError("Balanced sample size must be positive and even")
    rng = np.random.default_rng(seed)
    half = size // 2
    groups = [np.flatnonzero(targets == v) for v in (0, 1)]
    if min(map(len, groups)) < half:
        raise ValueError("Insufficient examples of one class for the balanced smoke sample")
    subset = np.concatenate([rng.choice(rows, half, replace=False) for rows in groups])
    return rng.permutation(subset)
