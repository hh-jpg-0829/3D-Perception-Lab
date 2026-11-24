"""Configured single-scan perception pipeline, preserving the raw ROI row indices."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import yaml

from .clustering import ClusterAABB, cluster_aabbs, dbscan
from .ground import GroundConfig, segment_ground_piecewise, segment_ground_single
from .processing import crop_roi_mask, voxel_downsample_with_inverse


@dataclass
class PipelineResult:
    roi_rows: np.ndarray
    roi: np.ndarray
    ground_mask: np.ndarray
    voxel_points: np.ndarray
    voxel_labels: np.ndarray
    point_labels: np.ndarray
    boxes: tuple[ClusterAABB, ...]
    timings_ms: dict[str, float]


def load_pipeline_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping of pipeline settings.")
    for section in ("roi", "ground", "voxel", "dbscan", "aabb"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing pipeline configuration section: {section}")
    if config["ground"]["method"] not in ("single", "piecewise"):
        raise ValueError("Ground method must be single or piecewise.")
    GroundConfig(**config["ground"]["parameters"])
    return config


def run_pipeline(raw, config):
    """Apply ROI → ground → non-ground voxels → DBSCAN → geometry to an (N,4) scan.

    point_labels indexes the original ROI rows. Ground is -2, DBSCAN noise is -1,
    and every other row inherits its voxel's cluster ID. AABB filters only affect boxes.
    """
    times = [perf_counter_ns()]
    roi_rows = np.flatnonzero(crop_roi_mask(raw, **config["roi"]))
    roi = raw[roi_rows]
    times.append(perf_counter_ns())
    ground = config["ground"]
    methods = {"single": segment_ground_single, "piecewise": segment_ground_piecewise}
    _, mask = methods[ground["method"]](roi[:, :3], config=GroundConfig(**ground["parameters"]),
                                         seed=ground["seed"])
    times.append(perf_counter_ns())
    nonground = roi[~mask]
    voxels, inverse = voxel_downsample_with_inverse(nonground, config["voxel"]["voxel_size"])
    times.append(perf_counter_ns())
    labels = dbscan(voxels[:, :3], **config["dbscan"])
    point_labels = np.full(len(roi), -2, dtype=np.int64)
    point_labels[~mask] = labels[inverse]
    times.append(perf_counter_ns())
    boxes = cluster_aabbs(voxels[:, :3], labels, **config["aabb"])
    times.append(perf_counter_ns())
    timings = {key: (end - start) / 1e6 for key, start, end in
               zip(("roi", "ground", "voxel", "dbscan", "aabb"), times[:-1], times[1:], strict=True)}
    return PipelineResult(roi_rows, roi, mask, voxels, labels, point_labels, boxes, timings)
