"""Voxelized accumulation with known, consecutive scan-to-first-LiDAR poses."""

from collections.abc import Sequence

import numpy as np

from perception_lab.geometry import apply_homogeneous_transform
from perception_lab.pointcloud.kitti import validate_point_cloud
from perception_lab.pointcloud.processing import voxel_downsample_with_inverse


def accumulate_local_map(scans: Sequence[np.ndarray], frame_ids, poses, segments, *, voxel_size):
    """Fuse XYZI observations into a local map and return (voxel centroids, counts).

    poses[i] takes scan i into the first scan's coordinate system. Each input
    row has unit weight. Only one unbroken segment is accepted. The caller may
    supply per-scan voxel centroids to reduce memory and angular density bias.
    """
    ids = np.asarray(frame_ids)
    tracks = np.asarray(poses)
    labels = np.asarray(segments)
    n = len(scans)
    if n == 0 or ids.shape != (n,) or ids.dtype.kind not in "iu":
        raise ValueError("Require one integral frame ID for each scan in a nonempty window")
    if any(int(b) != int(a) + 1 for a, b in zip(ids[:-1], ids[1:])):
        raise ValueError("Mapping requires consecutive frame IDs")
    if (labels.shape != (n,) or labels.dtype.kind not in "iu"
            or labels[0] < 0 or not np.all(labels == labels[0])):
        raise ValueError("Mapping requires a single uninterrupted valid segment")
    if tracks.shape != (n, 4, 4) or not np.allclose(tracks[0], np.eye(4), atol=1e-10, rtol=0):
        raise ValueError("Require scan-to-first poses with identity at the window origin")

    placed = []
    for scan, pose in zip(scans, tracks, strict=True):
        validate_point_cloud(scan, allow_empty=True)
        xyz = apply_homogeneous_transform(scan[:, :3], pose)
        placed.append(np.column_stack((xyz, scan[:, 3])))
    centroids, inverse = voxel_downsample_with_inverse(np.concatenate(placed), voxel_size)
    counts = np.bincount(inverse, minlength=len(centroids))
    return centroids, counts
