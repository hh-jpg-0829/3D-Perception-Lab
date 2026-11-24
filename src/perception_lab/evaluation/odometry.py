"""Internal trajectory errors for time-matched, contiguous KITTI Odometry poses."""

import numpy as np

from perception_lab.geometry import invert_homogeneous_transform


def _poses(values, name):
    """Convert KITTI rows or a stack of homogeneous poses to validated float64."""
    array = np.asarray(values)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    array = np.asarray(array, dtype=np.float64)
    if array.ndim == 2 and array.shape[1] == 12:
        array = array.reshape(-1, 3, 4)
    if array.ndim == 3 and array.shape[1:] == (3, 4):
        full = np.tile(np.eye(4), (len(array), 1, 1))
        full[:, :3, :] = array
        array = full
    if array.ndim != 3 or array.shape[1:] != (4, 4) or len(array) == 0:
        raise ValueError(f"{name} must contain at least one 4x4 or KITTI 3x4 pose")
    if not np.isfinite(array).all() or not np.all(array[:, 3] == [0, 0, 0, 1]):
        raise ValueError(f"{name} requires finite homogeneous poses")
    rotation = array[:, :3, :3]
    if (not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), rtol=0, atol=1e-6)
            or not np.allclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-6)):
        raise ValueError(f"{name} requires proper rotations")
    return array


def _from_start(poses):
    anchored = invert_homogeneous_transform(poses[0]) @ poses
    anchored[0] = np.eye(4)
    return anchored


def lidar_reference(camera_poses, tr):
    """Return T_velo_start_from_velo_i for a pre-sliced window of global cam0 poses.

    tr maps Velodyne into cam0; its translation rotates with the sensor as well.
    The first output is the exact identity, including for a window starting mid-sequence.
    """
    camera = _poses(camera_poses, "camera_poses")
    extrinsic = _poses(np.asarray(tr)[None, ...], "tr")[0]
    lidar = invert_homogeneous_transform(extrinsic) @ _from_start(camera) @ extrinsic
    lidar[0] = np.eye(4)
    return lidar


def _align_positions(estimate, reference):
    """Fit a proper rotation and translation to paired origins, with scale fixed at 1."""
    center_est, center_ref = estimate.mean(axis=0), reference.mean(axis=0)
    cross = (estimate - center_est).T @ (reference - center_ref)
    u, singular, vt = np.linalg.svd(cross)
    # A single point or a line leaves at least one rotation axis unobservable.
    if singular[1] <= 3 * np.finfo(np.float64).eps * singular[0]:
        return None
    v = vt.T.copy()
    if np.linalg.det(v @ u.T) < 0:
        v[:, -1] *= -1
    rotation = v @ u.T
    alignment = np.eye(4)
    alignment[:3, :3] = rotation
    alignment[:3, 3] = center_ref - rotation @ center_est
    return alignment


def _relative(poses, gap):
    start, end = poses[:-gap], poses[gap:]
    rotation_t = start[:, :3, :3].transpose(0, 2, 1)
    rotation = rotation_t @ end[:, :3, :3]
    translation = (rotation_t @ (end[:, :3, 3:] - start[:, :3, 3:]))[:, :, 0]
    return rotation, translation


def evaluate_segment(estimate, reference, *, gaps=(1, 5, 10)):
    """Evaluate one uninterrupted, time-matched track, with each input anchored at row 0.

    Caller must split at gaps or failed registrations. ATE arrays are per-pose distances
    in metres; rank-deficient tracks return None for the SE(3) alignment and its ATE.
    RPE for interval d has max(N-d, 0) entries, indexed by the starting row. Translations
    are in metres and unsigned relative rotation angles are in degrees.
    """
    estimate = _poses(estimate, "estimate")
    reference = _poses(reference, "reference")
    if len(estimate) != len(reference):
        raise ValueError("estimate and reference must have matching pose counts")
    gaps = tuple(gaps)
    if any(isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or d < 1
           for d in gaps) or len(set(gaps)) != len(gaps):
        raise ValueError("gaps must contain distinct positive integer frame intervals")
    estimate, reference = _from_start(estimate), _from_start(reference)
    xyz_est, xyz_ref = estimate[:, :3, 3], reference[:, :3, 3]
    alignment = _align_positions(xyz_est, xyz_ref)
    ate_se3 = None
    if alignment is not None:
        xyz_aligned = xyz_est @ alignment[:3, :3].T + alignment[:3, 3]
        ate_se3 = np.linalg.norm(xyz_aligned - xyz_ref, axis=1)

    rpe = {}
    for gap in gaps:
        rot_est, t_est = _relative(estimate, gap)
        rot_ref, t_ref = _relative(reference, gap)
        # ||R_ref.T @ (t_est - t_ref)|| = ||t_est - t_ref|| in the start sensor frame.
        rot_error = rot_ref.transpose(0, 2, 1) @ rot_est
        skew = rot_error - rot_error.transpose(0, 2, 1)
        sin_angle = 0.5 * np.linalg.norm(skew[:, (2, 0, 1), (1, 2, 0)], axis=1)
        cos_angle = 0.5 * (np.trace(rot_error, axis1=1, axis2=2) - 1.0)
        rpe[gap] = {"translation": np.linalg.norm(t_est - t_ref, axis=1),
                    "rotation": np.rad2deg(np.arctan2(sin_angle, cos_angle))}
    return {
        "ate_first": np.linalg.norm(xyz_est - xyz_ref, axis=1),
        "ate_se3": ate_se3,
        "se3_alignment": alignment,
        "rpe": rpe,
        "reference_length_m": float(np.linalg.norm(np.diff(xyz_ref, axis=0), axis=1).sum()),
    }


def error_stats(values):
    """Summarize finite per-frame or per-pair samples, retaining empty denominators."""
    array = np.asarray([] if values is None else values, dtype=np.float64)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError("expected a one-dimensional array of finite observations")
    if not array.size:
        return dict(count=0, mean=None, median=None, p95=None, rmse=None, max=None)
    return dict(count=int(array.size), mean=float(array.mean()), median=float(np.median(array)),
                p95=float(np.percentile(array, 95, method="linear")),
                rmse=float(np.sqrt(np.mean(array**2))), max=float(array.max()))
