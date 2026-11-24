"""Point-to-point ICP in metres, using current (source) and previous (target) scans."""

import numpy as np
from scipy.spatial import cKDTree

from perception_lab.geometry.homogeneous import _as_rigid_transform, _finite_real


def _cloud(value, name):
    xyz = _finite_real(value, name)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")
    return np.ascontiguousarray(xyz)


def _rigid_increment(source, target):
    """Kabsch for paired rows, returning None when rotation is underdetermined."""
    src_center = source.mean(axis=0)
    tgt_center = target.mean(axis=0)
    covariance = (source - src_center).T @ (target - tgt_center)
    u, singular_values, vt = np.linalg.svd(covariance)
    # A plane with noncollinear matches constrains a proper 3D rotation.
    # A line (rank 1) leaves the rotation about its own axis undetermined.
    if singular_values[1] <= 1e-12 * singular_values[0]:
        return None
    v = vt.T
    rotation = v @ u.T
    if np.linalg.det(rotation) < 0:
        v[:, -1] *= -1
        rotation = v @ u.T
    delta = np.eye(4)
    delta[:3, :3] = rotation
    delta[:3, 3] = tgt_center - rotation @ src_center
    return delta


def _match(tree, moved, max_dist):
    # SciPy's upper bound is strict. Query one ULP wider, then enforce <=.
    bound = np.nextafter(max_dist, np.inf) if max_dist < np.finfo(float).max else np.inf
    distances, neighbors = tree.query(moved, distance_upper_bound=bound)
    valid = distances <= max_dist
    residuals = distances[valid]
    count = len(residuals)
    rmse = float(np.sqrt(np.einsum("i,i->", residuals, residuals) / count)) if count else None
    return valid, neighbors[valid], rmse


def icp_point_to_point(source, target, init_transform=None, *, max_dist=1.25,
                       max_iterations=30, translation_tol=0.002, rotation_tol=0.0005,
                       rmse_tol=0.0001, min_pairs=6):
    """Estimate T_target_from_source, returning (float64[4,4], diagnostics).

    Source and target are finite real (N,3) and (M,3) arrays in metres. The
    initial SE(3) transform defaults to identity and has the same direction as
    the result. Each iteration uses exact target nearest neighbours within the
    closed distance gate. Convergence requires small translation (m), rotation
    (rad) and change in gated nearest-neighbour RMSE (m).

    Diagnostics describe matches at the returned pose. Fitness is the fraction
    of source points in the gate. A valid estimate at the iteration limit is
    usable but unconverged; insufficient or degenerate matches are unusable.
    An unusable transform must never be accumulated into a trajectory.
    """
    src = _cloud(source, "source")
    tgt = _cloud(target, "target")
    transform = np.eye(4) if init_transform is None else _as_rigid_transform(init_transform).copy()
    for name, value in (("max_dist", max_dist), ("translation_tol", translation_tol),
                        ("rotation_tol", rotation_tol), ("rmse_tol", rmse_tol)):
        scalar = np.asarray(value)
        if scalar.ndim or scalar.dtype.kind not in "iuf" or not np.isfinite(scalar) or scalar < 0:
            raise ValueError(f"{name} must be a nonnegative finite scalar")
    if max_dist == 0:
        raise ValueError("max_dist must be positive")
    for name, value, lower in (("max_iterations", max_iterations, 1), ("min_pairs", min_pairs, 3)):
        if (isinstance(value, bool) or not isinstance(value, (np.integer, int))
                or value < lower):
            raise ValueError(f"{name} must be an integer >= {lower}")

    tree = cKDTree(tgt)
    moved = src @ transform[:3, :3].T + transform[:3, 3]
    valid, neighbor, rmse = _match(tree, moved, float(max_dist))
    iterations = 0
    status = "max_iterations"
    settled = False
    while True:
        if len(neighbor) < min_pairs:
            status = "insufficient_pairs"
            break
        delta = _rigid_increment(moved[valid], tgt[neighbor])
        if delta is None:
            status = "degenerate"
            break
        if settled:
            # The newest gated match set has now also passed the rank check.
            status = "converged"
            break
        if iterations == max_iterations:
            break
        transform = delta @ transform
        moved = src @ transform[:3, :3].T + transform[:3, 3]
        previous_rmse = rmse
        valid, neighbor, rmse = _match(tree, moved, float(max_dist))
        iterations += 1
        if len(neighbor) >= min_pairs:
            angle = np.arccos(np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1.0, 1.0))
            settled = (np.linalg.norm(delta[:3, 3]) <= translation_tol and angle <= rotation_tol
                       and abs(previous_rmse - rmse) <= rmse_tol)
    info = {
        "status": status, "usable": status in ("converged", "max_iterations"),
        "converged": status == "converged", "iterations": iterations,
        "correspondences": len(neighbor), "fitness": len(neighbor) / len(src) if len(src) else 0.0,
        "rmse": rmse,
    }
    return transform, info
