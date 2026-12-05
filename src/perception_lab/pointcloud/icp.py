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


def _nonnegative(value, name):
    scalar = np.asarray(value)
    if scalar.ndim or scalar.dtype.kind not in "iuf" or not np.isfinite(scalar) or scalar < 0:
        raise ValueError(f"{name} must be a nonnegative finite scalar")
    return float(scalar)


def _integer_at_least(value, lower, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < lower:
        raise ValueError(f"{name} must be an integer >= {lower}")


def estimate_normals(xyz, *, k=10, min_planarity=0.20):
    """Estimate unoriented unit normals from k nearest XYZ rows (including self).

    Returns float64 (N,3) normals and a bool (N,) mask. Invalid rows contain
    zero. With ascending local covariance eigenvalues, planarity is
    (lambda_1 - lambda_0) / lambda_2. Coincident, collinear, isotropic or
    undersupported neighbourhoods do not determine a plane normal.
    """
    points = _cloud(xyz, "xyz")
    _integer_at_least(k, 3, "k")
    threshold = _nonnegative(min_planarity, "min_planarity")
    if threshold > 1:
        raise ValueError("min_planarity must lie in [0,1]")
    normals = np.zeros_like(points)
    valid = np.zeros(len(points), dtype=bool)
    if len(points) < k:
        return normals, valid
    tree = cKDTree(points)
    # Bound the main neighbourhood array when called on a full-resolution scan.
    block_size = max(1, 65536 // k)
    for start in range(0, len(points), block_size):
        block = slice(start, min(start + block_size, len(points)))
        _, indices = tree.query(points[block], k=k)
        neighbors = points[indices]
        neighbors -= neighbors.mean(axis=1, keepdims=True)
        covariance = neighbors.transpose(0, 2, 1) @ neighbors / k
        eig, axes = np.linalg.eigh(covariance)
        largest = eig[:, 2]
        gap = eig[:, 1] - eig[:, 0]
        enough = (largest > 0) & (gap > 1e-12 * largest) & (gap >= threshold * largest)
        valid[block] = enough
        normals[block] = np.where(enough[:, None], axes[:, :, 0], 0.0)
    return normals, valid


def _normal_rows(target, supplied):
    if supplied is None:
        normals, valid = estimate_normals(target)
        return target[valid], normals[valid]
    if isinstance(supplied, tuple) and len(supplied) == 2:
        values, valid = supplied
        valid = np.asarray(valid)
        if valid.dtype != np.bool_ or valid.shape != (len(target),):
            raise ValueError("normal validity mask must be boolean with one row per target point")
    else:
        values = supplied
        valid = np.ones(len(target), dtype=bool)
    normals = np.asarray(values)
    if normals.shape != target.shape or normals.dtype.kind not in "iuf":
        raise ValueError("target_normals must have shape (len(target), 3) and contain real numbers")
    normals = _finite_real(normals[valid], "selected normals")
    # Standalone zero vectors also denote invalid normals. Scale before
    # normalization so that arbitrary nonzero magnitudes do not change units.
    scale = np.max(np.abs(normals), axis=1)
    keep = scale > 0
    normals = normals[keep] / scale[keep, None]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return target[valid][keep], normals


def _twist_increment(twist):
    """Exact SE(3) exponential for a left perturbation [omega, velocity]."""
    omega, velocity = twist[:3], twist[3:]
    theta = np.linalg.norm(omega)
    x, y, z = omega
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    squared = skew @ skew
    # sinc uses sin(pi*x)/(pi*x). Both Rodrigues coefficients extend to zero.
    sine = np.sinc(theta / np.pi)
    cosine = 0.5 * np.sinc(theta / (2 * np.pi)) ** 2
    third = (1 / 6 - theta**2 / 120) if theta < 1e-3 else (theta-np.sin(theta)) / theta**3
    delta = np.eye(4)
    delta[:3, :3] += sine * skew + cosine * squared
    delta[:3, 3] = (np.eye(3) + cosine * skew + third * squared) @ velocity
    return delta


def icp_point_to_plane(source, target, init_transform=None, *, target_normals=None,
                       max_dist=1.25, max_iterations=30, translation_tol=0.002,
                       rotation_tol=0.0005, rmse_tol=0.0001, min_pairs=6, damping=1e-6):
    """Align current XYZ to previous XYZ, minimizing gated target-normal residuals.

    Normals may be estimated here, passed as (normals, valid_mask), or passed
    as a row-aligned array with zero vectors marking invalid rows. Neighbours
    are searched among valid targets only. The unregularized 6x6 normal
    matrix must be positive definite with condition number <= 1e10.
    Diagnostics describe the returned candidate; accumulate only usable poses.
    Both RMSE keys are point-to-plane distances in metres.
    """
    src = _cloud(source, "source")
    tgt = _cloud(target, "target")
    pose = np.eye(4) if init_transform is None else _as_rigid_transform(init_transform).copy()
    _integer_at_least(max_iterations, 1, "max_iterations")
    _integer_at_least(min_pairs, 6, "min_pairs")
    max_dist = _nonnegative(max_dist, "max_dist")
    if max_dist == 0:
        raise ValueError("max_dist must be positive")
    translation_tol = _nonnegative(translation_tol, "translation_tol")
    rotation_tol = _nonnegative(rotation_tol, "rotation_tol")
    rmse_tol = _nonnegative(rmse_tol, "rmse_tol")
    damping = _nonnegative(damping, "damping")
    tgt, normals = _normal_rows(tgt, target_normals)
    tree = cKDTree(tgt)
    previous_rmse = None
    small_step = False
    status = "max_iterations"
    for updates in range(max_iterations + 1):
        moved = src @ pose[:3, :3].T + pose[:3, 3]
        gated, neighbors, _ = _match(tree, moved, max_dist)
        matched = moved[gated]
        n = normals[neighbors]
        residual = np.einsum("ij,ij->i", tgt[neighbors] - matched, n)
        count = len(neighbors)
        rmse = float(np.sqrt(residual @ residual / count)) if count else None
        condition = None
        if count < min_pairs:
            status = "insufficient_pairs"
            break
        jacobian = np.column_stack((np.cross(matched, n), n))
        hessian = jacobian.T @ jacobian
        eigenvalues = np.linalg.eigvalsh(hessian)
        if eigenvalues[0] <= 0 or eigenvalues[0] < eigenvalues[-1] / 1e10:
            status = "ill_conditioned"
            break
        condition = float(eigenvalues[-1] / eigenvalues[0])
        if small_step and abs(previous_rmse - rmse) <= rmse_tol:
            status = "converged"
            break
        if updates == max_iterations:
            break
        twist = np.linalg.solve(hessian + damping * np.eye(6), jacobian.T @ residual)
        delta = _twist_increment(twist)
        pose = delta @ pose
        small_step = (np.linalg.norm(twist[:3]) <= rotation_tol
                      and np.linalg.norm(delta[:3, 3]) <= translation_tol)
        previous_rmse = rmse
    diagnostics = dict(status=status, usable=status in ("converged", "max_iterations"),
                       converged=status == "converged", iterations=updates, correspondences=count,
                       fitness=count / len(src) if len(src) else 0.0, condition_number=condition,
                       rmse=rmse, point_to_plane_rmse=rmse)
    return pose, diagnostics
