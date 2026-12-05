"""Huber IRLS and a bounded past-only target for scan-to-submap experiments."""
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from perception_lab.geometry.homogeneous import _as_rigid_transform
from perception_lab.mapping.local_map import accumulate_local_map
from perception_lab.pointcloud.icp import (
    _cloud, _match, _normal_rows, _twist_increment,
)


def huber_weights(residual, delta):
    """IRLS weights of Huber's loss for signed plane residuals in metres."""
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("Huber delta must be positive and finite")
    return delta / np.maximum(np.abs(residual),delta)


def robust_plane(source, target, initial, normals, *, delta, max_dist, max_iterations,
                 translation_tol, rotation_tol, rmse_tol, min_pairs, damping=1e-6):
    source = _cloud(source,"source")
    target, normal = _normal_rows(_cloud(target,"target"),normals)
    pose = _as_rigid_transform(initial).copy()
    tree = cKDTree(target)
    small = False
    previous = np.inf
    status = "max_iterations"
    condition = None
    for it in range(max_iterations+1):
        moved = source @ pose[:3,:3].T + pose[:3,3]
        keep, ix, _ = _match(tree,moved,max_dist)
        p,n = moved[keep],normal[ix]
        r = np.einsum("ij,ij->i",target[ix]-p,n)
        rmse = float(np.sqrt(r@r / len(r))) if len(r) else None
        condition = None
        if len(r) < min_pairs:
            status="insufficient_pairs"
            break
        w = huber_weights(r,delta)
        J = np.column_stack((np.cross(p,n),n))
        weighted_Jt = J.T*w
        H = weighted_Jt @ J
        e = np.linalg.eigvalsh(H)
        if e[0] <= 0 or e[-1] > 1e10*e[0]:
            status="ill_conditioned"
            break
        condition=float(e[-1]/e[0])
        if small and abs(previous-rmse) <= rmse_tol:
            status="converged"
            break
        if it == max_iterations:
            break
        step = np.linalg.solve(H+damping*np.eye(6),weighted_Jt@r)
        inc = _twist_increment(step)
        pose = inc @ pose
        small = np.linalg.norm(step[:3])<=rotation_tol and np.linalg.norm(inc[:3,3])<=translation_tol
        previous = rmse
    return pose,dict(status=status,converged=status=="converged",
                     usable=status in ("converged","max_iterations"),iterations=it,correspondences=len(ix),
                     fitness=len(ix)/len(source) if len(source) else 0.,rmse=rmse,condition_number=condition)


def _cap(xyz, limit):
    if len(xyz) <= limit:
        return xyz
    return xyz[(np.arange(limit,dtype=np.int64)*len(xyz))//limit]


class SlidingSubmap:
    """Store past scan centroids only; return targets in the previous LiDAR frame."""

    def __init__(self, *, window, voxel, radius, max_points, max_per_sweep):
        if min(window,max_points,max_per_sweep) < 1 or min(voxel,radius) <= 0:
            raise ValueError("Invalid submap bounds")
        self.history=deque(maxlen=window)
        self.voxel, self.radius = voxel, radius
        self.max_points, self.max_per_sweep = max_points,max_per_sweep

    def add(self, frame, xyz, estimated_pose):
        if self.history and frame != self.history[-1][0]+1:
            raise ValueError("A submap must reset across a broken link")
        xyz=_cap(_cloud(xyz,"sample"),self.max_per_sweep)
        scan=np.column_stack((xyz,np.zeros(len(xyz))))
        self.history.append((frame,scan,_as_rigid_transform(estimated_pose).copy()))

    @property
    def bytes_stored(self):
        return sum(points.nbytes+pose.nbytes for _,points,pose in self.history)

    def target_before(self, frame):
        if not self.history or self.history[-1][0] != frame-1:
            raise ValueError("Only a continuous past ending at frame-1 may supply a target")
        ids, scans, poses = zip(*self.history,strict=True)
        oldest_inverse = np.linalg.inv(poses[0])
        local = oldest_inverse @ np.stack(poses)
        local[0]=np.eye(4)
        cloud,_=accumulate_local_map(scans,ids,local,np.zeros(len(ids),dtype=int),voxel_size=self.voxel)
        last_from_oldest=np.linalg.inv(local[-1])
        previous=cloud[:,:3] @ last_from_oldest[:3,:3].T + last_from_oldest[:3,3]
        nearby=previous[np.einsum("ij,ij->i",previous,previous)<=self.radius**2]
        return np.ascontiguousarray(_cap(nearby,self.max_points))
