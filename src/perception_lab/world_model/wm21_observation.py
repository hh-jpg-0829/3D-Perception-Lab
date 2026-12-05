"""Three-state BEV from clipped, first-surface-limited 3-D ray evidence."""
import ctypes
from pathlib import Path

import numpy as np


def _geometry(points, transform, grid, z_edges):
    points = np.asarray(points)
    trans = np.asarray(transform, dtype=np.float64)
    z = np.asarray(z_edges, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all()
            or trans.shape != (4, 4) or not np.isfinite(trans).all()
            or not np.allclose(trans[3], [0, 0, 0, 1])
            or not np.allclose(trans[:3,:3].T @ trans[:3,:3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(trans[:3,:3]), 1.0, atol=1e-5)):
        raise ValueError("Expected finite XYZI and a rigid anchor-from-sensor transform")
    if (z.ndim != 1 or len(z)<2 or not np.isfinite(z).all() or (np.diff(z)<=0).any()
            or tuple(z[[0,-1]]) != tuple(grid.z)):
        raise ValueError("z_edges must partition the entire BEV height band")
    origin = np.ascontiguousarray(trans[:3,3])
    xyz = np.ascontiguousarray(points[:,:3].astype(np.float64) @ trans[:3,:3].T + origin)
    lower = np.array([grid.x[0], grid.y[0], grid.z[0]])
    upper = np.array([grid.x[1], grid.y[1], grid.z[1]])
    valid = ((xyz>=lower)&(xyz<upper)).all(axis=1)
    p = xyz[valid]
    ij = np.minimum(np.floor((p[:,:2]-lower[:2])/grid.resolution).astype(np.intp), np.asarray(grid.shape)-1)
    layers = np.searchsorted(z, p[:,2], side="right")-1
    hit = np.zeros((*grid.shape,len(z)-1), dtype=np.uint8)
    hit[ij[:,0],ij[:,1],layers] = 1
    return xyz, origin, z, hit


def _reference_rays(rays, origin, z, hit, grid):
    """Slow exact reference: split at every grid plane, classify open intervals by midpoint."""
    boundaries = [grid.x[0]+grid.resolution*np.arange(hit.shape[0]+1),
                  grid.y[0]+grid.resolution*np.arange(hit.shape[1]+1), z]
    seen = np.zeros_like(hit)
    for endpoint in rays:
        direction = endpoint-origin
        if not np.any(direction):
            continue
        crossings = [np.array([0., 1.])]
        for dim in range(3):
            if direction[dim] != 0:
                t = (boundaries[dim]-origin[dim])/direction[dim]
                crossings.append(t[(t>0)&(t<1)])
        ts = np.unique(np.concatenate(crossings))
        for a,b in zip(ts[:-1], ts[1:]):
            if b-a <= 1e-12:
                continue
            pos = origin + (a+b)*0.5*direction
            cell = tuple(np.searchsorted(edge, value, side="right")-1 for edge,value in zip(boundaries,pos))
            if all(0<=idx<n for idx,n in zip(cell,hit.shape)):
                if hit[cell]:
                    break
                seen[cell]=1
    return seen


def load_traversal(path):
    """Load the optional compiled 3-D DDA kernel. ABI arrays must be contiguous."""
    lib = ctypes.CDLL(str(Path(path).resolve()))
    ptr = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
    fun = lib.wm21_trace
    fun.argtypes = [ptr(np.float64), ctypes.c_size_t, ptr(np.float64), ctypes.c_double,
                    ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                    ptr(np.float64), ctypes.c_int, ptr(np.uint8), ptr(np.uint8)]
    fun.restype = None
    return fun


def observe(points, transform, grid, *, z_edges, ray_stride=1, kernel=None):
    """Return disjoint bool (X,Y) occupied, free-evidence and unknown masks.

    All returns contribute occupied voxels. Selected raw rows (0, stride, ...) supply
    rays. Each ray stops at its own endpoint, the grid exit or an occupied 3-D
    voxel. A column is free-evidence only if every configured height slab was
    traversed and no measured endpoint occurred in the column. Each slab records
    sample-level line-of-sight evidence, not exhaustive free volume.
    """
    if type(ray_stride) is not int or ray_stride<1:
        raise ValueError("ray_stride must be a positive integer")
    xyz,origin,z,hit = _geometry(points, transform, grid, z_edges)
    rays = np.ascontiguousarray(xyz[::ray_stride])
    if kernel is None:
        seen = _reference_rays(rays,origin,z,hit,grid)
    else:
        seen = np.zeros_like(hit)
        kernel(rays,len(rays),origin,grid.x[0],grid.y[0],grid.resolution,*grid.shape,
               np.ascontiguousarray(z),len(z)-1,hit,seen)
    occupied = hit.any(axis=-1)
    free = seen.all(axis=-1) & ~occupied
    return occupied, free, ~(occupied|free)
