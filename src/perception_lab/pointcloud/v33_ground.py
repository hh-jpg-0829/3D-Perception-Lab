"""Developmental near-left/right extension; the frozen three-plane code is unchanged."""
from dataclasses import replace

import numpy as np

from .ground import GroundConfig, GroundSegment, _fit, _inputs, _voxel_xyz


def elevation(plane, x, y):
    return -(plane[0]*x + plane[1]*y + plane[3])/plane[2]


def partition_fit(xyz, *, split_near=True, config=GroundConfig(), seed=0):
    """Fit 300 allocated local draws, distributing the near budget over both halves.

    No extra random global fallback is used in either budget-controlled arm.
    When a half is sparse or incompatible, inherit the supported neighbouring
    near plane. Later sparse segments inherit a continuous predecessor.
    """
    points = _inputs(xyz, seed)
    x, y = points[:, 0], points[:, 1]
    lo, a, b, hi = config.x_edges
    near = (lo <= x) & (x < a)
    halves = [near & (y >= 0), near & (y < 0)] if split_near else [near]
    regions = halves + [(x >= a) & (x < b), (x >= b) & (x <= hi)]
    n = config.max_iterations
    if split_near and n < 2:
        raise ValueError("Splitting the near draw budget requires at least two draws")
    budgets = ([n//2, n-n//2] if split_near else [n]) + [n,n]
    source = np.asarray(xyz)
    streams = np.random.SeedSequence(seed).spawn(len(regions))
    models, strength, draws = [], [], []
    for i, (region, budget, stream) in enumerate(zip(regions,budgets,streams,strict=True)):
        local = (points[region] if config.fit_voxel_size is None else
                 _voxel_xyz(source[region],config.fit_voxel_size))
        near_region = i < len(halves)
        ref = (np.clip(0.,lo,a) if near_region else
               ((a+b)*0.5 if i == len(halves) else (b+hi)*0.5))
        # Choose the better-supported preceding surface as the continuity anchor.
        previous = None
        if not near_region:
            valid_prev = ([j for j in range(len(halves)) if models[j].plane is not None]
                          if i == len(halves) else ([i-1] if models[i-1].plane is not None else []))
            if valid_prev:
                previous = models[max(valid_prev,key=lambda j: strength[j])].plane
        boundary = a if i == len(halves) else b
        plane, support = _fit(local, replace(config,max_iterations=budget), np.random.default_rng(stream),
                              ref, boundary_x=boundary, previous=previous)
        draws.append(budget if len(local) >= config.min_support else 0)
        strength.append(int(support.sum()))
        origin = "local"
        if plane is None and previous is not None and config.min_height <= elevation(previous,ref,0) <= config.max_height:
            plane, origin = previous, "previous"
        models.append(GroundSegment(plane, origin if plane is not None else "none"))
        if split_near and i == 1:
            existing = [j for j in (0,1) if models[j].plane is not None]
            if existing:
                anchor = max(existing,key=lambda j: strength[j])
                other = 1-anchor
                left, right = models[anchor].plane, models[other].plane
                if right is None or max(abs(elevation(left,t,0)-elevation(right,t,0)) for t in (lo,a)) > config.max_boundary_jump:
                    models[other] = GroundSegment(left,"previous")
    # At the near/middle seam all adjacent faces must meet along their own boundary.
    mid = len(halves)
    if split_near and models[mid].plane is not None:
        candidate = models[mid].plane
        near_height = elevation(candidate,np.clip(0.,lo,a),0)
        fallback = (GroundSegment(candidate,"previous") if config.min_height <= near_height <= config.max_height
                    else GroundSegment(None,"none"))
        for j in range(mid):
            old = models[j].plane
            if old is None:
                continue
            side_rows = regions[j]
            side_y = y[side_rows]
            ends = (0., float(side_y.max() if j == 0 else side_y.min())) if len(side_y) else (0.,)
            if max(abs(elevation(old,a,t)-elevation(models[mid].plane,a,t)) for t in ends)>config.max_boundary_jump:
                models[j] = fallback
        # Recheck the lateral seam after a fallback.
        if all(m.plane is not None for m in models[:2]) and max(
                abs(elevation(models[0].plane,t,0)-elevation(models[1].plane,t,0)) for t in (lo,a)
        ) > config.max_boundary_jump:
            models[:2] = [fallback]*2
    mask = np.zeros(len(points),dtype=bool)
    for region, model in zip(regions,models,strict=True):
        if model.plane is not None:
            mask[region] = abs(points[region]@model.plane[:3]+model.plane[3]) <= config.distance_threshold
    return tuple(models), mask, tuple(draws)
