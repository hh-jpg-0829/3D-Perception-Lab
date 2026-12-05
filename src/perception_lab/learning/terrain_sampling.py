"""Terrain-weighted training rows with the frozen uniform sampler as the paired control."""
import numpy as np

from .ground_data import training_rows


def terrain_training_rows(ids, size, seed, epoch, key, terrain_weight):
    """Sample original ROI indices; class 72 has relative draw weight w, all others 1.

    A race of independent exponential clocks draws rows without replacement.
    Coupling its uniform prefix to the old sampler preserves the exact 1x control.
    """
    ids = np.asarray(ids)
    if (ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "iu"
            or np.any(ids < 0) or np.any(ids > 65535)):
        raise ValueError("Expected nonempty 1-D decoded semantic IDs")
    weight = np.asarray(terrain_weight)
    if weight.ndim or weight.dtype.kind not in "fiu" or not np.isfinite(weight) or weight < 1:
        raise ValueError("terrain_weight must be finite and at least 1")
    w = float(weight)
    n = len(ids)
    prefix = training_rows(n, size, seed, epoch, key)
    terrain = ids == 72
    if w == 1 or not terrain.any() or terrain.all():
        return prefix
    seq, frame = key
    rng = np.random.default_rng([seed, epoch, int(seq), frame, 7204])
    if size > n:
        # Couple categorical draws to the legacy draw in each slot. Only
        # non-terrain slots can switch; replacement remains possible.
        fraction = terrain.mean()
        keep_probability = 1 / (1 + (w - 1) * fraction)
        switch = (~terrain[prefix]) & (rng.random(size) >= keep_probability)
        alternatives = rng.choice(np.flatnonzero(terrain), size=size, replace=True)
        return np.where(switch, alternatives, prefix)

    # For unit-rate clocks the gaps between arrivals are independent Exp(n-j).
    # Conditional on the identities in the prefix, these times have the same law.
    arrivals = np.cumsum(rng.exponential(size=size) / np.arange(n, n-size, -1))
    remaining = terrain.copy()
    remaining[prefix] = False
    outside = np.flatnonzero(remaining)
    # A later non-terrain arrival can never enter the first 'size' when w >= 1.
    outside_times = arrivals[-1] + rng.exponential(size=len(outside))
    times = np.concatenate((arrivals / np.where(terrain[prefix], w, 1.), outside_times / w))
    candidates = np.concatenate((prefix, outside))
    order = np.argsort(times, kind="stable")[:size]
    return candidates[order]
