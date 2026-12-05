"""Synthetic checks for row-conditioned transitions and observed local geometry."""
from pathlib import Path
import sys

import numpy as np

SCRIPTS = str(Path(__file__).resolve().parents[1]/"scripts")
sys.path.insert(0, SCRIPTS)
try:
    from v35_terrain359 import cell_geometry, strata_groups, terrain_transitions
finally:
    sys.path.remove(SCRIPTS)


def test_transition_uses_terrain_only_and_balances_marginal_counts():
    ids = np.array([72,72,72,72,10,1])
    clean = np.array([True,False,False,True,True,True])
    observed = np.array([False,True,False,True,False,False])
    assert terrain_transitions(ids, clean, observed) == dict(
        terrain_n=4, paired_clean_fn=2, observed_fn=2, newly_missed=1, recovered=1)


def test_surface_tilt_uses_observed_geometry_and_marks_underdetermined_cells():
    x, y = np.meshgrid([.1,.4,.7], [.1,.4,.7])
    plane = np.column_stack((x.ravel(), y.ravel(), .5*x.ravel()))
    line = np.tile([[2.,0.,0.]], (8,1))
    xyz = np.vstack([plane,line,[[4.,0.,0.]]])
    _, inv, counts, normals, tilt = cell_geometry(xyz)
    np.testing.assert_equal(counts[inv], [9]*9+[8]*8+[1])
    np.testing.assert_allclose(tilt[inv[:9]], np.rad2deg(np.arctan(.5)))
    assert np.all(normals[inv[:9],2] > 0) and np.isnan(tilt[inv[9:]]).all()


def test_strata_exhaust_each_dimension_including_invalid_tilts():
    xyz = np.array([[-1,0,0],[5,-1,0],[20,1,0],[35,-12,0]])
    groups = list(strata_groups(xyz,np.array([9,16,64,256]), np.array([np.nan,8,15,30])))
    for dim in {dimension for dimension,_,_ in groups}:
        np.testing.assert_equal(np.sum([sel for name,_,sel in groups if name==dim],axis=0), [1]*4)
