import numpy as np
import pytest

from perception_lab.world_model.data import BEVGrid
from perception_lab.world_model.wm21_observation import observe


GRID = BEVGrid(x=(0., 5.), y=(-1., 2.), z=(-1., 1.), resolution=1.)


def cells(rows, *, transform=None, grid=GRID, edges=(-1., 1.)):
    points = np.column_stack((np.array(rows).reshape(-1, 3), np.zeros(len(rows))))
    result = observe(points, np.eye(4) if transform is None else transform, grid, z_edges=edges)
    occupied, free, unknown = result
    assert occupied.dtype == free.dtype == unknown.dtype == np.bool_
    np.testing.assert_array_equal(occupied.astype(int) + free + unknown, 1)
    return result


def test_terminating_ray_observes_only_prior_cells():
    occ, free, unknown = cells([[2.5, .2, 0.]])
    assert occ[2, 1] and free[0, 1] and free[1, 1]
    assert unknown[3:, 1].all() and unknown[:, 0].all()


def test_occupied_voxel_blocks_overlapping_second_echo():
    occ, free, unknown = cells([[1.5, .2, .1], [4.5, .5, .3]])
    assert occ[1, 1] and occ[4, 1]
    assert free[0, 1] and unknown[2:4, 1].all()


def test_one_height_does_not_certify_free_column():
    _, free, unknown = cells([[4.5,.1,.5]], edges=(-1.,0.,1.))
    assert not free.any() and unknown[1,1]
    occ, free, _ = cells([[4.5,.1,.5],[3.5,.1,-.5]], edges=(-1.,0.,1.))
    assert free[1,1] and free[2,1] and occ[3,1] and occ[4,1]


def test_endpoint_outside_vertical_band_still_casts_clipped_ray():
    occ, free, unknown = cells([[4.5,0.,2.]])
    assert not occ.any()
    assert free[1,1] and free[2,1] and unknown[3,1]


def test_half_open_endpoint_at_upper_grid_face_and_corner_touch():
    occ, free, _ = cells([[5.,0.,0.]])
    assert not occ.any() and free[:,1].all()
    _, free, unknown = cells([[2.5,2.5,0]])
    assert free[0,1] and free[1,2] and unknown[0,2] and unknown[1,1]


def test_empty_scan_has_no_visibility():
    occ, free, unknown = cells([])
    assert not occ.any() and not free.any() and unknown.all()


def test_shifted_grid_and_sensor_origin_preserve_voxel_evidence():
    pose=np.eye(4)
    pose[:3,3]=[7,-4,2]
    shifted=BEVGrid(x=(7,12),y=(-5,-2),z=(1,3),resolution=1)
    rows=[[2.4,-.5,0],[5.2,.4,.7],[4.8,.5,-.8]]
    for a,b in zip(cells(rows,edges=(-1,0,1)),
                   cells(rows,transform=pose,grid=shifted,edges=(1,2,3))):
        np.testing.assert_array_equal(a,b)


def test_sensor_outside_grid_traverses_only_valid_cells():
    pose=np.eye(4)
    pose[0,3]=-3
    occ,free,unknown=cells([[6.4,0.,0.]],transform=pose)
    assert occ[3,1] and free[:3,1].all() and unknown[4,1]


def test_move_and_rotate_scan_together_about_z():
    pose=np.eye(4)
    pose[:2,:2]=[[0.,-1.],[1.,0.]]
    pose[:2,3]=[.5,-.5]
    occ,free,_=cells([[2.2,0,0]],transform=pose)
    assert occ[0,2] and free[0,0] and free[0,1]


@pytest.mark.parametrize("edges", [(-.5,1),(-1,2,1),(-1,np.nan,1)])
def test_reject_invalid_layers(edges):
    with pytest.raises(ValueError):
        cells([],edges=edges)


def test_shadow_proxy_requires_nearer_surface_and_correct_height():
    import sys
    from pathlib import Path

    # The experimental analysis CLI owns this diagnostic mask.
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        from wm21_visibility_cases import blocker_matrix
    finally:
        sys.path.remove(str(scripts))
    grid=BEVGrid(x=(0.,6.),y=(-1.,1.),z=(-1.3,3.),resolution=1.)
    matrix=blocker_matrix(grid,[-.85,0,1.2],1.)
    hit=np.zeros((6,2,3),dtype=bool)
    hit[2,1,1]=True
    shadow=np.asarray(matrix @ hit.ravel()).reshape(6,2,3)
    assert shadow[4,1,1] and not shadow[2,1].any()
    assert not shadow[4,0].any()
    assert not shadow[4,1,2]
