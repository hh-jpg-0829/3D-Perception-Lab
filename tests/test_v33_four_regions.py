import numpy as np
import pytest

from perception_lab.pointcloud.ground import GroundConfig
from perception_lab.pointcloud.v33_ground import partition_fit


@pytest.mark.parametrize("size",[None, 0.25])
@pytest.mark.parametrize("split",[False, True])
def test_sloping_road_with_wall_and_shared_draw_budget(size,split):
    x,y=np.meshgrid(np.linspace(-10,35,91),np.linspace(-10,10,55))
    ground=np.column_stack((x.ravel(),y.ravel(),(-1.7+0.012*x+0.002*y).ravel()))
    wall=ground[::3].copy()
    wall[:,2]+=1.1
    points=np.vstack((ground,wall))
    copy=points.copy()
    config=GroundConfig(fit_voxel_size=size,min_height=-2,max_height=-1)
    models,pred,budget=partition_fit(points,split_near=split,config=config)
    assert sum(budget)==300
    assert len(models)==(4 if split else 3)
    np.testing.assert_array_equal(pred, np.arange(len(points))<len(ground))
    np.testing.assert_array_equal(points,copy)


def test_sparse_half_inherits_and_outside_bounds_stays_false():
    x,y=np.meshgrid(np.linspace(-10,4.9,12),np.linspace(0,10,15))
    points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,-1.73)))
    probe=np.array([[-1.,-1.,-1.73],[5,0,-1.73],[20,0,-1.73],[35,0,-1.73],[35.01,0,-1.73]])
    models,pred,_=partition_fit(np.vstack([points,probe]))
    assert models[1].source=="previous"
    assert pred[-5:].tolist()==[True,True,True,True,False]


def test_empty_and_invalid_input():
    models,mask,draws=partition_fit(np.empty((0,3)),config=GroundConfig(fit_voxel_size=.25))
    assert not mask.size and all(m.plane is None for m in models) and sum(draws)==0
    with pytest.raises(ValueError):
        partition_fit(np.ones((4,4)))
