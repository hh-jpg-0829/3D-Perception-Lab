import numpy as np
import pytest

torch = pytest.importorskip("torch")
from perception_lab.learning.v33_pointnet import (PointNetSuite, make_model, observation_features,
                                                   plane_channels, yaw_features)
from perception_lab.pointcloud.ground import GroundSegment


def test_plane_boundaries_orientation_and_invalid():
    p=np.array([0.,0.,1.,1.7])
    segments=[GroundSegment(p,"local"),GroundSegment(None,"none"),GroundSegment(p,"previous")]
    xyz=np.array([[-10,0,-1.8],[4.999,0,-1.7],[5,0,-1.7],[19.9,0,0],[20,0,-1.4],[35,0,-1.7]])
    np.testing.assert_allclose(plane_channels(xyz,segments),
        [[-.1,1],[0,1],[0,0],[0,0],[.3,1],[0,1]],atol=1e-7)


def test_observation_recomputes_channels_and_preserves_input_rows():
    rng=np.random.default_rng(19)
    xy=rng.uniform([-9,-10],[33,10],(900,2))
    roi=np.column_stack((xy,np.full(len(xy),-1.7),rng.random(len(xy)))).astype(np.float32)
    scan=np.vstack(([99,0,0,0],roi)).astype(np.float32)
    original=scan.copy()
    rows, base=observation_features(scan,use_plane=False)
    rows2, extra=observation_features(scan,use_plane=True)
    np.testing.assert_array_equal(rows, np.arange(1,len(scan)))
    np.testing.assert_array_equal(rows,rows2)
    np.testing.assert_array_equal(extra[:,:4],base)
    np.testing.assert_allclose(extra[:,4],0,atol=1e-6)
    assert (extra[:,5]==1).all()
    higher=scan.copy()
    higher[1,2]+=.4
    _, moved=observation_features(higher,use_plane=True)
    assert moved[0,4]>.39
    np.testing.assert_array_equal(scan,original)
    _,tiny=observation_features(scan[:2],use_plane=True)
    np.testing.assert_array_equal(tiny[:,4:],np.zeros((1,2)))


def test_yaw_in_metres_not_in_normalized_coordinates():
    # Origin of the LiDAR: (x=2.5, y=0) -> (x=0,y=2.5) under +90 degrees.
    x=np.array([[(2.5-12.5)/22.5,0.,.1,.2,-.02,1.]],np.float32)
    rotated=yaw_features(x,np.pi/2)
    np.testing.assert_allclose(rotated[0,:2],[-12.5/22.5,2.5/12],atol=1e-6)
    np.testing.assert_array_equal(rotated[0,2:],x[0,2:])
    np.testing.assert_allclose(yaw_features(rotated,-np.pi/2),x,atol=1e-6)


def test_zero_initialized_extra_channels_and_compatible_suite(tmp_path):
    torch.manual_seed(32)
    raw=make_model("P0")
    torch.manual_seed(32)
    extra=make_model("P2")
    features=torch.randn(2,89,6)
    torch.testing.assert_close(raw(features[:,:,:4]),extra(features))
    paths=[]
    for k,model in (("P0",raw),("P2",extra)):
        paths.append(tmp_path/f"{k}.pt")
        torch.save(dict(model_state=model.state_dict(),variant=k,seed=32),paths[-1])
    suite=PointNetSuite(paths,device="cpu")
    rows,masks,timing=suite.predict(np.ones((33,4),np.float32))
    assert len(rows)==33 and masks["P0",32].dtype==np.bool_
    np.testing.assert_array_equal(masks["P0",32],masks["P2",32])
    assert timing["P0",32]["geometry_ms"]==0 and timing["P2",32]["geometry_ms"]>=0
    rows,empty,_=suite.predict(np.empty((0,4),np.float32))
    assert rows.size==0 and all(v.shape==(0,) for v in empty.values())
