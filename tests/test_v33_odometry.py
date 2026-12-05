"""Synthetic-only checks for Huber IRLS and chronological target construction."""
import numpy as np
import pytest

from perception_lab.pointcloud.v33_odometry import SlidingSubmap, huber_weights, robust_plane


REG=dict(max_dist=.6,max_iterations=30,min_pairs=6,translation_tol=1e-7,
         rotation_tol=1e-7,rmse_tol=1e-9)


def test_huber_breakpoint_and_outlier_weights():
    assert np.allclose(huber_weights(np.array([0.,-.1,.2,-1.]),.1),[1,1,.5,.1])
    with pytest.raises(ValueError):
        huber_weights(np.array([0]),0)


def test_irls_translation_and_normal_signs():
    a,b=np.meshgrid(np.arange(3,9),np.arange(3,9))
    a,b=a.ravel(),b.ravel()
    z=np.zeros_like(a)
    target=np.vstack((np.c_[a,b,z],np.c_[a,z,b],np.c_[z,a,b]))
    n=np.repeat(np.eye(3)[::-1],len(z),axis=0)
    shift=np.array([.15,-.08,.03])
    for signs in (np.ones(len(n)),np.where(np.arange(len(n))%2,-1,1)):
        pose,info=robust_plane(target-shift,target,np.eye(4),signs[:,None]*n,
                               delta=.10,**REG)
        assert info["converged"]
        assert np.allclose(pose[:3,3],shift,atol=1e-7)
        assert np.allclose(pose[:3,:3],np.eye(3))


def test_robust_solver_rejects_plane_degeneracy():
    points=np.array([[i,j,0] for i in range(4) for j in range(4)],dtype=float)
    _,info=robust_plane(points,points,np.eye(4),np.tile([0,0,1],(len(points),1)),delta=.1,**REG)
    assert not info["usable"] and info["status"]=="ill_conditioned"


def test_submap_order_bounds_previous_frame_and_no_future():
    sm=SlidingSubmap(window=2,voxel=.1,radius=10.,max_points=4,max_per_sweep=4)
    xyz=np.array([[2.,0,0],[4,0,0],[20,0,0]])
    a=np.eye(4)
    sm.add(33,xyz,a)
    with pytest.raises(ValueError):
        sm.target_before(33)
    assert np.allclose(sm.target_before(34),xyz[:2])
    b=a.copy()
    b[0,3]=1.
    sm.add(34,xyz[:1]-[1,0,0],b)
    assert np.allclose(sm.target_before(35),[[1,0,0],[3,0,0]])
    with pytest.raises(ValueError):
        sm.add(36,xyz,b)
    sm.add(35,xyz[:1]-[1,0,0],b)
    assert np.allclose(sm.target_before(36),[[1,0,0]])
    assert sm.bytes_stored<=2*(4*4*8+4*4*8)
