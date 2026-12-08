from dataclasses import replace

import numpy as np
import pytest

from perception_lab.world_model.full_motion_prior import MotionPriorInterface
from perception_lab.world_model.full_recovery import HistoricalSweep
from perception_lab.world_model.mini_geometry import cells


def history():
    rows = np.array([[10.,0.,1.,3.],[10.,.1,1.,5.],[20.,3.,1.,2.],[30.,-3.,1.,4.]])
    return [HistoricalSweep(f"lid{i}",stamp,rows.copy(),"radar"+str(i),np.array([1,-1,7,1]),
                np.array([[4.,1.],[0.,0.],[-2.,1.],[4.,1.]]),stamp-23000,np.array([.3,np.nan,1.,.6]))
            for i,stamp in enumerate((900000,800000,700000))]


def test_planar_motion_units_confidence_and_temporal_slots():
    prior = MotionPriorInterface()(history(),1000000)
    np.testing.assert_allclose(prior.timestamp_delta,[.3,.2,.1])
    rec = prior.point_records[0]
    np.testing.assert_allclose(rec["warped_xyz"][0],[11.2,.3,1.])
    np.testing.assert_allclose(rec["warped_xyz"][1],[10,.1,1.])
    assert rec["radar_lidar_age_s"] == pytest.approx(.023)
    _,bins = cells(rec["raw_xyzi"][:,:3])
    x,y = bins[0]
    np.testing.assert_allclose(prior.motion_xy[0,:,x,y],[4,1])
    assert prior.motion_confidence[0,0,x,y] == pytest.approx(.4)
    model = prior.for_transformer()
    assert model["motion_prior"].shape==(4,5,160,160) and not model["motion_prior"][-1].any()
    assert model["motion_valid"].dtype==bool and model["warped_history"].shape==(4,3,160,160)
    assert np.expm1(model["warped_history"][0,0]).sum() == pytest.approx(4)


def test_zero_shuffle_radar_off_and_prior_off_are_distinct():
    f, h = MotionPriorInterface(),history()
    normal,zero,shuf,rad_off,off = [f(h,1000000,mode=m,seed=8) for m in ("gated","zero","shuffle","radar_off","prior_off")]
    assert zero.motion_valid_mask.any() and not zero.motion_xy.any() and not zero.dynamic_candidate_mask.any()
    np.testing.assert_array_equal(zero.motion_valid_mask,normal.motion_valid_mask)
    assert not rad_off.motion_valid_mask.any() and rad_off.warped_historical_features.any()
    assert not off.for_transformer()["motion_prior"].any() and not off.warped_historical_features.any()
    assert not np.array_equal(shuf.motion_xy,normal.motion_xy)
    for row in shuf.point_records:
        np.testing.assert_array_equal(row["applied_velocity_xy"][0],row["applied_velocity_xy"][3])
        np.testing.assert_array_equal(row["warped_xyz"][:,2],row["raw_xyzi"][:,2])
    for a,b in zip(shuf.point_records,f(h,1000000,mode="shuffle",seed=8).point_records,strict=True):
        np.testing.assert_array_equal(a["warped_xyz"],b["warped_xyz"])


def test_causal_radar_and_lidar_and_geometry_rejections():
    f,h = MotionPriorInterface(),history()
    with pytest.raises(ValueError,match="radar timestamp"):
        f([replace(h[0],radar_us=900001),*h[1:]],1000000)
    with pytest.raises(ValueError,match="precede"):
        f(h,900000)
    with pytest.raises(ValueError,match="physical distance"):
        f([replace(h[0],association_m=np.array([1.51,np.nan,1.,.6])),*h[1:]],1000000)
