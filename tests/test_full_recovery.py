from dataclasses import replace

import numpy as np
import pytest

from perception_lab.world_model.full_recovery import (
    HistoricalSweep, centerpoint_input, freeze_history, physical_common_domain, projected_xyz, select_budget)
from perception_lab.world_model.mini_geometry import GRID, Z_EDGES, cells
from scripts.v23_full_recovery_eval import recovery_windows


def sweep():
    x,y = np.meshgrid(np.arange(10,35,.25),np.arange(-1.5,1.5,.25),indexing="ij")
    n = x.size
    xyzi = np.column_stack((x.ravel(),y.ravel(),np.ones(n),np.arange(n)))
    ids = np.arange(n)%2
    velocity = np.column_stack((ids+1,ids*0.))
    return HistoricalSweep("l1",900000,xyzi,"r1",ids,velocity)


def test_source_pool_frozen_before_warp_and_current_sweep_rejected():
    s = sweep()
    pool = freeze_history([s,replace(s,token="past",timestamp_us=750000)],1000000)
    changed = freeze_history([replace(s,velocity_xy=s.velocity_xy*5),
                              replace(s,token="past",timestamp_us=750000)],1000000)
    np.testing.assert_array_equal(pool.source[:,0],0)
    np.testing.assert_array_equal(pool.source[:,1],np.arange(len(s.xyzi)))
    assert pool.sha256 == changed.sha256 and not np.array_equal(projected_xyz(pool,"gated"),projected_xyz(changed,"gated"))
    with pytest.raises(ValueError,match="noncausal"):
        freeze_history([s],900000)


def test_velocity_displacement_and_shuffle_keep_shared_radar_row_associations():
    pool = freeze_history([sweep()],1000000)
    xy = pool.xyzi[:,:2]
    gated = projected_xyz(pool,"gated")[:,:2]-xy
    shuffled = projected_xyz(pool,"shuffle",seed=3)[:,:2]-xy
    np.testing.assert_allclose(gated,pool.motion_xy*.1,atol=3e-6)
    np.testing.assert_allclose(shuffled[::2,0],.2,atol=3e-6)
    np.testing.assert_allclose(shuffled[1::2,0],.1,atol=3e-6)
    np.testing.assert_array_equal(projected_xyz(pool,"static"),projected_xyz(pool,"zero"))


def test_fixed_budget_free_conflict_ranking_and_detector_coordinates():
    pool = freeze_history([sweep()],1000000)
    free = np.zeros((*GRID.shape,len(Z_EDGES)-1),bool)
    xyz = projected_xyz(pool,"static")
    _, ij = cells(xyz)
    free[tuple(ij[0])+(1,)] = True   # z=1 belongs to [1, 1.8)
    posterior = {"posterior_occ":np.ones(GRID.shape),"posterior_uncertainty":np.ones(GRID.shape)}
    posterior["posterior_uncertainty"][tuple(ij[1])] = 0.
    selfree = select_budget(pool,xyz,free,512,seed=17,posterior=posterior)
    assert selfree.status=="ok" and selfree.rows[0]==1 and 0 not in selfree.rows and len(selfree.rows)==512
    assert selfree.free_rejections == 1
    tf = np.eye(4)
    tf[:3,3] = [1,0,2]
    visible = np.array([[1.,5.,2.,14.]])
    out = centerpoint_input(visible,pool,selfree,tf)
    np.testing.assert_allclose(out[0],[0,5,0,14,0])
    np.testing.assert_allclose(out[1:,:3],selfree.xyz-tf[:3,3],atol=1e-6)
    np.testing.assert_array_equal(out[1:,3],pool.xyzi[selfree.rows,3])
    assert np.all(out[:,4]==0) and out.dtype==np.float32
    with pytest.raises(ValueError,match="damaged"):
        centerpoint_input(np.array([[5.,0.,2.,14.]]),pool,selfree,tf)
    abstain = select_budget(pool,xyz,np.ones_like(free),1024,seed=17)
    assert abstain.status=="insufficient_candidates" and len(abstain.rows)==0
    with pytest.raises(ValueError):
        centerpoint_input(visible,pool,abstain,tf)


def test_recovery_roster_includes_boundaries_and_ignores_all_future_supervision():
    sensor_rows = []
    for ch in ("LIDAR_TOP","CAM_FRONT","RADAR_FRONT"):
        for i in range(11):
            sensor_rows.append(dict(token=ch+str(i),scene="one",timestamp=i*50000,channel=ch,is_key_frame=i in (0,10)))
    sensors = {r["token"]:r for r in sensor_rows}
    rows = list(recovery_windows(sensors,set()))
    assert [r["status"] for r in rows] == ["no_history","complete"]
    assert [r["lidar"] for r in rows[-1]["history"]]==["LIDAR_TOP4","LIDAR_TOP6","LIDAR_TOP8","LIDAR_TOP10"]
    blocked = list(recovery_windows(sensors,{"RADAR_FRONT8"}))
    assert blocked[1]["status"]=="quarantined_alias" and not blocked[1]["history"]


def test_matched_motion_contrast_uses_exactly_the_same_original_rows():
    pool = freeze_history([sweep()],1000000)
    physical = [projected_xyz(pool,m,seed=3) for m in ("static","gated","shuffle")]
    physical[1][0,:2] = [0,10]  # a candidate becomes inadmissible only in the velocity arm
    free = np.zeros((*GRID.shape,len(Z_EDGES)-1),bool)
    support = physical_common_domain(physical,free)
    assert not support[0] and support.sum() == len(pool.source)-1
    picks = [select_budget(pool,xyz,free,512,seed=9,common_domain=support) for xyz in physical]
    assert all(len(p.rows)==512 for p in picks)
    np.testing.assert_array_equal(picks[0].rows,picks[1].rows)
    np.testing.assert_array_equal(picks[1].rows,picks[2].rows)


def test_detector_recipe_rejects_changed_donor_or_refusal(tmp_path):
    from perception_lab.world_model.full_detector_input import FORMAT, array_sha, file_sha, read_detector_input

    vis,donor=np.zeros((2,5),np.float32),np.ones((512,5),np.float32)
    donor[:,4]=0
    np.save(tmp_path/"visible.npy",vis)
    np.save(tmp_path/"donor.npy",donor)
    joined=np.concatenate((vis,donor))
    row={"status":"ok","format":FORMAT,"budget":"512","points":"514","sha256":array_sha(joined),
         "visible_path":"visible.npy","relative_path":"donor.npy","visible_sha256":file_sha(tmp_path/"visible.npy"),
         "donor_sha256":file_sha(tmp_path/"donor.npy")}
    np.testing.assert_array_equal(read_detector_input(tmp_path,row),joined)
    fallback={**row,"status":"fallback_visible_only","reason":"no_history","points":len(vis),
              "sha256":array_sha(vis),"relative_path":"","donor_sha256":""}
    np.testing.assert_array_equal(read_detector_input(tmp_path,fallback),vis)
    with pytest.raises(ValueError,match="unexpected donors"):
        read_detector_input(tmp_path,{**fallback,"relative_path":"donor.npy"})
    with pytest.raises(ValueError,match="successful"):
        read_detector_input(tmp_path,{**row,"status":"abstained"})
    donor[1,0]+=1
    np.save(tmp_path/"donor.npy",donor)
    with pytest.raises(ValueError,match="identity"):
        read_detector_input(tmp_path,row)
