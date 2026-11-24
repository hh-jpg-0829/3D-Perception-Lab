"""Synthetic sampling, motion direction, restart policy, and normal-entrypoint coverage."""

import csv
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def runner():
    return run_path(str(ROOT/"scripts/run_icp_odometry.py"))


def test_sampling_uses_independent_ground_and_non_ground_centroids(runner):
    xyz = np.array([[.01,0,0,1],[.09,0,0,1],[.11,0,0,1],[.6,0,0,1]],dtype=np.float32)
    ground = np.array([True,True,False,False])
    config = dict(all_voxel=.3,nonground_voxel=.25,ground_voxel=1.)
    actual = runner["sample_clouds"](xyz,ground,config)
    np.testing.assert_allclose(actual["A"][:,0],[(.01+.09+.11)/3,.6])
    np.testing.assert_allclose(actual["B"][:,0],[.11,.6])
    np.testing.assert_allclose(actual["C"][:,0],[.05,.11,.6])
    assert actual["B"].dtype == np.float64
    with pytest.raises(ValueError,match="boolean ground mask"):
        runner["sample_clouds"](xyz,ground[:1],config)


def test_chain_maps_current_to_previous_and_clears_velocity_on_failure(runner):
    scans = [{"C":np.array([[i,0,0]])} for i in range(7)]
    frames = [dict(frame=i) for i in range(len(scans))]
    used = []

    def register(source,target,init_transform):
        i = source[0,0]
        assert target[0,0] == i-1
        used.append(None if init_transform is None else init_transform[0,3])
        step = np.eye(4)
        step[0,3] = i
        return step, dict(status="converged" if i != 3 else "degenerate",usable=i!=3,converged=i!=3)

    scans[5] = None
    poses,links,segments,rows = runner["estimate_links"](scans,frames,"C","constant_velocity",{},register)
    assert used == [None,1,2,None]
    assert list(segments) == [0,0,0,1,1,-1,2]
    np.testing.assert_allclose(poses[[0,1,2,3,4,6],0,3],[0,1,3,0,4,0])
    assert np.isnan(links[[0,3,5,6]]).all()
    assert [r["current"] for r in rows if r["status"]=="input_gap"] == [5,6]
    summary,rpe,_,errors,_ = runner["evaluate_run"](list(range(7)),np.tile(np.eye(4),(7,1,1)),poses,links,segments,rows,[1,2])
    assert summary["hard_failures"] == 1 and summary["input_gaps"] == 2
    assert [(r["previous"],r["current"]) for r in errors if r["gap"]==2] == [(0,2)]
    assert rpe[1]["translation_m_count"] == 1


def test_batch_outputs_segment_local_metrics_and_preserves_past_runs(tmp_path,runner):
    seq = tmp_path/"sequences/99"
    (seq/"velodyne").mkdir(parents=True)
    (seq/"labels").mkdir()
    (tmp_path/"poses").mkdir()
    eye = np.eye(4)[:3].reshape(1,12)
    values = " ".join(map(str,eye.ravel()))
    (seq/"calib.txt").write_text(f"P2: {values}\nTr: {values}\n")
    np.savetxt(tmp_path/"poses/99.txt",np.repeat(eye,5,axis=0))
    cloud = np.random.default_rng(14).uniform([0,-3,0,0],[4,3,1,1],(90,4)).astype("<f4")
    for i in (1,2,4):
        cloud.tofile(seq/f"velodyne/{i:06d}.bin")
        np.zeros(90,dtype="<u4").tofile(seq/f"labels/{i:06d}.label")
    scope = json.loads((ROOT/"configs/v2_dataset_scope.json").read_bytes())
    scope.update(stage_4_trajectories={"99":[1,4]},sequences={"99":{"scans":[0,4]}})
    scope_path = tmp_path/"scope.json"
    scope_path.write_text(json.dumps(scope))
    path = tmp_path/"output"
    benchmark = runner["benchmark"]
    args = (tmp_path,scope_path,ROOT/"configs/perception_kitti.yaml",ROOT/"configs/icp_kitti.yaml",path)
    assert not benchmark(*args,workers=2)
    with (path/"trajectory_summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows)==6 and all(r["usable"]=="1" and r["input_gaps"]=="2" for r in rows)
    with np.load(path/"trajectories.npz") as z:
        assert np.array_equal(z["99_A_identity_segments"],[0,0,-1,1])
        np.testing.assert_allclose(z["99_C_constant_velocity_poses"][1],np.eye(4),atol=1e-12)
    for n in ("trajectory_xy.png","z_drift.png"):
        assert (path/n).stat().st_size > 1000
    with pytest.raises(FileExistsError):
        benchmark(*args)
