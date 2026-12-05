"""Synthetic checks for pairing, timing boundaries and incomplete-window reporting."""

import numpy as np
import pytest

from scripts import benchmark_icp_plane as runner


def test_rejects_same_size_window_with_changed_sampling():
    current = {"sequence":"04","frame":0,"status":"ok",**dict.fromkeys(runner.COUNT_FIELDS,20)}
    archived = {k:str(v) for k,v in current.items()}
    runner.check_sampling([current],[archived])
    with pytest.raises(ValueError,match="points_C"):
        runner.check_sampling([current],[archived | {"points_C":"21"}])
    with pytest.raises(ValueError,match="Unpaired input"):
        runner.check_sampling([current],[archived | {"frame":"1"}])


def test_planar_target_reports_timed_failure_without_full_window_ate():
    xy = np.stack(np.meshgrid(np.arange(8)*.1,np.arange(8)*.1),axis=-1).reshape(-1,2)
    xyz = np.column_stack((xy,np.zeros(len(xy))))
    ids = [20,21,22]
    frames = [{"frame":i} for i in ids]
    samples = [{"C":xyz} for i in ids]
    register = runner.timed_solver({"k":10,"min_planarity":0.15},1e-6)
    poses,links,segments,pairs = runner.estimate_links(samples,frames,"C",runner.CV,{},register)
    ref = np.tile(np.eye(4),(len(ids),1,1))
    summary,errors,_,_,_ = runner.evaluate_run(ids,ref,poses,links,segments,pairs,[1,5,10])
    row = runner.comparison_row(runner.PLANE,{"group":"C"},summary,errors,workers=1,pairs=pairs)
    assert row["hard_failures"]==2 and row["segment_count"]==3
    assert not row["complete_window"] and row["ate_first_m_rmse"] is None
    assert row["rpe_1_pairs"]==0 and row["rpe_1_translation_m_mean"] is None
    assert np.isnan(links).all() and not any(pair["used_velocity"] for pair in pairs)
    assert all(p["target_valid_normals"]>6 for p in pairs)
    assert row["total_ms_median"] >= 0
    assert row["icp_ms_median"]>=0 and row["normals_ms_median"]>=0
