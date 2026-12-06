"""Offline fixtures for the V5 six-arm sensor operator. No model, labels or real data."""
from dataclasses import replace

import numpy as np
import pytest

from scripts import v5_paired_inputs as v5
from scripts import v5_score_sector as sector


def pose(x=0., angle=0.):
    m = np.eye(4)
    s, c = np.sin(angle), np.cos(angle)
    m[:2, :2] = ((c, -s), (s, c))
    m[0, 3] = x
    return m


def lidar(*, count=10, locations=None, egos=None, extrinsic=None):
    xyz = locations if locations is not None else [(10., 0., 1.), (10., .1, 1.),
                                                   (20., 0., 1.), (20., 0., .1), (1., 10., 0.)]
    raw = np.column_stack([xyz, np.arange(len(xyz))+1, np.full(len(xyz), 163)]).astype(np.float32)
    return [v5.LidarScan(str(i), "s", 1_547_000_000_000_000 - 50_000*i, raw.copy(),
                         egos[i] if egos else pose(), extrinsic if extrinsic is not None else pose())
            for i in range(count)]


def radar(token, t, points=((10., 0., 2., 0., 0), (20., 0., -1., 1., 6)), available=None):
    arr = np.zeros((len(points), 18))
    for i, (x,y,vx,vy,state) in enumerate(points):
        arr[i, [0,1,8,9,3,11]] = x,y,vx,vy,state,3
    return v5.RadarScan(token, "s", t, t if available is None else available, arr, pose(), pose(),
                        np.arange(len(points)) + 1000)


def slots(scans):
    ordered = [s.token for s in scans[1:]] + [scans[-1].token] * (10-len(scans))
    return [ordered[i] for i in (3, 6, 2, 4, 1, 0, 7, 5, 8)]


def test_sector_double_closed_origin_behind_and_outside():
    edge = np.tan(np.deg2rad(15.))
    xyz = np.array([[1,edge,0],[1,-edge,0],[1,np.nextafter(edge,np.inf),0],[1,np.nextafter(-edge,-np.inf),0],
                    [0,0,0],[-1,0,0],[1,0,0]])
    assert v5.front_sector(xyz).tolist() == [True,True,False,False,False,False,True]


def test_clean_matches_official_math_and_order_with_ego_filter_and_ring_removed():
    scans = lidar(locations=[(.25, .25, .1), (1,0,1), (10,3,2),(-1.3,-.8,0)],
                  egos=[pose(.1*i, .02*i) for i in range(10)], extrinsic=pose(.8, np.pi/2))
    ref_global = scans[0].global_from_ego @ scans[0].ego_from_lidar
    stack = [np.column_stack([scans[0].points[:, :4], np.zeros(4)]).astype(np.float32)]
    for tk in slots(scans):
        s = scans[int(tk)]
        m = np.linalg.solve(ref_global, s.global_from_ego @ s.ego_from_lidar)
        points = s.points[~((abs(s.points[:,0]) < 1) & (abs(s.points[:,1]) < 1)), :4].T.copy()
        points[:3] = m.dot(np.vstack([points[:3], np.ones(points.shape[1])]))[:3]
        dt = 1e-6*scans[0].timestamp_us - 1e-6*s.timestamp_us
        stack.append(np.column_stack([points.T,np.full(points.shape[1],dt)]).astype(np.float32))
        scans[int(tk)] = replace(s, ref_from_lidar=m)
    result = v5.build_paired_inputs(scans, [], reader_tokens=slots(scans), seed=7)
    assert np.array_equal(np.concatenate(stack), result.inputs["Clean"])
    assert len(result.inputs["Clean"]) == 4 + 9*3
    assert result.audit["reader_history"] == slots(scans)


def test_static_gated_nn_shuffle_share_exact_donors_and_ages_and_keep_full_old_scans():
    scans = lidar()
    time = scans[-1].timestamp_us
    r = radar("r", time)
    res = v5.build_paired_inputs(scans, [r], reader_tokens=slots(scans), seed=3)
    a, l = res.audit, res.lineage
    assert a["counts"]["Clean"] == 50 and a["counts"]["Dropout"] == 30
    assert a["appended_per_compensation_arm"] == 20 and a["gated_points"] == 15
    assert a["matched_distinct_radar"] == 2 and a["shuffled_distinct_moved"] == 2
    assert l["source"].tolist() == [[i,j] for i in range(5,10) for j in range(4)]
    for k in (v5.STATIC,v5.GATED,v5.SHUFFLE,v5.NN):
        assert len(res.inputs[k]) == 50
        assert np.array_equal(res.inputs[k][:30], res.inputs["Dropout"])
        assert np.array_equal(res.inputs[k][30:, 3:], res.inputs[v5.STATIC][30:,3:])
        assert (res.inputs[k][30:,4] == 0).all()
    assert np.allclose(res.inputs[v5.GATED][30,:3], [10.5,0,1])  # +2 m/s, age .25 s
    assert np.allclose(res.inputs[v5.SHUFFLE][30,:3], [9.75,.25,1])
    assert np.allclose(res.inputs[v5.SHUFFLE][31,:3], [9.75,.35,1])  # shares radar ID
    assert np.allclose(res.inputs[v5.GATED][33,:3], [20,0,.1])
    assert np.allclose(res.inputs[v5.NN][33,:3], [19.75,.25,.1])  # quality-only control
    assert np.allclose(res.inputs[v5.GATED][-4,:3], [10.9,0,1])
    assert np.allclose(l["history_dt_seconds"][::4], [.25,.30,.35,.40,.45])


def test_repeated_slots_never_create_donors_or_allow_recent_sector_points():
    short = lidar(count=2, locations=[(.1,.1,1),(10,0,1),(0,5,1)])
    result = v5.build_paired_inputs(short, [], reader_tokens=slots(short), seed=7)
    assert result.audit["appended_per_compensation_arm"] == 0
    assert result.audit["padded_slots"] == 8
    assert len(result.inputs["Clean"]) == 3 + 9*2
    assert len(result.inputs["Dropout"]) == 11  # (.1,.1) is at 45° and survives in the anchor only
    assert np.array_equal(result.inputs[v5.GATED], result.inputs[v5.STATIC])
    only = lidar(count=1, locations=[(.1,0.,1),(10,0,1)])
    result = v5.build_paired_inputs(only, [], reader_tokens=slots(only), seed=1)
    assert result.inputs["Clean"].shape == (11,5) and result.inputs["Dropout"].shape == (0,5)
    assert result.lineage["source"].shape == (0,2)
    with pytest.raises(ValueError, match="multiset"):
        v5.build_paired_inputs(short, [], reader_tokens=["0"]*9, seed=4)


def test_measurement_and_availability_both_causal_and_same_scene():
    s = lidar(count=6)
    stamp = s[-1].timestamp_us
    old = radar("old",stamp-5)
    later = radar("later",stamp-1,available=stamp+1)
    future = radar("future",stamp+1)
    other = replace(radar("other",stamp), scene_token="other")
    res = v5.build_paired_inputs(s, [old,later,future,other], reader_tokens=slots(s), seed=2)
    assert res.audit["radar_reads"] == [("5", "old", stamp-5, stamp-5)]
    with pytest.raises(ValueError, match="Ambiguous"):
        v5.build_paired_inputs(s, [old,replace(old,token="dup")], reader_tokens=slots(s), seed=2)


def test_status_speed_height_distance_boundaries_and_original_rowid_tie():
    scan = lidar(count=1)[0]
    r = radar("r",scan.timestamp_us,points=[(10,0,.5,0,2),(10,0,40,0,6),(30,0,40.1,0,0),
                                           (40,0,1,0,1),(50,0,1,0,0),(60,0,1,0,0)])
    r.points[4,14] = 1
    r.points[5,11] = 2
    r = replace(r, row_ids=np.array([11,10,20,21,22,23]))
    xyz = np.array([[11.5,0,.25],[11.50001,0,1],[10,0,.249],[30,0,1],[40,0,1],[50,0,1],[60,0,1]])
    ids, _, g, n = v5.associations(xyz,scan,r,scan)
    assert ids[g[0]] == 10 and g.tolist()[1:] == [-1]*6
    assert n.tolist() == [1,-1,1,2,3,-1,-1]


def test_historical_position_and_velocity_rotation_preserve_radar_and_lidar_axes():
    # Historical ego sees point x=10, while translated reference ego sees it at x=15.
    scans = lidar(count=6, locations=[(10,0,1)], egos=[pose()]*5+[pose(5)])
    r = radar("r",scans[5].timestamp_us,points=[(0,-10,0,-3,0)])
    r = replace(r, global_from_ego=pose(5), ego_from_radar=pose(0,np.pi/2))
    res = v5.build_paired_inputs(scans,[r],reader_tokens=slots(scans),seed=1)
    assert np.allclose(res.inputs[v5.STATIC][-1,:3],[15,0,1])
    assert np.allclose(res.inputs[v5.GATED][-1,:3],[15.75,0,1])
    assert np.array_equal(res.inputs[v5.GATED], res.inputs[v5.SHUFFLE])  # one matched echo


def test_warped_donor_leaving_sector_stays_in_all_paired_arms():
    scans = lidar(count=6, locations=[(10.,0.,1.)])
    r = radar("r", scans[-1].timestamp_us, points=[(10.,0.,0.,40.,6)])
    res = v5.build_paired_inputs(scans, [r], reader_tokens=slots(scans), seed=1)
    assert res.audit["appended_per_compensation_arm"] == 1
    assert np.array_equal(res.inputs[v5.GATED][-1], [10.,10.,1.,1.,0.])
    assert v5.front_sector(res.inputs[v5.STATIC][-1:])[0]
    assert not v5.front_sector(res.inputs[v5.GATED][-1:])[0]
    assert res.audit["donor_counts_by_scan"]["5"]["gated"] == 1


def test_velocity_gate_recovers_synthetic_dynamic_target_in_production_sector_score():
    """Known 8 m/s motion with a 0.25 s LiDAR donor and a nearby ground return."""
    scans = lidar(count=6, locations=[(8., 0., 1.), (8., 0., .1)])
    measurement = radar("r", scans[-1].timestamp_us, points=[(8., 0., 8., 0., 0)])
    result = v5.build_paired_inputs(scans, [measurement], reader_tokens=slots(scans), seed=7)

    donor_start = len(result.inputs["Dropout"])
    static, gated = (result.inputs[arm][donor_start:] for arm in (v5.STATIC, v5.GATED))
    np.testing.assert_array_equal(static[:, :2], [[8., 0.], [8., 0.]])
    np.testing.assert_array_equal(gated[:, :2], [[10., 0.], [8., 0.]])
    np.testing.assert_array_equal(static[:, 2:], gated[:, 2:])

    # Use each compensated donor as a deterministic center proxy, then call
    # the real V5 matching and AP functions with identical confidence and GT.
    gt = [dict(x=10., y=0., idx=0, motion="dynamic")]

    def ap_by_distance(points):
        x, y = points[0, :2]
        detection = [dict(x=x, y=y, idx=0, score=.9)]
        scores = []
        for distance in sector.DISTANCES:
            matches = sector.match_frame(gt, detection, distance)
            matches[0]["input_index"] = 0
            scores.append(sector.class_metrics(matches, 1, "dynamic")["ap"])
        return scores

    assert ap_by_distance(static) == pytest.approx([0., 0., 0., 1.])
    assert ap_by_distance(gated) == pytest.approx([1., 1., 1., 1.])
