"""Synthetic fixtures for the shared-budget nuScenes-mini recovery experiment."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mini_recovery_eval as evaluator
from perception_lab.world_model.mini_geometry import Z_EDGES
from perception_lab.world_model.mini_recovery import (
    Candidates, diverse_order, in_free_voxels, posterior_rank,
)


def test_no_motion_discount_and_below_observation_band_never_wraps_to_last_slab():
    mid = (Z_EDGES[1] + Z_EDGES[2]) * .5
    xyz = np.array([[5., 0., mid], [6., 0., mid], [7., 0., mid], [8., 0., -.25]])
    points = Candidates(xyz, np.column_stack((np.zeros(4, dtype=int), np.arange(4))),
                        np.array([True, False, False, True]))
    free = np.zeros((160, 160, 3), dtype=bool)
    free[28, 80, 1] = True
    free[32, 80, -1] = True
    occ = np.zeros((160, 160))
    occ[[20, 24, 28, 32], 80] = [.9, .8, 1., .1]
    prediction = {"posterior_occ": occ, "posterior_uncertainty": np.zeros_like(occ)}
    order, _, blocked = posterior_rank(points, prediction, free)
    assert order.tolist() == [0, 1, 3]
    assert blocked.tolist() == [False, False, True, False]
    assert not in_free_voxels(np.array([[8., 0., Z_EDGES[-1]]]), free)[0]


def test_spatial_round_robin_respects_raw_rank_inside_and_between_rounds():
    ij = np.array([[4, 7], [4, 7], [4, 7], [6, 7], [6, 7], [8, 7]])
    order = np.array([1, 0, 3, 2, 4, 5])
    assert diverse_order(order, ij).tolist() == [1, 3, 5, 0, 4]
    assert diverse_order(order[:0], ij).shape == (0,)


def test_scores_pair_shuffle_and_both_selectors_at_every_budget(tmp_path, monkeypatch):
    # Two heterogeneous sources (with an independently permuted two-velocity field),
    # few XY cells and several height-separated returns make cap=2 binding.
    class Fixture:
        def recovery_anchors(self, scene):
            return [0, 6]

        def raw_lidar(self, scene, index, anchor):
            return np.array([[x, 0., z, 1.] for x in (5.1, 6.1, 7.1)
                             for z in (1.0, 1.3, 1.6, 1.9)])

        def raw_radar(self, scene, index, anchor):
            return np.array([[5.1, 0., 1., 1., 1.5, 0.], [7.1, 0., 1., 1., -1.5, 0.]])

        def timestamp(self, scene, index):
            return index * 50_000

        def boxes(self, scene, index, anchor):
            return [dict(center=np.array([5.2, 0., 1.5]), rotation=np.eye(3),
                         size=[1., 1., 2.], speed=1.5)]

        def free_voxels(self, scene, index, anchor, *, sector_center=None):
            mask = np.zeros((160, 160, 3), dtype=bool)
            mask[20, 80, 1] = True
            return mask

    monkeypatch.setenv("MPLBACKEND", "Agg")
    (tmp_path/"figures").mkdir()
    scene = "synthetic"
    for variant in ("M7", "M7_radar_zero", "M7_camera_off"):
        for seed in (3,4):
            folder = tmp_path / "predictions" / variant / f"seed_{seed}" / scene
            folder.mkdir(parents=True)
            for anchor in (0, 6):
                np.savez(folder / f"{anchor:06d}.npz", posterior_occ=np.full((160,160),.9),
                         posterior_uncertainty=np.full((160,160),.1))
    params = dict(history_voxel_m=.12, radar_association_m=1.5, dynamic_speed_mps=.5,
                  max_points=[2, 512, 1024], case_budget=512, distance_thresholds_m=[.3],
                  posterior_occupancy_threshold=.5, uncertainty_thresholds=[.25])
    evaluator.score_run(Fixture(), tmp_path, {"recovery": params, "seeds":[3,4],
                                              "split":{"test":[scene]}})
    for filename in ("mm_wm_risk_coverage.png", "mm_wm_3d_recovery_cases.png"):
        assert (tmp_path/"figures"/filename).read_bytes().startswith(b"\x89PNG")
    with (tmp_path/"recovery/frames.csv").open(encoding="utf8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    core = {"static", "normal", "zero", "shuffle", "M7_raw_rank", "M7_diverse"}
    for anchor in (0,6):
        for budget in params["max_points"]:
            paired = [r for r in rows if r["anchor"]==str(anchor) and r["domain"]=="all"
                      and r["policy"]=="equal_points" and r["budget"]==str(budget)]
            assert core <= {r["method"] for r in paired}
            assert len({(r["n_out"], r["n_ref"]) for r in paired}) == 1
            assert all(r["free_insertions"] == "0" for r in paired)
            diverse = next(r for r in paired if r["method"]=="M7_diverse")
            assert int(diverse["n_out"]) <= 2 * int(diverse["distinct_bev_cells"])
            if anchor == 0:
                assert diverse["n_out"] == "0"
            elif budget == 512:
                assert 0 < int(diverse["n_out"]) < budget
    for r in rows:
        denominator = int(r["domain_candidates"])
        if denominator:
            assert float(r["coverage"]) == int(r["n_out"]) / denominator
