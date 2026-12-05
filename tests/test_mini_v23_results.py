"""Offline checks of V2.3 frame-level recounting and fixed-budget provenance."""
import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def results(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    return importlib.import_module("mini_v23_results")


def test_recount_bev_uses_pooled_counts_and_defined_frames(results):
    base = dict(scene="A", evaluated_cells=5)
    rows = [dict(base,anchor=0,tp=1,fp=1,fn=2,iou=.25),
            dict(base,anchor=1,tp=1,fp=0,fn=0,iou=1),
            dict(base,anchor=2,tp=0,fp=0,fn=0,iou=None)]
    out = results.recount_bev(rows)
    assert out["frames"] == 3 and out["defined_frame_ious"] == 2
    assert out["iou"] == 2/5 and out["macro_iou"] == .625
    rows[2]["iou"] = 0
    with pytest.raises(ValueError, match="independently recounts"):
        results.recount_bev(rows)


def test_recount_geometry_counts_empty_output_misses_and_cd_denominators(results):
    common = dict(candidates=4,domain_candidates=4,free_insertions=0,distinct_bev_cells=0)
    rows = [dict(common,n_out=0,n_ref=2,hit_out=0,hit_ref=0,selected=0,chamfer_m=""),
            dict(common,n_out=2,n_ref=2,hit_out=2,hit_ref=1,selected=2,chamfer_m="0.7")]
    total = results.recount_geometry(rows)
    assert total["coverage"] == .25 and total["precision"] == 1 and total["recall"] == .25
    assert total["fscore"] == .4 and total["chamfer_m"] == .7
    assert (total["cd_defined"],total["empty_output"],total["frames"]) == (1,1,2)


def test_replay_uses_raw_point_rows_and_refuses_short_budget(tmp_path, results):
    dest = tmp_path/"000006"
    dest.mkdir()
    xyz = np.array([[1.,0.,1.], [1.05,0.,1.], [1.5,0.,1.]])
    order = np.arange(3)
    blocked = np.zeros(3,dtype=bool)
    for m in results.GEOMETRY:
        np.savez(dest/f"{m}.npz",xyz=xyz,source=np.column_stack(([4,4,4], order)),reference=xyz,
                 reference_row=order,eligible_order=order,blocked=blocked)
    seeds = [2,3]
    records = {}
    for m in (*results.GEOMETRY,*results.SELECTORS):
        for s in ([""] if m in results.GEOMETRY else map(str,seeds)):
            if m in results.SELECTORS:
                np.savez(dest/f"{m}_{s}.npz",order=order,blocked=blocked,common_capacity=3)
            records[m,s,"512"] = dict(n_out=3,n_ref=3,hit_out=3,hit_ref=3,chamfer_m=0,distinct_bev_cells=2)
    results.verify_selections(dest,records,[512],seeds)
    records["normal","","512"]["n_out"] = 2
    with pytest.raises(ValueError, match="selection disagrees"):
        results.verify_selections(dest,records,[512],seeds)
