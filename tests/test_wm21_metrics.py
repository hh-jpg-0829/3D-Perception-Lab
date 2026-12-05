import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from wm21_tables import stats


def test_unattainable_precision_has_no_reportable_recall():
    counts = dict(fix_tp=-1,fix_fp=-1,fix_fn=-1,moving_hits=0,moving_total=0,new_hits=0,new_total=0)
    result = stats(counts,1)
    assert result["fix_recall"] is None and result["fix_precision"] is None
    assert result["new_occ_recall"] is None


def test_unknown_dynamic_and_free_use_different_denominators():
    pytest.importorskip("torch")
    from wm21_score import window_counts
    pred = np.array([[[[1,1,1,0]]]],dtype=bool)
    truth = np.array([[[[1,0,0,1]]]],dtype=bool)
    moving = np.array([[[[0,0,0,1]]]],dtype=bool)
    free = np.array([[[[0,1,0,0]]]],dtype=bool)
    zeros = np.zeros_like(pred)
    data = dict(future=truth,dynamic=moving,history=zeros,history_dynamic=zeros)
    result = window_counts(pred,moving,None,None,data,dict(future_free=free))
    expected = {"occ_fp":2,"occ_fn":1,"known_occ_fp":1,"unknown_pred_occ":1,"dyn_tp":1,
                "new_hits":0,"dyn_new_hits":1,"new_total":1,"static_fn":0}
    assert {k:result[k].item() for k in expected} == expected


def test_recovery_distances_account_for_empty_and_asymmetric_proposals():
    from wm21_recover import distances, sector
    sample = np.array([[1.,0.,0.],[2.,0.,0.]])
    empty = distances(sample[:0],sample,.3)
    assert empty["cd_m"] is None and empty["fn"] == 2 and empty["fscore"] == 0
    reduced = distances(sample[:1],sample,.3)
    assert reduced["cd_m"] == .25
    assert reduced["precision"] == 1 and reduced["recall"] == .5
    assert sector(np.array([[1.,0.,0.],[0.,1.,0.]]),30).tolist() == [True,False]
