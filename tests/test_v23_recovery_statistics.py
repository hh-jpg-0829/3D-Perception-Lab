import csv

import numpy as np
import pytest

from scripts.v23_full_recovery_statistics import analyze, metrics


def test_different_precision_recall_denominators_and_abstention():
    rows=np.array([[10,20,8,5,1,2.2,2],[0,10,0,0,0,0,0],[0,0,0,0,0,0,0]])
    result=metrics(rows)
    np.testing.assert_allclose(result[0],[.8,.25,2*.8*.25/(.8+.25),.1,1.1])
    assert np.isnan(result[1,0]) and result[1,1]==result[1,2]==0 and np.isnan(result[2]).all()


def test_paired_bootstrap_resamples_scenes_and_requires_identical_references(tmp_path):
    rows=[]
    for scene in ("A","B"):
        for method,hit in (("static",1),("gated",2 if scene=="A" else 1)):
            rows.append(dict(method=method,budget=512,domain="all",scene=scene,anchor="a"+scene,
                    candidate_sha256=scene,reference_sha256=scene,n_out=2,n_ref=2,hit_out=hit,hit_ref=hit,
                    free_insertions=0,chamfer_m=.2,status="ok"))
    def save(path):
        with path.open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    f=tmp_path/"scores.csv"
    save(f)
    result=analyze(f,tmp_path/"out",draws=200,seed=9,references=("static",))
    fs=next(r for r in result["contrasts"] if r["metric"]=="fscore")
    assert fs["delta_micro"]==fs["delta_scene_macro"]==.25
    assert fs["micro_ci95"]==fs["scene_macro_ci95"]==[0.,.5]
    rows[-1]["reference_sha256"]="other"
    save(tmp_path/"mismatch.csv")
    with pytest.raises(ValueError,match="references differ"):
        analyze(tmp_path/"mismatch.csv",tmp_path/"failed")
