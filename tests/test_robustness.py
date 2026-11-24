"""Synthetic checks for nested LiDAR perturbations, paired denominators and the real CLI path."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from perception_lab.robustness import CONDITIONS, perturb_scan
from scripts.run_robustness import benchmark, common_predictions, pair_odometry
from scripts.check_robustness_baseline import verify


ROOT = Path(__file__).resolve().parents[1]
KEY = dict(sequence=7, frame=327)


@pytest.mark.parametrize("condition", list(CONDITIONS))
def test_identity_rows_intensity_and_seed_replay(condition):
    raw = np.random.default_rng(6).normal(size=(300,4)).astype("float32")
    original = raw.copy()
    result, rows = perturb_scan(raw,condition,**KEY)
    again, replay_ids = perturb_scan(raw,condition,**KEY)
    assert result.dtype == raw.dtype and np.all(np.diff(rows)>0)
    np.testing.assert_array_equal(again,result)
    np.testing.assert_array_equal(replay_ids,rows)
    np.testing.assert_array_equal(result[:,3],raw[rows,3])
    np.testing.assert_array_equal(raw,original)
    assert not np.shares_memory(raw,result)


def test_nested_drop_and_shared_standard_normals():
    raw = np.zeros((20000,4),dtype="float64")
    _, low = perturb_scan(raw,"drop30",**KEY)
    _, high = perturb_scan(raw,"drop50",**KEY)
    assert len(low)>len(high)>0 and np.isin(high,low).all()
    assert .68 < len(low)/len(raw) < .72 and .48 < len(high)/len(raw) < .52
    n2,ids = perturb_scan(raw,"noise2cm",**KEY)
    n5,_ = perturb_scan(raw,"noise5cm",**KEY)
    np.testing.assert_array_equal(ids,np.arange(len(raw)))
    np.testing.assert_allclose(n5[:,:3],2.5*n2[:,:3],rtol=1e-12)
    np.testing.assert_allclose(n2[:,:3].std(axis=0),.02,atol=.0005)
    n_changed,_ = perturb_scan(raw,"noise2cm",sequence=4,frame=327)
    assert not np.array_equal(n2,n_changed)


@pytest.mark.parametrize("condition",list(CONDITIONS))
def test_empty_scan(condition):
    scan, rows = perturb_scan(np.empty((0,4),dtype=np.float32),condition,**KEY)
    assert scan.shape == (0,4) and rows.shape == (0,)


def test_rejects_invalid_inputs():
    with pytest.raises(ValueError,match="Unknown"):
        perturb_scan(np.zeros((2,4)),"bad",**KEY)
    with pytest.raises(ValueError,match="integers"):
        perturb_scan(np.zeros((2,4)),"drop50",sequence=4,frame=-1)
    with pytest.raises(ValueError,match="shape"):
        perturb_scan(np.zeros((2,3)),"clean",**KEY)


def test_noise_roi_crossings_use_intersection_of_original_rows():
    common, clean_mask, noisy_mask = common_predictions(
        (np.array([1,3,6]), np.array([True,False,True])),
        (np.array([0,3,6]), np.array([True,True,False])))
    np.testing.assert_array_equal(common,[3,6])
    np.testing.assert_array_equal(clean_mask,[False,True])
    np.testing.assert_array_equal(noisy_mask,[True,False])


def test_rpe_matches_by_sequence_gap_and_original_endpoints():
    def row(seq, cond, i, j, x):
        return dict(sequence=seq,condition=cond,previous=i,current=j,gap=j-i,translation_m=x,rotation_deg=2*x)
    rows = [row("07","clean",7,8,.2), row("04","clean",7,8,.3), row("07","noise2cm",7,8,.5),
            row("07","noise2cm",7,9,1.)]
    pair_odometry(rows)
    assert rows[2]["delta_translation_m"] == pytest.approx(.3)
    assert rows[2]["delta_rotation_deg"] == pytest.approx(.6)
    assert rows[3]["clean_translation_m"] is None and rows[3]["delta_rotation_deg"] is None


def test_batch_handles_missing_scan_and_keeps_paired_row_counts(tmp_path):
    sequence = tmp_path/"sequences/99"
    (sequence/"velodyne").mkdir(parents=True)
    (sequence/"labels").mkdir()
    (tmp_path/"poses").mkdir()
    ident = np.eye(4)[:3].reshape(1,12)
    pose_text = " ".join(map(str,ident.ravel()))
    (sequence/"calib.txt").write_text(f"P2: {pose_text}\nTr: {pose_text}\n")
    np.savetxt(tmp_path/"poses/99.txt",np.repeat(ident,5,axis=0))
    rng = np.random.default_rng(22)
    raw = rng.uniform([0,-3,-1.6,0],[8,3,-1.59,1],(120,4)).astype("<f4")
    raw[80:,2] += 1.5
    label = np.where(raw[:,2]<-1,40,50).astype("<u4")
    for i in (1,2,4):
        raw.tofile(sequence/f"velodyne/{i:06d}.bin")
        label.tofile(sequence/f"labels/{i:06d}.label")
    scope = json.loads((ROOT/"configs/v2_dataset_scope.json").read_bytes())
    scope.update(stage_4_trajectories={"99":[1,4]},sequences={"99":{"scans":[1,4]}})
    scope_path = tmp_path/"scope.json"
    scope_path.write_text(json.dumps(scope))
    split = tmp_path/"split.json"
    split.write_text(json.dumps({"sequences":{"99":{"dev":[1,2],"validation":[3,4]}}}))
    run = tmp_path/"output"
    options=dict(scope_path=scope_path,split_path=split,icp_path=ROOT/"configs/icp_kitti.yaml",
                 pipeline_path=ROOT/"configs/perception_kitti.yaml")
    assert not benchmark(tmp_path,run,**options)
    with (run/"comparison.csv").open() as f:
        summaries=[r for r in csv.DictReader(f) if r["sequence"]=="all"]
    assert len(summaries)==5 and all(r["evaluated_frames"]=="3" and r["input_issues"]=="1" for r in summaries)
    assert all(r["usable_links"]=="1" and r["input_gaps"]=="2" for r in summaries)
    assert float(summaries[0]["strict_paired_micro_iou_delta"])==0.
    with (run/"ground_per_frame.csv").open() as f:
        scores=list(csv.DictReader(f))
    assert len(scores)==3*5*3*2
    for row in scores:
        assert sum(int(row[k]) for k in ("tp","fp","fn","tn","ignored")) == int(row["rows"])
    with np.load(run/"trajectories.npz") as data:
        assert data["99_noise2cm_segments"].tolist()==[0,0,-1,1]
    with pytest.raises(FileExistsError):
        benchmark(tmp_path,run,**options)


def test_independent_control_replay_rejects_changed_counts(tmp_path):
    scope = {"99":[8,9]}
    (tmp_path/"run_meta.json").write_text(json.dumps({"scope":scope}))
    ids = np.arange(8,10)
    poses = np.tile(np.eye(4),(2,1,1))
    links = poses.copy()
    links[0] = np.nan
    arrays = {"links":links,"poses":poses,"segments":np.array([0,0])}
    np.savez(tmp_path/"stage4.npz",**{"99_ids":ids,**{"99_C_constant_velocity_"+k:v for k,v in arrays.items()}})
    np.savez(tmp_path/"trajectories.npz",**{"99_ids":ids,**{"99_clean_"+k:v for k,v in arrays.items()}})
    header = "sequence,frame,definition,method,condition,population,tp,fp,fn,tn,ignored\n"
    records = "".join(f"99,{i},{d},piecewise,clean,observed,4,2,1,5,0\n"
                      for i in ids for d in ("strict","expanded"))
    original = tmp_path/"ref.csv"
    original.write_text(header+records)
    observed = tmp_path/"ground_per_frame.csv"
    observed.write_text(header+records)
    a = verify(original,tmp_path/"stage4.npz",tmp_path,tmp_path/"pass.json")
    assert a["checked_ground_rows"]==4 and all(r["max_abs_difference"]==0 for r in a["trajectories"])
    observed.write_text(header+records.replace("4,2,1,5","3,3,1,5",1))
    with pytest.raises(ValueError,match="inconsistent"):
        verify(original,tmp_path/"stage4.npz",tmp_path,tmp_path/"invalid.json")
