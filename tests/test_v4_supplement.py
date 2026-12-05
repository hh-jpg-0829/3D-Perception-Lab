"""Offline checks for supplemental geometry diagnostics and detection provenance packs."""
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
from PIL import Image


def test_anomaly_precision_is_undefined_when_no_rows_are_rejected(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from v4_anomaly_eval import confusion,rates
    truth=np.array([True,False,True,False])
    group=np.array([True,True,False,True])
    no_removals=confusion(np.zeros(4,dtype=bool),truth,group)
    assert rates(no_removals)==dict(precision=None,recall=0.0,genuine_false_removal_rate=0.0)
    two_removals=confusion(np.array([True,True,True,False]),truth,group)
    assert two_removals==dict(tp=1,fp=1,fn=0,tn=1)
    assert rates(two_removals)["precision"]==0.5


def test_new_point_close_to_already_covered_reference_is_separate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from v4_fill_diagnosis import summarize_support
    clean=np.array([[0,0,0,1],[.08,0,0,1],[4,0,0,1],[9,0,0,1]],np.float32)
    result=summarize_support(clean,clean[:1],np.array([1,2,3]),clean[[1,2]],0.2)
    assert result["already_supported"]==1
    assert result["near_new"]==2
    assert result["newly_supported"]==1
    assert result["still_missing"]==1


def test_all_supplemental_observations_and_treatments_rebuild_from_packed_rows(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import v4_detector_coverage as coverage
    from perception_lab.robustness.v4_pairs import corrupt_scan
    fake=ModuleType("pcdet.utils.calibration_kitti")
    fake.Calibration=lambda name: name
    monkeypatch.setitem(sys.modules,"pcdet.utils.calibration_kitti",fake)
    training=tmp_path/"input"
    monkeypatch.setattr(coverage,"TRAIN",training)
    for group in ("velodyne","calib","image_2"):
        (training/group).mkdir(parents=True)
    stem="000001"
    raw=np.random.default_rng(81).normal(size=(201,4)).astype(np.float32)
    raw.tofile(training/"velodyne"/(stem+".bin"))
    (training/"calib"/(stem+".txt")).write_text("test")
    Image.new("RGB",(10,6)).save(training/"image_2"/(stem+".png"))
    (tmp_path/"frames").mkdir()
    paths=coverage.paths_for_frame(training,stem)
    job={key+"_sha256":coverage.sha(path) for key,path in paths.items() if key!="label_2"}
    result=coverage.prepare(dict(frame=stem,**job),tmp_path,seed_base=80)
    assert len(result[-1])==12
    for condition,method,points,_,_ in result[-1]:
        obs=corrupt_scan(raw,condition,seed=81)
        with np.load(tmp_path/"frames"/stem/(condition+".npz")) as record:
            mask=np.unpackbits(record["observed_original_little"],bitorder="little",count=len(raw)).astype(bool)
            observed=np.concatenate((raw[mask],record["injected_xyzi"]))
            np.testing.assert_array_equal(observed,obs.points)
            keep=np.unpackbits(record[method+"_kept_little"],bitorder="little",count=len(observed)).astype(bool)
            rebuilt=np.concatenate((observed[keep],record[method+"_generated_xyzi"]))
            np.testing.assert_array_equal(rebuilt,points)
