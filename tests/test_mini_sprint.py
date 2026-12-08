"""Temporary, synthetic archives and point sets only."""
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mini_archive import prepare, extract_local, relative_name
from mini_recovery_eval import camera_uv
from run_wm_mm_mini import marked
from perception_lab.world_model.mini_geometry import Z_EDGES
from perception_lab.world_model.mini_recovery import (
    Candidates, dynamic_box_mask, geometry_score, history_candidates, posterior_rank,
)


def archive_files():
    meta = {k:[] for k in ("sample","sensor","calibrated_sensor","ego_pose","sample_annotation",
                          "instance","category","log","map","attribute","visibility")}
    meta["scene"] = [{"token":str(n)} for n in range(10)]
    meta["sample_data"] = [dict(token=k,filename=f"{k}/A.pcd.bin") for k in ("samples","sweeps")]
    return {**{f"v1.0-mini/{k}.json":json.dumps(v).encode() for k,v in meta.items()},
            "samples/A.pcd.bin":bytes(20),"sweeps/A.pcd.bin":bytes(40)}


def tgz(path, files):
    with tarfile.open(path,"w:gz") as pack:
        for name, payload in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            pack.addfile(member, io.BytesIO(payload))


def test_extract_verify_and_repair_partial_without_overwrite(tmp_path):
    data, archive = tmp_path/"data",tmp_path/"v1.0-mini.tgz"
    tgz(archive,archive_files())
    assert prepare(data,[archive])["scene_count"]==10
    (data/"sweeps/A.pcd.bin").unlink()
    assert prepare(data,[archive])["referenced_sensor_bytes"]==60
    (data/"samples/A.pcd.bin").write_bytes(b"different")
    with pytest.raises(FileExistsError):
        prepare(data,[archive])
    assert (data/"samples/A.pcd.bin").read_bytes()==b"different"


@pytest.mark.parametrize("bad",["../escape","Q:/" + "fixture","/absolute","samples/COM1","samples/file:stream","foo\\bar"])
def test_unsafe_archive_name(bad):
    with pytest.raises(ValueError):
        relative_name(bad)


def test_archive_missing_sweeps_blocks_publication(tmp_path):
    files=archive_files()
    del files["sweeps/A.pcd.bin"]
    tgz(tmp_path/"bad.tgz",files)
    with pytest.raises(FileNotFoundError):
        extract_local(tmp_path/"bad.tgz",tmp_path/"target")
    assert not (tmp_path/"target").exists()


def test_corrupt_local_copy_falls_back_to_second_archive(tmp_path):
    bad,good=tmp_path/"broken.tgz",tmp_path/"downloads_copy.tgz"
    bad.write_bytes(b"partial transfer")
    tgz(good,archive_files())
    receipt=prepare(tmp_path/"restored",[bad,good])
    assert receipt["archive"]==str(good.resolve())
    assert receipt["referenced_sensor_bytes"]==60


def test_scores_free_evidence_and_empty_cases():
    z=(Z_EDGES[1]+Z_EDGES[2])/2
    a=np.array([[5.,0.,z],[6.,0.,z]])
    b=np.array([[5.,0.,z],[8.,0.,z]])
    free=np.zeros((160,160,3),bool)
    free[24,80,1]=True
    m=geometry_score(a,b,free,.30)
    assert m["precision"]==m["recall"]==m["fscore"]==.5
    assert m["chamfer_m"]==.75 and m["free_rate"]==.5
    assert geometry_score(a[:0],b,free,.25)["fscore"]==0
    assert geometry_score(a[:0],b[:0],free,.25)["fscore"] is None
    assert geometry_score(a[:0],b,free,.25)["chamfer_m"] is None


def test_velocity_warp_tracks_source_and_boxes():
    class Data:
        def raw_lidar(self, scene, j, anchor):
            return np.array([[5.,0.,0.,1.],[5.,-6.,0.,1.]])
        def raw_radar(self, scene, j, anchor):
            return np.array([[5.,0.,0.,1.,2.,0.]])
        def timestamp(self, scene, j):
            return j*50_000
    config=dict(radar_association_m=1.5,history_voxel_m=.02,dynamic_speed_mps=.5)
    p=history_candidates(Data(),"fixture",6,config)
    assert p.warped.all() and np.allclose(p.xyz[:,0],[5.2,5.4,5.6])
    assert p.source.tolist()==[[4,0],[2,0],[0,0]]
    s=history_candidates(Data(),"fixture",6,config,velocity_mode="zero")
    assert s.xyz.shape==(1,3) and not s.warped.any()
    boxes=[dict(center=np.array([5.,0.,0.]), rotation=np.eye(3), size=[1.,1.,2.], speed=1.0)]
    assert dynamic_box_mask(p.xyz,boxes,.5).tolist()==[True,True,False]
    boxes[0]["speed"]=.5
    assert not dynamic_box_mask(p.xyz,boxes,.5).any()


def test_selective_conflict_ranking_and_projection():
    z=(Z_EDGES[1]+Z_EDGES[2])/2
    p=Candidates(np.array([[1.,0.,z],[2.,0.,z]]),np.array([[0,2],[0,3]]),np.array([False,True]))
    prob={n:np.ones((160,160),dtype=np.float32)*.5 for n in
          ("posterior_occ","posterior_uncertainty","posterior_dynamic")}
    free=np.zeros((160,160,3),bool)
    free[4,80,1]=True
    order,_,blocked=posterior_rank(p,prob,free)
    assert order.tolist()==[1] and blocked.tolist()==[True,False]
    uv,valid=camera_uv(np.array([[0.,0.,2.],[0.,0.,-1.]]),np.eye(4),
                       np.array([[2,0,200],[0,2,112],[0,0,1]]))
    assert np.allclose(uv[0],[200,112]) and valid.tolist()==[True,False]


def test_results_publication_only_inside_declared_markers():
    template="prior\n<!-- WM_MINI_RESULTS_BEGIN -->pending<!-- WM_MINI_RESULTS_END -->\nhistory"
    revised=marked(template,"new result")
    assert revised.startswith("prior") and revised.endswith("history") and "pending" not in revised
    with pytest.raises(ValueError):
        marked("no publication region","replace")
