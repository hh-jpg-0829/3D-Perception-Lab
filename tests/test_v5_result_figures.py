"""Synthetic figure fixtures only, written under pytest's temporary directory."""
import csv
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v5_result_figures as vf


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj),encoding="utf-8")


def csv_file(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,records[0].keys())
        w.writeheader()
        w.writerows(records)


def test_ranked_examples_can_all_be_negative_and_exclude_undefined():
    records=[dict(arm=vf.MAIN[3],reference=vf.MAIN[2],scene=str(i),dynamic_gt=3,mean_ap_delta_pp=i-15)
             for i in range(11)]
    records.append(dict(arm=vf.MAIN[3],reference=vf.MAIN[2],scene="missing",dynamic_gt=0,mean_ap_delta_pp=""))
    assert vf.scene_quantiles(records,{r["scene"] for r in records})==[(-14.,"1"),(-10.,"5"),(-6.,"9")]
    assert vf.typical_frame([(10,"t0",-3),(20,"t1",-1),(60,"t2",-1),(100,"t3",4)],55)=="t2"
    with pytest.raises(ValueError,match="three"):
        vf.scene_quantiles(records,{"0","1"})


def test_true_box_uses_length_forward_width_lateral_and_ego_translation():
    pytest.importorskip("nuscenes")
    box=SimpleNamespace(translation=[20.,5.,2.],size=[2.,4.,2.],rotation=[1.,0.,0.,0.])
    ego=np.eye(4)
    ego[:2,3]=[-10.,-5.]
    poly=vf.footprint(box,ego)
    np.testing.assert_allclose(poly.min(axis=0),[8.,-1.])
    np.testing.assert_allclose(poly.max(axis=0),[12.,1.])


def test_incomplete_deployment_produces_status_without_png(tmp_path):
    pytest.importorskip("matplotlib")
    output=tmp_path/"figure"
    assert vf.main(["deployment","--output",str(output)])==2
    receipt=json.loads((output/"figure_status.json").read_bytes())
    assert receipt["status"]=="missing_evidence" and not list(output.glob("*.png"))


def test_deployment_reads_real_csv_rows_and_rejects_mismatched_latency(tmp_path):
    pytest.importorskip("matplotlib")
    dirs=[tmp_path/b for b in vf.BACKENDS]
    accuracy=tmp_path/"score"
    sources=dict(subset_sha256="synthetic",paired_sha256="synthetic-pair",onnx_sha256="synthetic-onnx",
                 paired_scores_sha256="scores",paired_score_lock_sha256="lock",evaluation_data_sha256="eval",gpu="synthetic",sm="test")
    scores={b:dict(mAP=.4 if b!="trt_fp16" else .402,NDS=.5) for b in vf.BACKENDS}
    dump(accuracy/"receipt.json",dict(command="score",status="completed",frames=500,scenes=12,
         scores_fraction=scores,numeric_preregistration="registered",numerical_assessment={"trt_fp16":{
             "measurement_status":"measured","threshold_status":"outside_threshold","status":"outside_threshold"}},
         fp16_map_equivalence=dict(measurement_status="measured",status="outside_threshold",tolerance_pp=.2,
                                   signed_delta_pp=.2,absolute_delta_pp=.2),**sources))
    for j,(b,d) in enumerate(zip(vf.BACKENDS,dirs)):
        samples=[dict(index=i,wall_ms=20+j,sample_token=str(i)) for i in range(20,220)]
        stat=dict(wall=dict(p50=20+j,p95=20+j))
        dump(d/"receipt.json",dict(command="benchmark",status="completed",warmup=20,measured=200,
                                   backend=b,end_to_end=stat,dense=stat,**sources))
        for name in ("end_to_end","dense"):
            csv_file(d/(name+"_timing.csv"),samples)
        dump(accuracy/b/"metrics_summary.json",dict(mean_ap=scores[b]["mAP"],nd_score=.5))
    cmd=["deployment","--accuracy",str(accuracy),"--timing",*(str(d) for d in dirs)]
    assert vf.main([*cmd,"--output",str(tmp_path/"good")])==0
    r=json.loads((tmp_path/"good"/"figure_status.json").read_bytes())
    assert r["sha256"]==vf.sha(tmp_path/"good"/vf.FILES["deployment"]) and len(r["sources_sha256"])==13
    assert "OUTSIDE LIMIT" in r["caption"] and "|Δ| = 0.2 pp" in r["caption"]
    assert json.loads((tmp_path/"good"/"figure_data.json").read_bytes())["fp16_checks"]["map_equivalence"]["signed_delta_pp"]==.2
    p=dirs[0]/"receipt.json"
    obj=json.loads(p.read_bytes())
    obj["dense"]["wall"]["p95"]=50.
    dump(p,obj)
    with pytest.raises(ValueError,match="raw CSV"):
        vf.main([*cmd,"--output",str(tmp_path/"bad")])


def test_fp16_raw_measurement_without_threshold_and_negative_map_change():
    receipt=dict(numeric_preregistration="not_registered",numerical_assessment={"trt_fp16":{
         "status":"measured","measurement_status":"measured","threshold_status":"not_assessed"}},
         fp16_map_equivalence=dict(status="within_threshold",measurement_status="measured",tolerance_pp=.2,
                                   signed_delta_pp=-.1,absolute_delta_pp=.1),
         scores_fraction={"pytorch_fp32":{"mAP":.5},"trt_fp16":{"mAP":.499}})
    detail=vf.fp16_checks(receipt)
    assert "NOT ASSESSED" in detail["numerics_label"] and "WITHIN LIMIT" in detail["map_label"]
    assert "NOT ASSESSED" in vf.fp16_checks({})["map_label"]
    receipt["fp16_map_equivalence"]["signed_delta_pp"]=.1
    with pytest.raises(ValueError,match="signed measured change"):
        vf.fp16_checks(receipt)


def test_formal_summary_plot_checks_receipts_and_distinguishes_no_gt(tmp_path):
    pytest.importorskip("matplotlib")
    score=tmp_path/"formal_fixture"
    root_lock=score/"score_lock.json"
    dump(root_lock,dict(scope="full"))
    arm_receipts={}
    rows=[]
    for b in vf.MAIN:
        rows.append(dict(scope="full",arm=b,frames=6019,scenes=150,map=.5,nds=.6,dynamic_mean_ap=.22,
                         dynamic_recall_mean_threshold=.55,dynamic_ate_at_2m=.7,dynamic_gt=3))
        counts=score/"arms"/b/"sector"/"class_thresholds.csv"
        csv_file(counts,[dict(scene="ALL",stratum="dynamic",threshold_m=2,matched=2,gt=3)])
        r=counts.parents[1]/"receipt.json"
        export=counts.parents[1]/"export_receipt.json"
        dump(export,dict(status="passed",sample_tokens=6019,boxes=321))
        dump(r,dict(score_lock_sha256=vf.sha(root_lock),arm=b,files={"sector/class_thresholds.csv":vf.sha(counts),
                                                                    "export_receipt.json":vf.sha(export)}))
        arm_receipts[b]=vf.sha(r)
    table=score/"paired_results.csv"
    csv_file(table,rows)
    contrasts=score/"scene_comparisons.csv"
    csv_file(contrasts,[dict(arm=vf.MAIN[3],reference=r,scene=str(i),mean_ap_delta_pp="" if i<2 else i/20-4)
                        for i in range(150) for r in (vf.MAIN[2],vf.MAIN[4])])
    dump(score/"score_summary.json",dict(status="scored",scope="full",frames=6019,scenes=150,
         score_lock_sha256=vf.sha(root_lock),arm_receipt_sha256=arm_receipts,
         table_sha256={p.name:vf.sha(p) for p in (table,contrasts)}))
    output=tmp_path/"output"
    assert vf.main(["main","--scores",str(score),"--output",str(output)])==0
    data=json.loads((output/"figure_data.json").read_bytes())
    assert data["per_scene_support"][vf.MAIN[2]]==dict(supported_scenes=148,missing_scenes=2)
    table.write_bytes(table.read_bytes()+b"\n")
    with pytest.raises(ValueError,match="Modified evidence"):
        vf.main(["main","--scores",str(score),"--output",str(tmp_path/"changed")])


def test_three_case_overlay_streams_boxes_and_preserves_empty_detection(tmp_path,monkeypatch):
    pytest.importorskip("matplotlib")
    nusc=pytest.importorskip("nuscenes")
    from nuscenes.eval.common import loaders
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.detection.data_classes import DetectionBox
    from scripts import v5_score_sector as sector

    data=tmp_path/"data"
    key_list=["sample","scene","sample_data","ego_pose","calibrated_sensor","sample_annotation",
              "category","attribute","instance","sensor"]
    for k in key_list:
        dump(data/"v1.0-trainval"/(k+".json"),[])
    groups={f"scene-{i:04}":f"token-{i}" for i in range(3)}
    identity=dict(translation=[0,0,0],rotation=[1,0,0,0])
    def get(self,table,t):
        if table=="sample":
            return dict(timestamp=1_000_000,data={"LIDAR_TOP":t})
        if table=="sample_data":
            return dict(ego_pose_token="pose",calibrated_sensor_token="cal",filename=t+".bin")
        return identity
    monkeypatch.setattr(nusc,"NuScenes",type("Synthetic",(),{"__init__":lambda self,**kwargs:None,"get":get}))
    def boxes(t):
        return dict(sample_token=t,translation=[10.,0.,0.],size=[2.,4.,2.],rotation=[1.,0.,0.,0.],
                    velocity=[2.,0.],detection_name="car",detection_score=.5,attribute_name="vehicle.moving")
    monkeypatch.setattr(loaders,"load_gt_of_sample_tokens",
                        lambda _,tokens,cls:EvalBoxes.deserialize({t:[boxes(t)] for t in tokens},DetectionBox))
    monkeypatch.setattr(loaders,"add_center_dist",lambda _,boxes:boxes)
    monkeypatch.setattr(loaders,"filter_eval_boxes",lambda _,boxes,ranges,verbose:boxes)
    run,score=tmp_path/"run",tmp_path/"score"
    sl=score/"score_lock.json"
    dumplock=run/"lock.json"
    dump(dumplock,dict(sensor_table_sha256={k:vf.sha(data/"v1.0-trainval"/(k+".json")) for k in key_list}))
    shard_digests={}
    for name,t in groups.items():
        np.array([[10.,0.,0.,1.,0.]],dtype="<f4").tofile(data/(t+".bin"))
        p=run/"scenes"/name
        p.mkdir(parents=True)
        files={}
        for a in vf.CASE_ARMS:
            fp=p/(a+".jsonl.gz")
            with gzip.open(fp,"wt") as f:
                f.write(json.dumps(dict(sample_token=t,predictions=[] if a==vf.MAIN[3] else [boxes(t)]))+"\n")
            files[fp.name]=vf.sha(fp)
        dump(p/"receipt.json",dict(sample_tokens=[t],files=files))
        shard_digests[name]=vf.sha(p/"receipt.json")
    dump(run/"summary.json",dict(scope="full",completed=6019,clean_prediction_origin="fresh_deterministic",
                                 lock_sha256=vf.sha(dumplock),scene_sha256=shard_digests))
    dump(sl,dict(paired_summary_sha256=vf.sha(run/"summary.json"),paired_lock_sha256=vf.sha(dumplock),
                 source_sha256={"v5_score_sector.py":vf.sha(sector.__file__)}))
    arms={}
    for a in vf.MAIN:
        p=score/"arms"/a
        files={}
        if a==vf.MAIN[2]:
            counts=p/"sector"/"class_thresholds.csv"
            csv_file(counts,[dict(scene=n,stratum="dynamic",detection_name="car",threshold_m=2,gt=1) for n in groups])
            files["sector/class_thresholds.csv"]=vf.sha(counts)
        if a in (vf.MAIN[2],vf.MAIN[3]):
            path=p/"sector"/"matches.csv.gz"
            path.parent.mkdir(parents=True,exist_ok=True)
            with gzip.open(path,"wt",newline="") as f:
                writer=csv.DictWriter(f,["sample_token","threshold_m","class","gt_motion"])
                writer.writeheader()
                if a==vf.MAIN[2]:
                    writer.writerows({"sample_token":t,"threshold_m":2,"class":"car","gt_motion":"dynamic"}
                                     for t in groups.values())
            files["sector/matches.csv.gz"]=vf.sha(path)
        dump(p/"receipt.json",dict(arm=a,score_lock_sha256=vf.sha(sl),files=files))
        arms[a]=vf.sha(p/"receipt.json")
    tab=score/"scene_comparisons.csv"
    csv_file(tab,[dict(arm=vf.MAIN[3],reference=vf.MAIN[2],scene=n,dynamic_gt=1,mean_ap_delta_pp=-i)
                  for i,n in enumerate(groups)])
    dump(score/"score_summary.json",dict(scope="full",status="scored",frames=6019,scenes=150,
         arm_receipt_sha256=arms,score_lock_sha256=vf.sha(sl),table_sha256={tab.name:vf.sha(tab)}))
    out=tmp_path/"cases"
    assert vf.main(["cases","--run",str(run),"--scores",str(score),"--dataroot",str(data),"--output",str(out)])==0
    cases=json.loads((out/"figure_data.json").read_bytes())["cases"]
    assert len(cases)==3 and all(c["arms"][vf.MAIN[2]]["dynamic_tp_2m"]==1 and
                                 c["arms"][vf.MAIN[3]]["dynamic_tp_2m"]==0 for c in cases)
