"""Synthetic packaging and integrity checks; no sensors, annotations, GPU or network."""
import gzip
import io
import json
import csv
import tarfile

import pytest

from scripts import v5_assemble_evidence as evidence


def write(root, name, payload):
    path=root/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(payload if isinstance(payload,bytes) else evidence.json_bytes(payload))
    return path


def setup_stage0(root, monkeypatch):
    smoke,det,receipts=root/"stock",root/"proof",root/"receipts"
    prediction=b'{"results":{}}'
    checksum=evidence.digest(prediction)
    monkeypatch.setattr(evidence,"CANONICAL_PREDICTIONS_SHA",checksum)
    summaries={"summary.json":{"status":"completed","completed":100,"devkit_readback":{"sha256":checksum,"boxes":0}},
               "frames.jsonl":b"{}\n","smoke_predictions.json":prediction}
    signed={}
    for n in evidence.SMOKE:
        f=write(smoke,n,summaries.get(n,{}))
        signed[n]=evidence.digest(f.read_bytes())
        for a in ["det100_a","det100_b"]:
            write(det/a,n,f.read_bytes())
    write(det,"det100_repro/summary.json",dict(common_frames=100,all_compared_pass=True,reference_file_hashes=signed,
                                                candidate_file_hashes=signed))
    for name in ("frames.csv","input_hashes.csv","boxes.csv"):
        write(det/"det100_repro",name,b"header\n")
    write(det,"layer_deterministic_diff/summary.json",{"passed":True})
    write(det,"layer_deterministic_diff/differences.json",[])
    write(det,"det100_job.sh",b"echo synthetic\n")
    for name in ["v1.0-trainval_meta.csv",*(f"v1.0-trainval{i:02}_blobs.csv" for i in range(1,11))]:
        write(receipts,name,(f"relative_filename,bytes,sha256,status\nraw/{name}.bin,20,"+"a"*64+",WRITTEN\n").encode())
    src=root/"source"
    write(src,"v5_fullval_clean.py",b"# synthetic source\n")
    write(src,".env",b"DO NOT ARCHIVE")
    write(src,"arbitrary.pth",b"DO NOT ARCHIVE")
    return ["pack","--phase","stage0","--source",str(src),"--smoke",str(smoke),
            "--deterministic-root",str(det),"--receipts",str(receipts)]


def test_pack_verify_supplement_no_overwrite(tmp_path, monkeypatch):
    args=setup_stage0(tmp_path,monkeypatch)
    out=tmp_path/"first.tar.gz"
    evidence.main([*args,"--output",str(out)])
    archive,receipt=evidence.verify(out)
    assert receipt["sha256"]==evidence.digest(out.read_bytes()) and receipt["bytes"]<50_000_000
    assert not any(n.endswith((".env",".pth",".bin",".pcd",".npz")) for n in archive.files)
    assert len(json.loads(archive.files["data_receipts/summary.json"]))==11
    assert "clean_gate" not in json.loads(archive.files["package_status.json"])
    with pytest.raises(FileExistsError):
        evidence.main([*args,"--output",str(out)])
    log=write(tmp_path,"v5_test.log",b"synthetic 1 passed\n")
    second=tmp_path/"second.tar.gz"
    evidence.main(["supplement","--base",str(out),"--output",str(second),"--log",str(log)])
    updated,new=evidence.verify(second)
    assert new["sha256"] != receipt["sha256"]
    assert all(updated.files[n]==v for n,v in archive.files.items())
    assert ("supplements/"+receipt["sha256"]+".json") in updated.files
    assert receipt==evidence.verify(out)[1]


def test_negative_artifacts_and_resource_limit(tmp_path, monkeypatch):
    args=setup_stage0(tmp_path,monkeypatch)
    out=tmp_path/"failed.tar.gz"
    log=write(tmp_path,"env_check.log",b"authorization"+b": Bearer "+b"synthetic-fake-value")
    with pytest.raises(ValueError,match="credential"):
        evidence.main([*args,"--output",str(out),"--log",str(log)])
    monkeypatch.setattr(evidence,"LIMIT",200)
    with pytest.raises(ValueError,match="smaller"):
        evidence.main([*args,"--output",str(out)])
    assert not out.exists() and not list(tmp_path.glob(".v5-pack-*"))


def test_changed_determinism_file_blocks_pack(tmp_path, monkeypatch):
    args=setup_stage0(tmp_path,monkeypatch)
    write(tmp_path/"proof","det100_b/weight_audit.json",{"changed":True})
    with pytest.raises(ValueError,match="checksum"):
        evidence.main([*args,"--output",str(tmp_path/"wrong.tar.gz")])


@pytest.mark.parametrize("change",[None, "hash", "header", "unfrozen", "missing_summary", "skip", "saved",
                                   "bytes", "missing_sensor", "required", "duplicate_archive", "empty_meta"])
def test_empty_blob_needs_frozen_hash_zero_archive_and_reconciled_totals(tmp_path, monkeypatch, change):
    setup_stage0(tmp_path,monkeypatch)
    root=tmp_path/"receipts"
    name="v1.0-trainval07_blobs.csv"
    header=b"relative_filename,bytes,sha256,status\n"
    write(root,name,header)
    if change=="empty_meta":
        write(root,"v1.0-trainval_meta.csv",header)
    if change=="header":
        write(root,name,b"relative_filename,other,sha256,status\n")
    expected={f.name:evidence.digest(f.read_bytes()) for f in root.glob("*.csv")}
    def entry(key, saved):
        return dict(source=key.replace(".csv",".tgz"),saved=saved,bytes=20*saved,capacity_skips=0)
    blobs=[entry(key,int(key!=name)) for key in sorted(expected) if key.endswith("_blobs.csv")]
    blobs.reverse()  # producer order is irrelevant; only exact archive identity is used
    summary=dict(metadata=entry("v1.0-trainval_meta.csv",int(change!="empty_meta")),blobs=blobs,
                 required=9,raw_written=9,missing_in_archives=0,missing_from_disk=0,smoke_missing=0)
    z=next(r for r in blobs if r["source"]==name[:-4]+".tgz")
    if change=="skip": z["capacity_skips"]=1
    if change=="saved": z["saved"]=1
    if change=="bytes": z["bytes"]=20
    if change=="required": summary["required"]=10
    if change=="missing_sensor": summary["missing_from_disk"]=1
    if change=="duplicate_archive": blobs.append(dict(z))
    if change=="hash": expected[name]="0"*64
    if change=="unfrozen": expected=None
    if change!="missing_summary":
        write(root,"summary.json",summary)
    if change:
        with pytest.raises((OSError,ValueError)):
            evidence.materialization(root,expected)
    else:
        r=evidence.materialization(root,expected)[name]
        assert r["rows_by_status"]=={} and r["member_bytes_by_status"]=={}
        assert r["corroborated_archive"]==z["source"]
        assert r["materialization_summary_sha256"]==evidence.digest((root/"summary.json").read_bytes())


@pytest.mark.parametrize("name",["../private.txt","sample_annotation.json","source/00/flat/secrets.py",
                                 "report/raw.bin","log/cookie.log","log/fake.log"])
def test_imported_archive_rejects_raw_secret_or_unlisted_files(tmp_path,name):
    out=tmp_path/"bad.tar.gz"
    with tarfile.open(out,"w:gz") as tar:
        data=b"\0raw bytes" if name=="log/fake.log" else b"text"
        t=tarfile.TarInfo(name); t.size=len(data)
        tar.addfile(t,io.BytesIO(data))
    with pytest.raises(ValueError):
        evidence.verify(out)


def test_pack_checks_manifest_and_selected_clean_lineage(tmp_path):
    root=tmp_path/"clean"
    scene="scene-0001"
    lock="a"*64
    frame={"sample_token":"s1","boxes":0}
    source=write(root,"scenes/"+scene+"/frames.jsonl.gz",gzip.compress(
        b"".join(evidence.json_bytes(obj).replace(b"\n",b"")+b"\n" for obj in (
            {"scene":scene,"lock_sha256":lock},{"frame":frame,"predictions":[],"origin":"fresh_inference"}))))
    h=evidence.digest(source.read_bytes())
    write(root,"scenes/"+scene+"/receipt.json",{"sha256":h,"lock_sha256":lock})
    p=evidence.Package()
    evidence.selected_clean(p,root,{"scene_sha256":{scene:h},"lock_sha256":lock})
    assert json.loads(p.files["selected/clean_frames.json"])[0]["origin"]=="fresh_inference"
    with pytest.raises(ValueError,match="shard"):
        evidence.selected_clean(evidence.Package(),root,{"scene_sha256":{scene:"0"*64},"lock_sha256":lock})


def test_package_rejects_apparent_completed_scope_without_evidence(tmp_path, monkeypatch):
    args=setup_stage0(tmp_path,monkeypatch)
    args[2]="final"
    with pytest.raises(ValueError,match="admitted"):
        evidence.main([*args,"--output",str(tmp_path/"bad.tar.gz")])


def test_finalizing_local_handoff_requires_report_tests_figures_and_full_deployment():
    p=evidence.Package()
    state=dict(phase="full", full={"frames":6019}, deployment=dict.fromkeys(evidence.DEPLOY,"completed"),
               figures=dict.fromkeys(evidence.FIGURES,"rendered"),independent_review="pending",user_acceptance="pending")
    p.put("package_status.json",evidence.json_bytes(state))
    with pytest.raises(ValueError,match="project report"):
        evidence.finalize(p)
    p.put("report/v5_nuscenes_fullval_radar_benchmark.md",b"Synthetic fixture")
    p.put("log/v5_synthetic.log",b"synthetic 1 passed")
    evidence.finalize(p)
    assert json.loads(p.files["delivery_status.json"])["user_acceptance"]=="pending"


def test_pilot_scoring_pack_binds_arm_files_and_raw_sample_summaries(tmp_path):
    run,score=tmp_path/"pilot_run",tmp_path/"pilot_score"
    d=lambda p:evidence.digest(p.read_bytes())
    lock=d(write(run,"lock.json",{}))
    scene_hashes={}
    count=30
    for i in range(count):
        scene=f"scene-{i:04}"
        token=f"key-{i}"
        dst=run/"scenes"/scene
        data=gzip.compress(evidence.json_bytes({"sample_token":token}).replace(b"\n",b"")+b"\n")
        shard=d(write(dst,"frames.jsonl.gz",data))
        scene_hashes[scene]=d(write(dst,"receipt.json",dict(sample_tokens=[token],
                                    files={"frames.jsonl.gz":shard,"lineage/"+token+".npz":"f"*64})))
    arms=(*evidence.ARMS,"NN-1.5m")
    result=d(write(run,"summary.json",dict(status="completed",completed=count,total_scenes=count,scope="pilot",
                   failed_frames=0, unattempted=0,scene_sha256=scene_hashes,arms=arms,lock_sha256=lock)))
    slock=d(write(score,"score_lock.json",dict(paired_summary_sha256=result,paired_lock_sha256=lock,pilot_manifest_sha256="p")))
    h={}
    for arm in arms:
        dst=score/"arms"/arm
        files={name:d(write(dst,name,b"synthetic")) for name in evidence.ARM_FILES}
        h[arm]=d(write(dst,"receipt.json",dict(score_lock_sha256=slock,arm=arm,files=files)))
    tab={t:d(write(score,t,b"synthetic csv")) for t in evidence.TABLES}
    summary=d(write(score,"score_summary.json",dict(status="scored",scope="pilot",frames=count,scenes=count,
                   score_lock_sha256=slock,table_sha256=tab,arm_receipt_sha256=h)))
    write(score,"pilot_controls.json",dict(score_summary_sha256=summary,pilot_manifest_sha256="p"))
    p=evidence.Package()
    assert evidence.scores(p,"pilot",run,score,"p")["scenes"]==count
    assert len(json.loads(p.files["pilot_inference/selected_frame_summaries.json"]))==3
    write(score/"arms"/"Clean","official/metrics_summary.json",b"changed")
    with pytest.raises(ValueError,match="checksum"):
        evidence.scores(evidence.Package(),"pilot",run,score,"p")


@pytest.mark.parametrize("change",[None,"bad_moment","wrong_order","missing_row","wrong_export"])
def test_numerics_attached_to_original_receipt_with_replayed_aggregates(tmp_path,change):
    p=evidence.Package()
    pred,export=tmp_path/"predict",tmp_path/"export"
    tokens=["token1","token2"]
    roster={"scene-0001":tokens}
    heads=[f"head{h}_{k}" for h in range(6) for k in ("hm","center","center_z","dim","rot","vel")]
    protocol=write(export,"acceptance_protocol.json",{"numeric_preregistration":"not_registered"})
    eh=evidence.digest(protocol.read_bytes())
    export_rec=write(export,"receipt.json",dict(output_names=heads,output_shapes=[[2] for _ in heads],protocol_sha256=eh))
    p.take(export,"deployment/export",protocol.name,eh)
    signed=dict(frames=2,subset_sha256=evidence.digest(json.dumps(roster,separators=(",",":"),sort_keys=True).encode()),
                export_receipt_sha256=evidence.digest(export_rec.read_bytes()),protocol_sha256=eh,
                raw_head_differences={k:dict(elements=144,max_abs=1.,mean_abs=.5,cosine=1.)
                                      for k in ("trt_fp32","trt_fp16")})
    write(pred,"subset.json",roster)
    write(pred,"receipt.json",signed)
    p.take(pred,"deployment/predict","receipt.json")
    p.take(pred,"deployment/predict","subset.json")
    for k in ("trt_fp16","trt_fp32"):
        lines=[dict(sample_token=t,output=h,elements=2,max_abs=1.,sum_abs=1.,dot=1.,norm_a2=1.,norm_b2=1.)
               for t in tokens for h in heads]
        if k=="trt_fp16":
            if change=="bad_moment": lines[3]["sum_abs"]=1.3
            if change=="wrong_order": lines[0],lines[1]=lines[1],lines[0]
            if change=="missing_row": lines.pop()
        with (pred/(k+"_numerics.csv")).open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=lines[0]); writer.writeheader(); writer.writerows(lines)
    if change=="wrong_export":
        write(export,"receipt.json",{"stale":True})
    if change:
        with pytest.raises(ValueError):
            evidence.bind_numerical_csv(p,pred,signed,export)
    else:
        evidence.bind_numerical_csv(p,pred,signed,export)
        binding=json.loads(p.files["deployment/predict/numerical_csv_binding.json"])
        assert binding["predict_receipt_sha256"]==evidence.digest((pred/"receipt.json").read_bytes())
        for n,entry in binding["files"].items():
            assert entry["rows"]==72 and entry["sha256"]==evidence.digest((pred/n).read_bytes())
        assert evidence.valid_member("source/03/flat/v5_stage2_runner.sh")
        assert not evidence.valid_member("source/03/flat/remote_shell.sh")
