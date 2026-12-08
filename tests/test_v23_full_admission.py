"""Offline Full admission checks. Synthetic receipts and scene rosters never leave tmp_path."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v23_full_admission as adm


def write(path,obj):
    path.write_text(json.dumps(obj),encoding="utf8")


def make_panel(order,low):
    res={}
    for part,ids in order.items():
        rows=[dict(scene=s,token=t,free=.125 if low and i==0 else .25) for i,(s,t) in enumerate(ids)]
        total=len(rows)*25600
        f=sum(round(row["free"]*25600) for row in rows)
        res[part]=dict(first_frames=rows,rules={"any_lower_two":{"all":dict(total=total,occupied=100,
                              free=f,unknown=total-f-100)}})
    return res


def control_rows():
    out={}
    for h in (0,2,6,10):
        for mode,counts in (("all_occupied",(10,90,0)),("all_empty",(0,0,10)),("persistence",(5,20,5))):
            tp,fp,fn=counts
            for k,(t,p,n) in (("occ",(tp,fp,fn)),("free",(90-fp,fn,fp))):
                out[f"{mode}/{h}/{k}"]=dict(tp=t,fp=p,fn=n,iou=t/(t+p+n))
    return out


@pytest.fixture
def specimen(tmp_path,monkeypatch):
    base=tmp_path
    split={p:[f"{p}-scene-{i}" for i in range(n)] for p,n in (("train",630),("dev",70),("val",150))}
    write(base/"split.json",split)
    design={p:split[p][1:21] for p in adm.PARTS}
    dpath=base/"design.json"
    write(dpath,dict(split_file_sha256=adm.sha(base/"split.json"),scenes=design))
    monkeypatch.setattr(adm,"DESIGN",dpath)
    primary={p:[(split[p][0],f"{p}/first/{i}") for i in range(20)] for p in adm.PARTS}
    extra={p:[(s,f"{p}/replica/{i}") for i,s in enumerate(design[p])] for p in adm.PARTS}
    rows=[dict(split=p,scene=s,anchor=t) for p in adm.PARTS for s,t in primary[p]+extra[p]]
    (base/"inputs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    for k in ("sensors.jsonl","targets.jsonl","physical_aliases.json"):
        write(base/k,[])
    counts={c:3 for c in adm.CHANNELS}
    sizes={c:300 for c in adm.CHANNELS}
    artifacts={k:dict(bytes=(base/k).stat().st_size,sha256=adm.sha(base/k)) for k in (*adm.MEMBERS[:-1],"physical_aliases.json")}
    write(base/"audit.json",dict(payload_size_verified=True,dataset="v1.0-trainval",unique_by_channel=counts,
          selected_payload_bytes=sizes,windows_by_split={"dev":{"windows":20}},artifacts=artifacts))
    manifest={k:adm.sha(base/k) for k in adm.MEMBERS}
    kernel=base/"trace.synthetic"
    kernel.write_bytes(b"synthetic")
    ksha=adm.sha(kernel)
    identity=dict(anchors={p:dict(extra[p]) for p in adm.PARTS},inputs_sha256=manifest["inputs.jsonl"],
                  design_sha256=adm.sha(dpath))
    paths={s:base/(s+".json") for s in adm.EVIDENCE}
    write(paths["frozen"],identity)
    new=make_panel(extra,False)
    old=make_panel(primary,True)
    write(paths["raw_gate"],dict(passed=False,dataset_version="v1.0-trainval",sources_sha256=adm.source_hashes(),
          files_sha256=manifest,manifest_sha256=manifest["inputs.jsonl"],kernel_sha256=ksha,
          thresholds={"clean_current_free_open_interval":[.15,.75],"constant_known_occ_iou_max_exclusive":.90},
          shadow={key:True for key in adm.SHADOW},development_controls=control_rows(),by_split=old,control_windows=20))
    write(paths["replication"],dict(identity=identity,samples=new))
    write(paths["reference"],[dict(split=p,index=0,scene=primary[p][0][0],token=primary[p][0][1],rays=10,
               different_3d_voxels=0,different_free_A_cells=0,different_free_B_cells=0) for p in adm.PARTS])
    write(paths["replay"],dict(panels=dict(primary=old,replication=new),sources_sha256=adm.source_hashes(),
          kernel_sha256=ksha,physical_counts=counts,physical_bytes=sizes,dataset_root=str(base)))
    policy=adm.load(adm.POLICY)
    policy.update(native_reference_sha256=adm.sha(paths["reference"]),replication_anchors_sha256=adm.sha(paths["frozen"]),
                  replication_design_sha256=adm.sha(dpath))
    ppath=base/"synthetic-policy.json"
    write(ppath,policy)
    monkeypatch.setattr(adm,"POLICY",ppath)
    return base,kernel,paths


def test_valid_secondary_gate_requires_bound_evidence(specimen):
    base,kernel,paths=specimen
    result=adm.validate(base,kernel,paths)
    assert result["legacy_passed"] is False and result["panels"]["primary"]["dev"]["at_or_below_legacy_lower"]==1
    result["evidence_paths"]={k:p.name for k,p in paths.items()}
    receipt=base/"secondary.json"
    adm.write_new(receipt,result)
    admission=adm.read_admission(base,receipt,kernel=kernel,data_root=base)
    assert admission["inputs.jsonl"]==adm.sha(base/"inputs.jsonl")
    with pytest.raises(FileExistsError):
        adm.write_new(receipt,{})
    with pytest.raises(ValueError,match="location changed"):
        adm.read_admission(base,receipt,kernel=kernel,data_root=base/"elsewhere")
    write(paths["raw_gate"],dict(passed=True))
    with pytest.raises(ValueError,match="secondary admission"):
        adm.read_admission(base,paths["raw_gate"],kernel=kernel,data_root=base)


@pytest.mark.parametrize("mutation",["shadow","constant","native","replica_identity","different_replay",
                                    "unexplained_verdict","source_changed","kernel_changed","partial_audit"])
def test_ineligible_evidence_rejected(specimen,mutation):
    base,kernel,paths=specimen
    doc=adm.load(paths["raw_gate"])
    if mutation=="shadow":
        del doc["shadow"]["behind_car_unknown"]
    elif mutation=="constant":
        doc["development_controls"]["all_occupied/2/occ"]["iou"]=1.
    elif mutation=="native":
        raw=adm.load(paths["reference"])
        raw[1]["different_free_A_cells"]=1
        write(paths["reference"],raw)
    elif mutation=="replica_identity":
        raw=adm.load(paths["replication"])
        raw["identity"]["anchors"]["train"].clear()
        write(paths["replication"],raw)
    elif mutation=="different_replay":
        raw=adm.load(paths["replay"])
        raw["panels"]["primary"]["dev"]["first_frames"][0]["free"]+=.02
        write(paths["replay"],raw)
    elif mutation=="unexplained_verdict":
        doc["passed"]=True
    elif mutation=="source_changed":
        doc["sources_sha256"].clear()
    elif mutation=="kernel_changed":
        kernel.write_bytes(b"changed")
    elif mutation=="partial_audit":
        raw=adm.load(base/"audit.json")
        raw["payload_size_verified"]=False
        write(base/"audit.json",raw)
    write(paths["raw_gate"],doc)
    with pytest.raises(ValueError):
        adm.validate(base,kernel,paths)


@pytest.mark.parametrize("change",["zero","low_mean","upper","reorder","duplicate","native_diff"])
def test_numeric_and_frame_rules(specimen,change):
    _,_,paths=specimen
    samples=adm.load(paths["raw_gate"])["by_split"]
    order={p:[(r["scene"],r["token"]) for r in samples[p]["first_frames"]] for p in adm.PARTS}
    frames=samples["dev"]["first_frames"]
    if change=="native_diff":
        ref=adm.load(paths["reference"])
        ref[0]["different_3d_voxels"]=1
        with pytest.raises(ValueError,match="differ"):
            adm.check_reference(ref,samples)
        return
    if change=="zero":
        frames[-1]["free"]=0.
    if change=="upper":
        frames[-1]["free"]=.75
    if change=="low_mean":
        for r in frames:
            r["free"]=.125
        counts=samples["dev"]["rules"]["any_lower_two"]["all"]
        counts.update(free=64000,unknown=512000-64000-counts["occupied"])
    if change=="reorder":
        frames.reverse()
    if change=="duplicate":
        frames[-1]=frames[-2]
    with pytest.raises(ValueError):
        adm.check_panel(samples,order,original=True)
