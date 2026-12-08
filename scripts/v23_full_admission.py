"""Verify Full supervision, retain the original gate, and issue a separate admission receipt."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gate_v23_full import audit_split
from v23_full_observability_panel import freeze_anchors
from perception_lab.world_model.full_gate_identity import source_hashes
from perception_lab.world_model.full_training_data import FullDataset, read_rows
from perception_lab.world_model.mini_geometry import GRID


POLICY = ROOT / "configs/v23_full_supervision_admission.json"
DESIGN = ROOT / "configs/v23_full_observability_replication.json"
MEMBERS = ("inputs.jsonl", "targets.jsonl", "sensors.jsonl", "split.json", "audit.json")
PARTS = ("train","dev")
CHANNELS = ("LIDAR_TOP","CAM_FRONT","RADAR_FRONT")
SHADOW = {"self_and_road_not_obstacles","road_ray_provides_clearance","car_hit","car_front_visible",
          "behind_car_unknown","no_3d_traversal_behind_car"}
EVIDENCE = ("raw_gate","frozen","replication","reference","replay")
SCHEMA = "v23-full/supervision-admission-v1"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def source_identity():
    files = (Path(__file__),Path(__file__).with_name("v23_full_observability_panel.py"),
             Path(__file__).with_name("v23_full_low_free_diagnosis.py"))
    return {path.name:sha(path) for path in files}


def write_new(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(dir=path.parent,suffix=".part",delete=False) as fp:
        temp=Path(fp.name)
    try:
        with temp.open("w",encoding="utf8",newline="\n") as out:
            json.dump(data,out,indent=2,allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        # Windows rename fails when the destination exists, including on exFAT.
        # POSIX rename would overwrite it, so publish with an exclusive hard link there.
        if os.name == "nt":
            os.rename(temp, path)
        else:
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def check_controls(controls):
    names=("all_occupied","all_empty","persistence")
    require(set(controls)=={f"{m}/{h}/{v}" for m in names for h in (0,2,6,10) for v in ("occ","free")},
            "Incomplete or unexpected control domains")
    for h in (0,2,6,10):
        positive={}
        for m in names:
            for v in ("occ","free"):
                row=controls[f"{m}/{h}/{v}"]
                tp,fp,fn=[row[k] for k in ("tp","fp","fn")]
                require(all(type(x) is int and x>=0 for x in (tp,fp,fn)), "Invalid control confusion counts")
                require(tp+fp+fn>0 and math.isclose(row["iou"],tp/(tp+fp+fn),abs_tol=1e-12),
                        "Invalid control IoU or denominator")
                positive.setdefault(v,tp+fn)
                require(positive[v]==tp+fn and positive[v]>0, "Control methods use different evidence")
        for m in names:
            occ,free=(controls[f"{m}/{h}/{v}"] for v in ("occ","free"))
            require(occ["fp"]==free["fn"] and free["fp"]==occ["fn"], "Known binary domains disagree")
        all_occ=controls[f"all_occupied/{h}/occ"]
        all_free=controls[f"all_empty/{h}/free"]
        never_free=controls[f"all_occupied/{h}/free"]
        never_occ=controls[f"all_empty/{h}/occ"]
        require(all_occ["fn"]==0 and all_free["fn"]==0 and all_occ["iou"]<.90
                and never_free["tp"]==never_free["fp"]==never_occ["tp"]==never_occ["fp"]==0,
                "Constant all-occupied control or all-empty semantics failed")


def check_panel(samples, order, *, original):
    require(set(samples)==set(PARTS), "Missing panel partition")
    result={}
    for part in PARTS:
        panel=samples[part]
        rows=panel["first_frames"]
        ids=[(r["scene"],r["token"]) for r in rows]
        require(len(rows)==20 and len(set(ids))==20 and ids==order[part], "Reordered, omitted or non-frozen anchor")
        if not original:
            require(len({scene for scene,_ in ids})==20, "Independent panel must contain 20 separate scenes")
        values=[r["free"] for r in rows]
        require(all(type(x) in (float,int) and math.isfinite(x) and 0<x<=1 for x in values),
                "Zero/nonfinite or out-of-range per-frame Free")
        if original:
            require(all(x<.75 for x in values), "Original gate had an upper-bound failure")
        counts=panel["rules"]["any_lower_two"]["all"]
        cells=int(np.prod(GRID.shape))
        require(counts["total"]==20*cells and 0<counts["free"]<=counts["total"],"Wrong panel support")
        require(all(type(counts[k]) is int and counts[k]>=0 for k in ("occupied","free","unknown"))
                and sum(counts[k] for k in ("occupied","free","unknown"))==counts["total"],"Invalid panel counts")
        free_cells=[round(v*cells) for v in values]
        require(all(math.isclose(v,n/cells,abs_tol=4e-8,rel_tol=0) for v,n in zip(values,free_cells))
                and counts["free"]==sum(free_cells), "Per-frame and pooled Free counts disagree")
        avg=sum(free_cells)/(20*cells)
        require(.15<avg<.75,"Partition mean Free outside approved open interval")
        result[part]={"windows":20,"scenes":len({scene for scene,_ in ids}),"mean_free":avg,
                      "min_free":min(free_cells)/cells,"max_free":max(free_cells)/cells,
                      "at_or_below_legacy_lower":sum(x<=.15 for x in values)}
    return result


def check_reference(reference, primary):
    require(len(reference)==2 and {r["split"] for r in reference}==set(PARTS), "Expected two independent native/Python comparisons")
    for row in reference:
        index=row["index"]
        require(type(index) is int and 0<=index<20, "Invalid reference frame index")
        frame=primary[row["split"]]["first_frames"][index]
        require((row["scene"],row["token"])==(frame["scene"],frame["token"]) and frame["free"]<=.15
                and type(row["rays"]) is int and row["rays"]>0,"Reference is not the diagnosed low-Free frame")
        require(all(type(row[k]) is int and row[k]==0 for k in
                    ("different_3d_voxels","different_free_A_cells","different_free_B_cells")),
                "Native and reference evidence differ")


def manifest_context(manifest, frozen, policy):
    hashes={name:sha(manifest/name) for name in MEMBERS}
    audit=load(manifest/"audit.json")
    require(audit["dataset"]=="v1.0-trainval" and audit["payload_size_verified"] is True,
            "Full physical-payload audit is required")
    require(all(audit["unique_by_channel"][c]>0 and audit["selected_payload_bytes"][c]>0 for c in CHANNELS),
            "Physical channel totals are missing")
    for name in (*MEMBERS[:-1],"physical_aliases.json"):
        item=audit["artifacts"][name]
        path=manifest/name
        require(path.stat().st_size==item["bytes"] and (hashes.get(name) or sha(path))==item["sha256"],
                "Audited manifest artifact changed: "+name)
    require(sha(DESIGN)==policy["replication_design_sha256"] and sha(frozen)==policy["replication_anchors_sha256"],
            "Approved design or preregistered anchors changed")
    design=load(DESIGN)
    split=load(manifest/"split.json")
    require(hashes["split.json"]==design["split_file_sha256"] and
            [len(split[k]) for k in ("train","dev","val")]==[630,70,150] and
            len(set().union(*(set(v) for v in split.values())))==850,"Unexpected Full scene split")
    primary={part:[] for part in PARTS}
    def rows():
        for row in read_rows(manifest/"inputs.jsonl"):
            part=row["split"]
            if part in PARTS and len(primary[part])<20:
                primary[part].append((row["scene"],row["anchor"]))
            yield row
    anchors=freeze_anchors(design,rows())
    identity=dict(design_sha256=sha(DESIGN),inputs_sha256=hashes["inputs.jsonl"],anchors=anchors)
    require(load(frozen)==identity,"Frozen anchors do not match the final input manifest")
    replication={}
    for part in PARTS:
        replication[part]=list(anchors[part].items())
        scenes={scene for scene,_ in replication[part]}
        require(len(scenes)==20 and scenes<=set(split[part]) and scenes.isdisjoint({r[0] for r in primary[part]}),
                "Replication and primary scenes overlap")
    return hashes,audit,identity,primary,replication


def physical_replay(root,manifest,kernel,audit,primary,replication):
    """Repeat every declared file size and the raw measurements for both panels."""
    for name,data in audit["metadata_tables"].items():
        path=root/"v1.0-trainval"/(name+".json")
        require(path.stat().st_size==data["bytes"] and sha(path)==data["sha256"],"Official metadata changed: "+name)
    paths=set()
    sizes,counts=Counter(),Counter()
    for row in read_rows(manifest/"sensors.jsonl"):
        rel=PurePosixPath(row["filename"])
        c=row["channel"]
        require(c in CHANNELS and len(rel.parts)>=3 and rel.parts[0] in ("samples","sweeps") and
                rel.parts[1]==c and ".." not in rel.parts and "\\" not in row["filename"],"Invalid physical sensor path")
        if row["filename"] in paths:
            continue
        paths.add(row["filename"])
        size=(root/rel).stat().st_size
        require(size>0 and size==row["bytes"] and (c!="LIDAR_TOP" or size%20==0),"Missing or changed physical payload: "+str(rel))
        counts[c]+=1
        sizes[c]+=size
    require(dict(counts)==audit["unique_by_channel"] and dict(sizes)==audit["selected_payload_bytes"]
            and len(paths)==audit["unique_payloads"],"Physical inventory totals changed")
    del paths
    res={"primary":{},"replication":{}}
    for part in PARTS:
        ds=FullDataset(root,manifest,part,None,"M1",20261204,kernel=kernel)
        lookup={r["anchor"]:r for r in ds.rows}
        for name,orders in (("primary",primary),("replication",replication)):
            res[name][part]=audit_split(ds,[lookup[token] for _,token in orders[part]])
        del ds
    return {"panels":res,"physical_counts":dict(counts),"physical_bytes":dict(sizes),
            "dataset_root":str(root.resolve()),"kernel_sha256":sha(kernel),"sources_sha256":source_hashes()}


def validate(manifest,kernel,evidence):
    policy=load(POLICY)
    require(policy["protocol"]=="full-partition-free-v1" and policy["mean_free_bounds_exclusive"]==[.15,.75]
            and policy["per_frame_free_min_exclusive"]==0 and policy["remove_low_coverage_frames"] is False
            and policy["official_val_for_model_selection"] is False and
            all(policy[k] is True for k in ("requires_reference_traversal_exact","requires_synthetic_shadow_pass",
                                            "requires_full_payload_verification")), "Unexpected admission protocol")
    hashes,audit,identity,primary,replication=manifest_context(manifest,evidence["frozen"],policy)
    original=load(evidence["raw_gate"])
    new=load(evidence["replication"])
    replay=load(evidence["replay"])
    sources=source_hashes()
    ksha=sha(kernel)
    require(original["dataset_version"]=="v1.0-trainval" and original["files_sha256"]==hashes and
            original["manifest_sha256"]==hashes["inputs.jsonl"] and original["sources_sha256"]==sources and
            original["kernel_sha256"]==ksha,"Legacy gate manifest, source or kernel mismatch")
    require(original["thresholds"]=={"clean_current_free_open_interval":[.15,.75],"constant_known_occ_iou_max_exclusive":.90},
            "Unexpected original gate thresholds")
    require(set(original["shadow"])==SHADOW and all(v is True for v in original["shadow"].values()),"Synthetic shadow failed")
    require(original["control_windows"]==audit["windows_by_split"]["dev"]["windows"]>0,"Incomplete development controls")
    check_controls(original["development_controls"])
    require(new["identity"]==identity,"Measured replication panel is not the frozen panel")
    require(replay["kernel_sha256"]==ksha and replay["sources_sha256"]==sources and
            replay["physical_counts"]==audit["unique_by_channel"] and replay["physical_bytes"]==audit["selected_payload_bytes"],
            "Physical replay protocol or inventory mismatch")
    require(replay["panels"]==dict(primary=original["by_split"],replication=new["samples"]),"Raw recomputed panels differ")
    a=check_panel(original["by_split"],primary,original=True)
    b=check_panel(new["samples"],replication,original=False)
    require(original["passed"] is (not any(r["at_or_below_legacy_lower"] for r in a.values())),
            "Unexplained original gate verdict")
    require(sha(evidence["reference"])==policy["native_reference_sha256"], "Reference evidence changed")
    check_reference(load(evidence["reference"]),original["by_split"])
    return dict(schema=SCHEMA,passed=True,dataset_version="v1.0-trainval",files_sha256=hashes,
                manifest_sha256=hashes["inputs.jsonl"],sources_sha256=sources,kernel_sha256=ksha,
                admission_sources_sha256=source_identity(),policy_sha256=sha(POLICY),
                legacy_passed=original["passed"],panels=dict(primary=a,replication=b),
                data_root=replay["dataset_root"],evidence_sha256={k:sha(p) for k,p in evidence.items()})


def read_admission(manifest,receipt,*,kernel,data_root):
    record=load(receipt)
    require(record.get("schema")==SCHEMA and record.get("passed") is True,"Requires the full secondary admission receipt")
    require(set(record["evidence_paths"])==set(EVIDENCE),"Missing required admission evidence path")
    files={k:receipt.parent/v for k,v in record["evidence_paths"].items()}
    expected=validate(manifest,kernel,files)
    require(all(record.get(k)==v for k,v in expected.items()) and Path(record["data_root"]).resolve()==data_root.resolve(),
            "Admission receipt or physical dataset location changed")
    return expected["files_sha256"]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","raw-gate","frozen","replication","reference","kernel","data-root","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    args=cli.parse_args()
    require(not args.output.exists(),"Choose a new receipt path")
    policy=load(POLICY)
    _,audit,_,primary,replication=manifest_context(args.manifest,args.frozen,policy)
    # Replication uses all 80 predetermined frames and the unsigned legacy verdict is preserved.
    replay=physical_replay(args.data_root,args.manifest,args.kernel,audit,primary,replication)
    replay_file=args.output.with_name(args.output.stem+"_physical_replay.json")
    if replay_file.exists():
        require(load(replay_file)==replay,"Existing physical replay differs; choose a fresh output path")
    else:
        write_new(replay_file,replay)
    paths={k:getattr(args,k) for k in EVIDENCE if k!="replay"}
    paths["replay"]=replay_file
    result=validate(args.manifest,args.kernel,paths)
    result["evidence_paths"]={k:os.path.relpath(v,args.output.parent) for k,v in paths.items()}
    result["issued_utc"]=datetime.now(timezone.utc).isoformat()
    write_new(args.output,result)
    print(json.dumps({"passed":True,"legacy_passed":result["legacy_passed"],"panels":result["panels"]}),flush=True)


if __name__=="__main__":
    main()
