"""Evaluate identical source-point budgets on damaged current nuScenes scans."""
import argparse
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO),str(REPO / "src")]
from scripts import v5_paired_inputs as v5
from scripts.v23_full_recovery_roster import recovery_windows
from scripts.v5_paired_detector import read_radar
from perception_lab.world_model.full_detector_input import FORMAT, array_sha, file_sha, read_detector_input
from perception_lab.world_model.full_recovery import (
    FrozenPool, HistoricalSweep, centerpoint_input, freeze_history, physical_common_domain,
    projected_xyz, select_budget, visible_detector_input)
from perception_lab.world_model.full_training_data import FullDataset
from perception_lab.world_model.mini_geometry import RAY_STRIDE, cells, lidar_features, local_points, rigid, sector_rows
from perception_lab.world_model.mini_recovery import geometry_score


def load_posteriors(args, data):
    if not args.cnn and args.split != "val":
        return {}
    from v23_full_bev_eval import check_frozen, load_model_views, sha
    if args.split=="val" and (args.scene or args.max_frames):
        raise ValueError("Official recovery requires the complete keyframe roster")
    if args.split != "mini_smoke":
        if args.freeze is None:
            raise ValueError("A frozen Full scoring protocol is required")
        frozen = json.loads(args.freeze.read_bytes())
        current = recovery_hashes()
        if current != frozen.get("recovery_sources_sha256"):
            raise ValueError("Recovery protocol or inference source differs from freeze")
    base = dict(split=args.split,freeze=args.freeze,gate=args.gate,manifest=args.manifest,kernel=args.kernel,root=args.root)
    if args.split == "val" and not args.cnn:
        check_frozen(SimpleNamespace(**base,method="static",seed=0,weights=None))
    models = {}
    for method,seed,path in args.cnn:
        path, seed = Path(path), int(seed)
        if method not in ("M1","M7","T1","T2","T3"):
            raise ValueError("Unknown unified recovery method")
        name = f"{method}_seed_{seed}"
        if name in models:
            raise ValueError("Duplicate model/seed")
        options=check_frozen(SimpleNamespace(**base,method=method,seed=seed,weights=path))
        digest = sha(path)
        if args.split=="mini_smoke":
            locked = json.loads((path.parent/"frozen.json").read_bytes())
            if (locked["group"],locked["seed"],locked["weights_sha256"]) != (method,seed,digest):
                raise ValueError("Mini checkpoint and original training receipt differ")
        model,view=load_model_views(method,path,args.device,data,**options)
        models[name] = (model,view,"gated" if method in ("M7","T3") else "static",digest)
    return models


def recovery_hashes():
    from hashlib import file_digest
    paths=[Path(__file__),Path(__file__).with_name("v23_full_recovery_roster.py"),
           Path(__file__).with_name("v5_paired_inputs.py"),Path(__file__).with_name("v5_paired_detector.py"),
           Path(__file__).with_name("v5_verify_smoke_raw.py"),
           REPO/"src/perception_lab/world_model/full_recovery.py",REPO/"src/perception_lab/world_model/mini_recovery.py",
           REPO/"src/perception_lab/world_model/full_detector_input.py"]
    result = {}
    for path in paths:
        with path.open("rb") as f:
            result[path.name] = file_digest(f,"sha256").hexdigest()
    return result


def posterior_for(model,view,row,device):
    """Run only the masked current-scan posterior; no target rows, boxes or clean observations."""
    import torch
    with torch.inference_mode():
        obs = view.observation(row,damaged=True)
        batch = {k:torch.from_numpy(v[None]).to(device) for k,v in obs.items()}
        with torch.autocast(torch.device(device).type,enabled=torch.device(device).type=="cuda"):
            output = model(batch,task="posterior")
        return {"posterior_"+k:output[k].float().sigmoid()[0,0].cpu().numpy() for k in ("occ","uncertainty")}


def candidate_observations(data, window, *, full_bev=False, use_radar=True):
    anchor = window["anchor"]
    anchor_pose = rigid(data.poses[data.sensors[anchor]["ego_pose_token"]])
    reference = v5.LidarScan(anchor,window["scene"],window["anchor_us"],None,anchor_pose,None)
    history = []
    for h in reversed(window["history"][:-1]):
        token = h["lidar"]
        lidar = data.sensors[token]
        if lidar["timestamp"] >= window["anchor_us"]:
            raise ValueError("Noncausal input")
        hist = v5.LidarScan(token,window["scene"],lidar["timestamp"],None,
                            rigid(data.poses[lidar["ego_pose_token"]]),data.extrinsics[lidar["calibrated_sensor_token"]])
        raw = data.raw_points(token)
        xyzi = raw.copy()
        xyzi[:,:3] = local_points(raw[:,:3],data.transform(token,anchor))
        matched = np.full(len(raw),-1,dtype=np.int64)
        moved = np.zeros((len(raw),2),dtype=np.float64)
        distances = np.full(len(raw),np.nan,dtype=np.float64)
        if not use_radar:
            history.append(HistoricalSweep(token,lidar["timestamp"],xyzi,"",matched,moved,None,distances))
            continue
        radar_token = h["radar"]
        radar = data.sensors[radar_token]
        if radar["timestamp"] > lidar["timestamp"]:
            raise ValueError("Noncausal radar")
        measurement = v5.RadarScan(radar_token,window["scene"],radar["timestamp"],radar["timestamp"],
                   read_radar(data.root/radar["filename"]),rigid(data.poses[radar["ego_pose_token"]]),
                   data.extrinsics[radar["calibrated_sensor_token"]])
        rows,_ = cells(xyzi[:,:3])
        if not full_bev:
            rows = rows[sector_rows(xyzi[rows,:3])]
        xyz_historical_ego = local_points(raw[rows,:3],hist.ego_from_lidar)
        ids, velocity, match, _ = v5.associations(xyz_historical_ego,hist,measurement,reference)
        valid = match >= 0
        matched[rows[valid]] = ids[match[valid]]
        moved[rows[valid]] = velocity[match[valid]]
        if valid.any():
            historical_from_radar = np.linalg.solve(hist.global_from_ego,
                    measurement.global_from_ego @ measurement.ego_from_radar)
            radar_xyz = local_points(measurement.points[match[valid],:3],historical_from_radar)
            distances[rows[valid]] = np.linalg.norm(xyz_historical_ego[valid,:2]-radar_xyz[:,:2],axis=1)
        history.append(HistoricalSweep(token,lidar["timestamp"],xyzi,radar_token,matched,moved,
                                       radar["timestamp"],distances))
    return history


def box_regions(xyz, boxes):
    dynamic = np.zeros(len(xyz),bool)
    static = dynamic.copy()
    for b in boxes:
        if not np.isfinite(b["speed"]):
            continue
        w,l,h = b["size"]
        inside = (np.abs((xyz-b["center"])@b["rotation"]) <= np.array([l,w,h])/2).all(axis=1)
        if b["speed"] >= .5:
            dynamic |= inside
        else:
            static |= inside
    return {"all":np.ones(len(xyz),bool),"dynamic":dynamic,"static":static & ~dynamic}


def run(args, *, mini_engineering_loader=None):
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    data = FullDataset(args.root,args.manifest,args.split,args.cache_root or out/"cache","M7",0,kernel=args.kernel)
    if ((args.split=="mini_smoke") != (data.meta.name=="v1.0-mini") or
            args.split not in ("mini_smoke","dev","val")):
        raise ValueError("Dataset version or evaluation split differs from protocol")
    if mini_engineering_loader is not None:
        if args.split!="mini_smoke" or data.meta.name!="v1.0-mini" or args.gate or args.freeze:
            raise ValueError("Engineering checkpoint probes are restricted to real nuScenes-mini")
        models=mini_engineering_loader(data)
    else:
        models=load_posteriors(args,data)
    alias_path = args.manifest/"physical_aliases.json"
    if not alias_path.exists() and args.split != "mini_smoke":
        raise ValueError("Full recovery requires the audited physical-file alias list")
    aliases = json.loads(alias_path.read_bytes()) if alias_path.exists() else []
    blocked = {r["token"] for entry in aliases if entry["cross_split"] for r in entry["records"]}
    rows = [r for r in recovery_windows(data.sensors,blocked) if not args.scene or r["scene"] == args.scene]
    frozen_roster = len(rows)
    if args.max_frames is not None:
        if args.max_frames < 1:
            raise ValueError("max_frames must be positive")
        rows = rows[:args.max_frames]
    if not rows:
        raise ValueError("Empty selection")
    physical = ("static","gated","shuffle")
    matched = {m+"_matched":m for m in physical} if args.paired_physical else {}
    config = dict(scene=args.scene,split=args.split,history_offsets=[-2,-4,-6],candidate_voxel_m=.12,
                  seed=args.seed,methods=[*physical,*models,*matched],budgets=[512,1024],margin_m=.30,
                  learned_weight_sha256={k:v[3] for k,v in models.items()},recovery_sources_sha256=recovery_hashes(),
                  cells="0.25 m; x=[0,40), y=[-20,20), z=[-.5,3.5)",mask="current scan [-15,15) deg",
                  full_roster_frames=frozen_roster,evaluated_frames=len(rows),
                  scope="geometry; CenterPoint input exported on first eligible frame; detector not run",
                  manifest_inputs_sha256=json.loads((args.manifest/"audit.json").read_bytes())["artifacts"]["inputs.jsonl"]["sha256"])
    (out/"protocol.json").write_text(json.dumps(config,indent=2),encoding="utf8")
    scored, detector = [], []
    exported = False
    for w in rows:
        anchor = w["anchor"]
        if w["status"] == "complete":
            pool = freeze_history(candidate_observations(data,w),w["anchor_us"])
        else:
            pool = FrozenPool((),(),np.empty((0,2),int),np.empty((0,4)),np.empty(0),
                              np.empty((0,2)),np.empty(0,int),"")
        raw = data.raw_points(anchor)
        tf = data.transform(anchor,anchor)
        ego = raw.copy()
        ego[:,:3] = local_points(raw[:,:3],tf)
        mask = sector_rows(ego[:,:3])
        # Only surviving measurements enter selection and the detector handoff.
        visible = ego[~mask]
        _,damaged_free = lidar_features(raw[~mask],tf,RAY_STRIDE,data.kernel)
        seed = int.from_bytes(sha256(f"{args.seed}/{anchor}".encode()).digest()[:8],"little")
        assignments = {}
        poses = {mode:projected_xyz(pool,mode,seed) for mode in physical}
        shared = physical_common_domain(poses.values(),damaged_free) if matched else None
        for method in config["methods"]:
            mode = models[method][2] if method in models else matched.get(method,method)
            posterior = None
            if method in models and w["status"]=="complete":
                model, view, _, _ = models[method]
                posterior = posterior_for(model,view,w,args.device)
            for budget in config["budgets"]:
                selection = select_budget(pool,poses[mode],damaged_free,budget,seed=seed,posterior=posterior,
                                          common_domain=shared if method in matched else None)
                if w["status"] != "complete":
                    selection = replace(selection,status=w["status"])
                assignments[method,budget] = selection
        # Offline GT scoring starts after all selections have been frozen.
        kept,_ = cells(ego[:,:3])
        hidden_ids = kept[mask[kept]]
        truth = ego[hidden_ids,:3]
        _,clean_free = lidar_features(raw,tf,RAY_STRIDE,data.kernel)
        boxes = data.boxes(data.sensors[anchor]["sample_token"],anchor)
        ref_domains = box_regions(truth,boxes)
        reference_hashes = {name:array_sha(truth[mask]) for name,mask in ref_domains.items()}
        folder = out/w["scene"]/anchor
        folder.mkdir(parents=True,exist_ok=False)
        accepted=any(s.status=="ok" for s in assignments.values())
        # Invert the anchor-ego raster frame back to the official LiDAR frame once,
        # exactly as in the existing first-frame detector export.
        visible_ref=None
        visible_hash=""
        if args.export_detector_inputs or (accepted and not exported):
            visible_ref=visible_detector_input(visible,tf)
            if args.export_detector_inputs:
                np.save(folder/"visible.npy",visible_ref)
                visible_hash=file_sha(folder/"visible.npy")
        lineage = {"history_tokens":np.asarray(pool.tokens),"radar_tokens":np.asarray(pool.radar_tokens),
                   "source":pool.source,"static_xyzi":pool.xyzi,"age_s":pool.age_s,"radar_row":pool.radar_row,
                   "velocity_anchor_xy":pool.motion_xy,"hidden_measurement_rows":hidden_ids}
        for (method,budget),sel in assignments.items():
            domains = box_regions(sel.xyz,boxes)
            lineage[f"{method}_{budget}_indices"] = sel.rows
            lineage[f"{method}_{budget}_xyz"] = sel.xyz
            prefix=dict(split=args.split,dataset_version=data.meta.name,scene=w["scene"],sample_token=data.sensors[anchor]["sample_token"],
                        anchor_lidar_token=anchor,arm=method,budget=budget,format=FORMAT)
            if sel.status=="ok" and (not exported or args.export_detector_inputs):
                donor=centerpoint_input(np.empty((0,4),visible.dtype),pool,sel,tf)
                combined=np.concatenate((visible_ref,donor))
                if not exported:
                    np.save(folder/f"detector_{method}_{budget}.npy",combined)
                if args.export_detector_inputs:
                    donor_path=folder/f"donor_{method}_{budget}.npy"
                    np.save(donor_path,donor)
                    recipe=dict(**prefix,status="ok",reason="",points=len(combined),sha256=array_sha(combined),
                                visible_path=(folder/"visible.npy").relative_to(out).as_posix(),visible_sha256=visible_hash,
                                relative_path=donor_path.relative_to(out).as_posix(),donor_sha256=file_sha(donor_path))
                    if not exported:
                        np.testing.assert_array_equal(read_detector_input(out,recipe),
                                                      np.load(folder/f"detector_{method}_{budget}.npy",allow_pickle=False))
                    detector.append(recipe)
            elif args.export_detector_inputs:
                detector.append(dict(**prefix,status="fallback_visible_only",reason=sel.status,points=len(visible_ref),
                                     sha256=array_sha(visible_ref),visible_path=(folder/"visible.npy").relative_to(out).as_posix(),
                                     visible_sha256=visible_hash,relative_path="",donor_sha256=""))
            for domain in domains:
                scored.append(dict(scene=w["scene"],anchor=anchor,method=method,budget=budget,status=sel.status,
                    candidates=len(pool.xyzi),candidate_sha256=pool.sha256,reference_sha256=reference_hashes[domain],eligible=sel.eligible,
                    selected=len(sel.rows),free_rejected=sel.free_rejections,domain=domain,
                    **geometry_score(sel.xyz[domains[domain]],truth[ref_domains[domain]],clean_free,.30)))
        exported |= any(sel.status=="ok" for sel in assignments.values())
        np.savez_compressed(folder/"lineage.npz",**lineage)
    with (out/"frames.csv").open("x",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(scored[0]))
        writer.writeheader()
        writer.writerows(scored)
    if args.export_detector_inputs:
        if len(detector)!=len(rows)*len(config["methods"])*len(config["budgets"]):
            raise ValueError("Incomplete per-keyframe detector ledger")
        with (out/"detector_inputs.csv").open("x",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(detector[0]))
            writer.writeheader()
            writer.writerows(detector)
    summary = []
    for method,budget in assignments:
        for domain in ("all","dynamic","static"):
            group = [s for s in scored if (s["method"],s["budget"],s["domain"])==(method,budget,domain)]
            counts = {k:sum(s[k] for s in group) for k in ("n_out","n_ref","hit_out","hit_ref","free_insertions")}
            p = counts["hit_out"]/counts["n_out"] if counts["n_out"] else None
            r = counts["hit_ref"]/counts["n_ref"] if counts["n_ref"] else None
            cd = [s["chamfer_m"] for s in group if s["chamfer_m"] is not None]
            summary.append(dict(method=method,budget=budget,domain=domain,frames=len(group),
                                shortfalls=sum(s["status"]=="insufficient_candidates" for s in group),
                                unavailable=sum(s["status"] not in ("ok","insufficient_candidates") for s in group),**counts,
                                precision=p,recall=r,fscore=2*p*r/(p+r) if p and r else
                                (0. if counts["n_ref"] or counts["n_out"] else None),
                                mean_defined_chamfer_m=float(np.mean(cd)) if cd else None,defined_chamfer_frames=len(cd)))
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps([s for s in summary if s["domain"]=="all"],indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","manifest","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--split",required=True)
    p.add_argument("--scene")
    p.add_argument("--max-frames",type=int)
    p.add_argument("--kernel",type=Path)
    p.add_argument("--model","--cnn",dest="cnn",nargs=3,metavar=("GROUP","SEED","BEST_PT"),action="append",default=[])
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--freeze",type=Path)
    p.add_argument("--gate",type=Path)
    p.add_argument("--seed",type=int,default=20261207)
    p.add_argument("--cache-root",type=Path,help="Shared detector-independent observation and label cache")
    p.add_argument("--export-detector-inputs",action="store_true",help="All-keyframe compact visible plus donor recipes")
    p.add_argument("--paired-physical",action="store_true",help="Additional controlled intervention using identical donor IDs")
    run(p.parse_args())
