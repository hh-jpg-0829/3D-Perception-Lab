"""Materialize traceable, causal physics inputs for the T3 interface without training it."""
import argparse
from copy import copy
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO),str(REPO/"src")]
from scripts.v23_full_recovery_eval import candidate_observations, read_radar
from perception_lab.world_model.full_motion_prior import MotionPriorInterface
from perception_lab.world_model.full_training_data import FullDataset
from perception_lab.world_model.mini_geometry import GRID, IMAGE_HW, local_points, radar_features


def build_motion_prior(dataset,row,mode="gated",seed=20261207):
    """Adapter for T3: no image, current hidden return, annotation or future observation is opened."""
    # Camera-off changes the downstream camera branch; it has no role in the physical prior.
    if mode == "camera_off":
        mode = "gated"
    sweeps = candidate_observations(dataset,row,full_bev=True,use_radar=mode not in ("radar_off","prior_off"))
    return MotionPriorInterface()(sweeps,row["anchor_us"],mode=mode,seed=seed)


def intervened_radar(data,row,prior,mode,seed):
    """Apply the same shuffled velocities to matched native IDs in both input branches."""
    tokens = [h["radar"] for h in row["history"]]
    values = {}
    for token in dict.fromkeys(tokens):
        raw = read_radar(data.root/data.sensors[token]["filename"])
        rows = np.flatnonzero((raw[:,14]==0) & np.isin(raw[:,3],np.arange(7)) & (raw[:,11]==3))
        arr = raw[np.ix_(rows,[0,1,2,5,8,9])].astype(np.float32)
        tf = data.transform(token,row["anchor"])
        arr[:,:3] = local_points(arr[:,:3],tf)
        arr[:,4:6] = arr[:,4:6] @ tf[:2,:2].T
        values[token] = (rows,arr)
    if mode=="zero":
        for _,arr in values.values():
            arr[:,4:6]=0.
    elif mode=="shuffle":
        replacements={}
        for rec in prior.point_records:
            valid=rec["motion_valid"]
            for rid,velocity in zip(rec["raw_radar_row"][valid],rec["applied_velocity_xy"][valid],strict=True):
                replacements[(rec["radar_token"],int(rid))]=velocity
        unused = sorted((token,int(rid),i) for token,(rows,arr) in values.items()
                        for i,rid in enumerate(rows) if (token,int(rid)) not in replacements)
        perm = np.random.default_rng(seed).permutation(len(unused))
        original = [values[t][1][i,4:6].copy() for t,_,i in unused]
        for (token,rid,_),j in zip(unused,perm,strict=True):
            replacements[token,rid]=original[j]
        for token,(rows,arr) in values.items():
            for i,rid in enumerate(rows):
                arr[i,4:6]=replacements[token,int(rid)]
    else:
        raise ValueError("Expected a direct velocity intervention")
    return np.stack([radar_features(values[t][1]).astype(np.float16).astype(np.float32) for t in tokens])


def t3_observation(dataset,row,damaged=False,mode="gated",seed=20261207):
    """Build joint T3 observation from acquisition records, including interventions on both branches."""
    prior=build_motion_prior(dataset,row,mode,seed)
    view=copy(dataset)
    view.group={"radar_off":"M4","camera_off":"M5","zero":"M4","shuffle":"M4"}.get(mode,"M7")
    # Explicitly call the base implementation to allow TransformerDataset to inherit this adapter.
    observation=FullDataset.observation(view,row,damaged=damaged)
    if mode in ("zero","shuffle"):
        observation["radar"]=intervened_radar(view,row,prior,mode,seed)
    elif mode=="radar_off":
        observation["radar"]=np.zeros((4,5,*GRID.shape),np.float32)
    elif mode=="camera_off":
        observation.update(image=np.zeros((4,3,*IMAGE_HW),np.uint8),camera_valid=np.zeros(4,bool),
            intrinsics=np.repeat(np.eye(3,dtype=np.float32)[None],4,axis=0),
            anchor_from_camera=np.repeat(np.eye(4,dtype=np.float32)[None],4,axis=0))
    observation.update(prior.for_transformer())
    return observation


def run(args):
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    data=FullDataset(args.root,args.manifest,args.split,None,"M7",0)
    if args.split=="mini_smoke":
        public=json.loads((REPO/"configs/v23_full_scene_split.json").read_bytes())
        if data.meta.name!="v1.0-mini" or args.scene not in set(public["train"]+public["dev"]):
            raise ValueError("Mini interface probes require a scene in official training/development")
    elif args.split!="dev":
        raise ValueError("This interface probe must not open official validation")
    rows=[r for r in data.rows if r["scene"]==args.scene][:args.limit]
    if not rows or args.limit<1:
        raise ValueError("Empty diagnostic roster")
    metrics = []
    joint = []
    for row in rows:
        seed=int.from_bytes(sha256(f"{args.seed}/{row['anchor']}".encode()).digest()[:8],"little")
        traces={}
        for mode in ("gated","zero","shuffle","radar_off","prior_off","camera_off"):
            sensor_row = row if mode!="camera_off" else {
                **row,"history":[{k:v for k,v in r.items() if k not in ("cam","cam_us")} for r in row["history"]]}
            prior=build_motion_prior(data,sensor_row,mode,seed)
            arrays=prior.for_transformer()
            records=prior.point_records
            associations=sum(int(r["motion_valid"].sum()) for r in records)
            distance=np.concatenate([r["association_m"][r["motion_valid"]] for r in records])
            moved=np.concatenate([np.linalg.norm(r["warped_xyz"][:,:2]-r["raw_xyzi"][:,:2],axis=1)
                                    for r in records])
            values=moved[moved>1e-6]
            metrics.append(dict(scene=row["scene"],anchor=row["anchor"],mode=mode,
                        source_points=sum(len(r["source_row"]) for r in records),associated=associations,
                        moved=int((moved>1e-6).sum()),distinct_radar_rows=len({(r["radar_token"],int(i))
                            for r in records for i in np.unique(r["raw_radar_row"][r["motion_valid"]])}),
                        temporal_valid_cells=int(prior.motion_valid_mask.sum()),
                        mean_match_m=float(distance.mean()) if len(distance) else None,
                        maximum_match_m=float(distance.max()) if len(distance) else None,
                        median_warp_m=float(np.median(values)) if len(values) else None,
                        maximum_warp_m=float(values.max()) if len(values) else None,
                        prior_bytes_sha256=sha256(arrays["motion_prior"].tobytes()).hexdigest(),
                        warped_bev_sha256=sha256(arrays["warped_history"].tobytes()).hexdigest()))
            traces[mode]=arrays
            if mode=="gated":
                folder=out/row["scene"]/row["anchor"]
                folder.mkdir(parents=True,exist_ok=False)
                for i,record in enumerate(records):
                    np.savez_compressed(folder/f"history_{i}.npz",**record)
                np.savez_compressed(folder/"anchor_tensor.npz",**arrays)
        assert not traces["zero"]["motion_prior"][:,:2].any()
        assert not traces["radar_off"]["motion_valid"].any()
        assert not any(np.any(x) for x in traces["prior_off"].values())
        np.testing.assert_array_equal(traces["zero"]["warped_history"],traces["radar_off"]["warped_history"])
        for key in traces["gated"]:
            np.testing.assert_array_equal(traces["gated"][key],traces["camera_off"][key])
        if len(joint)<args.joint_limit:
            feeds={m:t3_observation(data,row,damaged=True,mode=m,seed=seed) for m in traces}
            clean=feeds["gated"]
            np.testing.assert_array_equal(clean["radar"],feeds["prior_off"]["radar"])
            np.testing.assert_array_equal(clean["radar"],feeds["camera_off"]["radar"])
            assert not feeds["radar_off"]["radar"].any() and not feeds["camera_off"]["camera_valid"].any()
            assert not feeds["camera_off"]["image"].any() and not feeds["zero"]["radar"][:,2:].any()
            for m in ("zero","shuffle"):
                np.testing.assert_array_equal(clean["radar"][:,:2],feeds[m]["radar"][:,:2])
            for m in traces:
                np.testing.assert_array_equal(clean["lidar"],feeds[m]["lidar"])
            joint.append(dict(anchor=row["anchor"],window_mode="damaged_current",gated_direct_nonzero_velocity_cells=
                              int(np.any(clean["radar"][:,2:4]!=0,axis=1).sum()),shuffled_direct_changed_velocity_cells=
                              int(np.any(clean["radar"][:,2:4]!=feeds["shuffle"]["radar"][:,2:4],axis=1).sum()),
                              zero_direct_nonzero_velocity_cells=int(np.any(feeds["zero"]["radar"][:,2:4]!=0,axis=1).sum())))
    with (out/"frames.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]))
        w.writeheader()
        w.writerows(metrics)
    totals={m:{k:sum(int(row[k]) for row in metrics if row["mode"]==m)
               for k in ("source_points","associated","moved","temporal_valid_cells")}
            for m in traces}
    evidence={"dataset":data.meta.name,"split":args.split,"scene":args.scene,"frames":len(rows),
              "point_visits_per_anchor_not_unique_physical_points":totals,
              "scope":"CPU tensor + lineage smoke only, no Transformer training or accuracy claim",
              "tensor_shapes":{k:list(v.shape) for k,v in traces["gated"].items()},
              "seed":args.seed,"joint_input_controls":joint,"frame_csv_sha256":sha256((out/"frames.csv").read_bytes()).hexdigest()}
    (out/"summary.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf8")
    print(json.dumps(evidence))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","manifest","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--scene",required=True)
    p.add_argument("--split",choices=("mini_smoke","dev"),required=True)
    p.add_argument("--limit",type=int,default=5)
    p.add_argument("--joint-limit",type=int,default=0,help="Also exercise direct radar/camera branches on the first N windows")
    p.add_argument("--seed",type=int,default=20261207)
    run(p.parse_args())
