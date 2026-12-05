"""Render three V5 figures from scored evidence. Each subcommand writes to a new directory.

main: full official scores plus the separately defined frontal dynamic sector.
cases: post-scoring annotation access, the same three real frames across all four arms.
deployment: synchronized measured timings and the fixed deployment accuracy subset.
Missing inputs leave a machine-readable status without a quantitative figure.
"""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

MAIN = ("Clean","Dropout","Static-Comp","Gated-Radar-Vel-Comp","Radar-Shuffle-Ctrl")
CASE_ARMS = MAIN[1:]
LABELS = ("Clean","Dropout","Static","Radar gated","Radar shuffled")
BACKENDS = ("pytorch_fp32","trt_fp32","trt_fp16")
VEHICLES = {"car","truck","bus","trailer","construction_vehicle","motorcycle"}
COLORS = ("#525252","#A04000","#006F91","#00563F","#713D85")
FILES = dict(main="v5_fullval_radar_recovery_main.png",cases="v5_radar_qualitative_cases.png",
             deployment="v5_tensorrt_latency_accuracy.png")
RULE = ("Select scenes with visible dynamic motor-vehicle GT in the frontal sector. Sort by all-class "
        "dynamic AP difference (gated minus static), then scene name; choose nearest ranks to 10%, 50%, "
        "90%. In each scene choose a frame containing dynamic motor-vehicle GT whose dynamic vehicle TP "
        "count difference at <2 m is nearest its within-scene median. Break ties by distance from the "
        "temporal midpoint, then by timestamp and token. No prediction-confidence cut.")


def need(condition, text):
    if not condition:
        raise ValueError(text)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Evidence:
    def __init__(self):
        self.sources = {}

    def check(self, path, expected=None):
        path = Path(path)
        digest = sha(path)
        need(expected is None or expected == digest, f"Modified evidence: {path}")
        self.sources[str(path.resolve())] = digest
        return path

    def json(self, path, expected=None):
        return json.loads(self.check(path,expected).read_bytes())

    def csv(self, path, expected=None):
        with self.check(path,expected).open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))


def number(value):
    if value in (None,""):
        return None
    v = float(value)
    need(np.isfinite(v), "Unexpected nonfinite metric")
    return v


def save_json(path, data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write("\n")


def full_scores(directory, ev):
    report = ev.json(directory/"score_summary.json")
    need((report["status"],report["scope"],report["frames"],report["scenes"])==("scored","full",6019,150)
         and set(report["arm_receipt_sha256"])==set(MAIN),"Completed five-arm full val required")
    lock = ev.json(directory/"score_lock.json", report["score_lock_sha256"])
    arms = {}
    for arm in MAIN:
        r = ev.json(directory/"arms"/arm/"receipt.json",report["arm_receipt_sha256"][arm])
        need(r["arm"]==arm and r["score_lock_sha256"]==report["score_lock_sha256"],"Arm provenance differs")
        arms[arm] = r["files"]
    return report, lock, arms


def scene_quantiles(records, eligible):
    valid = []
    for r in records:
        if r["arm"]!=MAIN[3] or r["reference"]!=MAIN[2] or r["scene"] not in eligible:
            continue
        value = number(r["mean_ap_delta_pp"])
        if value is not None and int(r["dynamic_gt"])>0:
            valid.append((value,r["scene"]))
    valid.sort()
    need(len(valid)>=3 and len({s for _,s in valid})==len(valid), "Need three unique supported scenes")
    return [valid[int(np.floor(q*(len(valid)-1)+0.5))] for q in (.1,.5,.9)]


def typical_frame(candidates, scene_midpoint):
    # Tuple order: timestamp, token, observed TP count difference.
    need(bool(candidates), "No eligible moving-vehicle frame")
    delta = np.median([v for _,_,v in candidates])
    return min(candidates,key=lambda r:(abs(r[2]-delta),abs(r[0]-scene_midpoint),r[0],r[1]))[1]


def arm_rows(scores, arm_hash, ev, arm, file):
    path = scores/"arms"/arm/file
    return ev.csv(path,arm_hash[arm][file])


def footprint(box, ego_from_global):
    from nuscenes.utils.data_classes import Box
    from pyquaternion import Quaternion
    corners=Box(box.translation,box.size,Quaternion(box.rotation)).bottom_corners().T
    ego=corners @ ego_from_global[:3,:3].T + ego_from_global[:3,3]
    return ego[:,:2]


def render_main(args, ev, plt):
    report, _, hashes = full_scores(args.scores,ev)
    rows = ev.csv(args.scores/"paired_results.csv",report["table_sha256"]["paired_results.csv"])
    by = {r["arm"]:r for r in rows}
    need(len(rows)==5 and set(by)==set(MAIN),"Incomplete result table")
    need(all((r["scope"],int(r["frames"]),int(r["scenes"]))==("full",6019,150) for r in rows),
         "Inconsistent population for figure")
    scen = ev.csv(args.scores/"scene_comparisons.csv",report["table_sha256"]["scene_comparisons.csv"])
    methods = (("nds","NDS (%)",100),("map","mAP (%)",100),("dynamic_mean_ap","Dynamic AP (%)",100),
               ("dynamic_recall_mean_threshold","Dynamic recall (%)",100),("dynamic_ate_at_2m","Dynamic ATE (m)",1))
    p = np.arange(5)
    fig, axes = plt.subplots(2,3,figsize=(14,7.3),layout="constrained")
    tp_counts, raw_data, box_counts = {},{},{}
    for a in MAIN:
        file="export_receipt.json"
        exported=ev.json(args.scores/"arms"/a/file,hashes[a][file])
        need(exported["status"]=="passed" and exported["sample_tokens"]==6019,"Invalid box count provenance")
        box_counts[a]=int(exported["boxes"])
        counts = arm_rows(args.scores,hashes,ev,a,"sector/class_thresholds.csv")
        use = [r for r in counts if r["scene"]=="ALL" and r["stratum"]=="dynamic" and float(r["threshold_m"])==2.]
        tp_counts[a] = sum(int(r["matched"]) for r in use)
        need(sum(int(r["gt"]) for r in use)==int(by[a]["dynamic_gt"]), "Dynamic GT denominator mismatch")
    for ax,(key,title,scale) in zip(axes.flat,methods):
        values=[number(by[a][key]) for a in MAIN]
        raw_data[key] = values
        for j,val in enumerate(values):
            if val is None:
                ax.text(j,.02,"NA",transform=ax.get_xaxis_transform(),ha="center")
            else:
                ax.bar(j,val*scale,color=COLORS[j],width=.69)
                ax.annotate(f"{val*scale:.2f}",(j,val*scale),xytext=(0,3),textcoords="offset points",
                            ha="center",fontsize=7)
        ax.set_xticks(p,LABELS,rotation=26,ha="right",fontsize=8)
        ax.set(ylabel=title,ylim=(0,104) if scale==100 else (0,None))
        if scale==1:
            ax.margins(y=.17)
        ax.grid(axis="y",alpha=.2)
    ax=axes.flat[-1]
    dist={}
    for j,ref in enumerate((MAIN[2],MAIN[4])):
        sub = [r for r in scen if r["arm"]==MAIN[3] and r["reference"]==ref]
        need(len(sub)==150 and len({r["scene"] for r in sub})==150, "Incomplete scene differences")
        x = sorted(v for r in sub if (v:=number(r["mean_ap_delta_pp"])) is not None)
        dist[ref] = dict(supported_scenes=len(x),missing_scenes=150-len(x))
        if x:
            xx = [x[0],*x]
            yy = np.arange(len(xx))/len(x)
            ax.step(xx,yy,where="post",linestyle=("-","--")[j],color=COLORS[(2,4)[j]],
                    label=f"vs {('static','shuffled')[j]} (n={len(x)})")
    ax.axvline(0,color=".4",linewidth=.8)
    ax.set(xlabel="Gated minus reference AP (percentage points)",ylabel="Fraction of supported scenes",ylim=(0,1.03))
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    fig.suptitle("nuScenes val · 150 scenes / 6,019 keyframes\n"
                 "Official full-view scores and custom frontal-sector dynamic metrics",fontsize=13)
    return fig,dict(raw_fraction_or_m=raw_data,arms=MAIN,exported_boxes_before_official_filter=box_counts,
                    dynamic_gt={a:int(by[a]["dynamic_gt"]) for a in MAIN},
                    dynamic_tp_strict_2m=tp_counts,per_scene_support=dist,
                    caption="NDS and mAP use official devkit. Sector ±15°, ≤50 m, GT speed ≥0.5 m/s. "
                    "Dynamic recall averages four matching radii. ATE is horizontal TP error at <2 m. "
                    "Each scene contributes one observation to the empirical distribution; undefined AP is excluded and counted.")


def shard_predictions(run, scene, tokens, arms, receipts, ev):
    folder = run/"scenes"/scene
    part = ev.json(folder/"receipt.json",receipts[scene])
    found={}
    for arm in arms:
        name=arm+".jsonl.gz"
        path=ev.check(folder/name,part["files"][name])
        with gzip.open(path,"rb") as f:
            for line,t in zip(f,part["sample_tokens"],strict=True):
                rec=json.loads(line)
                need(rec["sample_token"]==t,"Corrupt prediction order")
                if t in tokens:
                    found[arm,t]=rec["predictions"]
    need(len(found)==len(tokens)*len(arms),"Missing selected prediction")
    return found


def render_cases(args,ev,plt):
    # GT is opened only after confirming full scoring and inference provenance.
    from nuscenes import NuScenes
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.common.loaders import load_gt_of_sample_tokens, add_center_dist, filter_eval_boxes
    from nuscenes.eval.detection.data_classes import DetectionBox
    from nuscenes.eval.detection.constants import DETECTION_NAMES
    from nuscenes.utils.geometry_utils import transform_matrix
    from pyquaternion import Quaternion
    if __package__:
        from . import v5_score_sector as sector
    else:
        import v5_score_sector as sector
    report, lock, hashes=full_scores(args.scores,ev)
    ev.check(Path(sector.__file__),lock["source_sha256"]["v5_score_sector.py"])
    run=ev.json(args.run/"summary.json",lock["paired_summary_sha256"])
    need((run["scope"],run["completed"],run["clean_prediction_origin"])==("full",6019,"fresh_deterministic"),
         "Qualitative comparison requires completed deterministic paired predictions")
    table=ev.csv(args.scores/"scene_comparisons.csv",report["table_sha256"]["scene_comparisons.csv"])
    cls=arm_rows(args.scores,hashes,ev,MAIN[2],"sector/class_thresholds.csv")
    eligible={r["scene"] for r in cls if r["scene"]!="ALL" and r["stratum"]=="dynamic"
              and r["detection_name"] in VEHICLES and float(r["threshold_m"])==2 and int(r["gt"])>0}
    selected=scene_quantiles(table,eligible)
    groups={}
    for _,sc in selected:
        groups[sc]=ev.json(args.run/"scenes"/sc/"receipt.json",run["scene_sha256"][sc])["sample_tokens"]
    tokens=sum(groups.values(),[])
    ranges={c:np.inf for c in DETECTION_NAMES}
    inference_lock=ev.json(args.run/"lock.json",run["lock_sha256"])
    need(lock["paired_lock_sha256"]==run["lock_sha256"],"Score and prediction lock differ")
    for name in ("sample","scene","sample_data","ego_pose","calibrated_sensor","sample_annotation",
                 "category","attribute","instance","sensor"):
        ev.check(args.dataroot/"v1.0-trainval"/(name+".json"),inference_lock["sensor_table_sha256"].get(name))
    nusc=NuScenes(version="v1.0-trainval",dataroot=str(args.dataroot),verbose=False)
    gt=load_gt_of_sample_tokens(nusc,tokens,DetectionBox)
    add_center_dist(nusc,gt)
    filter_eval_boxes(nusc,gt,ranges,verbose=False)
    catalog={}
    for t in tokens:
        sample=nusc.get("sample",t)
        lidar=nusc.get("sample_data",sample["data"]["LIDAR_TOP"])
        pose=nusc.get("ego_pose",lidar["ego_pose_token"])
        ego=transform_matrix(pose["translation"],Quaternion(pose["rotation"]),inverse=True)
        catalog[t]=(sample,lidar,ego,sector.sector_items(gt[t],ego,True))
    counts=defaultdict(Counter)
    eligible_tokens={t for t,(_,_,_,items) in catalog.items()
                     if any(e["motion"]=="dynamic" for c in VEHICLES for e in items[c])}
    for arm in (MAIN[2],MAIN[3]):
        file="sector/matches.csv.gz"
        path=ev.check(args.scores/"arms"/arm/file,hashes[arm][file])
        with gzip.open(path,"rt",newline="") as stream:
            for r in csv.DictReader(stream):
                if (r["sample_token"] in eligible_tokens and float(r["threshold_m"])==2 and
                        r["class"] in VEHICLES and r["gt_motion"]=="dynamic"):
                    counts[arm][r["sample_token"]]+=1
    fig,axes=plt.subplots(3,4,figsize=(14,10),layout="constrained",sharex=True,sharey=True)
    result=[]
    for row,(delta,sc) in enumerate(selected):
        candidates=[(catalog[t][0]["timestamp"],t,counts[MAIN[3]][t]-counts[MAIN[2]][t])
                    for t in groups[sc] if t in eligible_tokens]
        times=[catalog[t][0]["timestamp"] for t in groups[sc]]
        token=typical_frame(candidates,(min(times)+max(times))/2)
        sample,lidar,ego,g=catalog[token]
        path=ev.check(args.dataroot/lidar["filename"])
        raw=np.fromfile(path,dtype="<f4").reshape(-1,5)
        cal=nusc.get("calibrated_sensor",lidar["calibrated_sensor_token"])
        mount=transform_matrix(cal["translation"],Quaternion(cal["rotation"]))
        context=raw[:,:3] @ mount[:3,:3].T + mount[:3,3]
        # Fixed 1 m display margin only. Boxes and scoring retain the 50 m sector rule.
        context=context[(context[:,0]>=-1)&(context[:,0]<=51)&(np.abs(context[:,1])<=15)]
        position=np.arange(0,51)
        predictions=shard_predictions(args.run,sc,{token},CASE_ARMS,run["scene_sha256"],ev)
        candidates_gt=[(c,i) for c in sorted(VEHICLES) for i in g[c]]
        n=sum(i["motion"]=="dynamic" for c,i in candidates_gt)
        def outline(ax,b,color,style,width):
            corners=footprint(b,ego)
            poly=corners[[0,1,2,3,0]]
            ax.plot(poly[:,0],poly[:,1],color=color,linestyle=style,linewidth=width)
            return corners[:,:2].tolist()
        details={}
        for col,arm in enumerate(CASE_ARMS):
            ax=axes[row,col]
            ax.scatter(context[:,0],context[:,1],s=.16,color=".67",linewidths=0,rasterized=True)
            for sign in (-1,1):
                ax.plot(position,sign*position*np.tan(np.deg2rad(15)),":",color=".4",lw=.7)
            # Official dataset loader applies bike-rack and point-count rules to both sets.
            pred=EvalBoxes.deserialize({token:predictions[arm,token]},DetectionBox)
            if pred[token]:
                add_center_dist(nusc,pred)
                filter_eval_boxes(nusc,pred,ranges,verbose=False)
            p=sector.sector_items(pred[token],ego,False)
            gt_shapes=[]
            for c,e in candidates_gt:
                if e["motion"]=="dynamic":
                    gt_shapes.append(dict(class_name=c,idx=e["idx"],
                                          xy=outline(ax,gt[token][e["idx"]],"#151515","-",1.55)))
            shapes=[]
            hits=0
            for c in sorted(VEHICLES):
                for record in sector.match_frame(g[c],p[c],2.):
                    hits+=record["gt_motion"]=="dynamic"
                    b=pred[token][record["pred_idx"]]
                    shapes.append(dict(class_name=c,score=b.detection_score,matched=record["gt_motion"],
                                       xy=outline(ax,b,"#9F3900","--",.85)))
            if arm in (MAIN[2],MAIN[3]):
                need(hits==counts[arm][token],"Replay differs from archived dynamic-vehicle matching")
            details[arm]=dict(dynamic_tp_2m=hits,sector_vehicle_predictions=shapes,dynamic_gt=gt_shapes)
            ax.set(xlim=(-1,51),ylim=(-15,15),aspect="equal",
                   title=f"{LABELS[col+1]} · matched {hits}/{n}")
            if col==0:
                ax.set_ylabel(sc+"\nlateral (m)")
            if row==2:
                ax.set_xlabel("forward (m)")
        result.append(dict(scene=sc, sample_token=token,timestamp=sample["timestamp"],scene_dynamic_ap_delta_pp=delta,
                           candidate_frames=len(candidates),frame_delta_distribution=[v for _,_,v in candidates],
                           current_lidar=lidar["filename"],current_lidar_points=len(raw),arms=details))
    fig.suptitle("Fixed-view keyframe LiDAR context · solid black: moving motor-vehicle GT · orange dashed: "
                 "all motor-vehicle predictions\nRows: lower, median and upper ranked scene-level gated−static "
                 "dynamic AP difference; matches use <2 m",fontsize=11)
    return fig,dict(cases=result,selection_rule=RULE,eligible_scenes=len(eligible),
                    vehicle_classes=sorted(VEHICLES),caption="All columns share the measured anchor sweep for visual "
                    "context. Prediction outlines include all scores. Only moving motor-vehicle GT is drawn; "
                    "statically matched predictions can also appear. See per-box evidence for their actual matches.")


def fp16_checks(score):
    registration=score.get("numeric_preregistration","not_assessed")
    numeric=score.get("numerical_assessment",{}).get("trt_fp16",dict(
        status="not_assessed",measurement_status="not_assessed",threshold_status="not_assessed"))
    measurement,threshold=numeric["measurement_status"],numeric["threshold_status"]
    need(registration in ("registered","not_registered","not_assessed") and
         measurement in ("measured","not_assessed") and threshold in ("within_threshold","outside_threshold","not_assessed"),
         "Unrecognized FP16 raw-output assessment")
    expected_status=("measured" if threshold=="not_assessed" else threshold) if measurement=="measured" else "not_assessed"
    need(numeric["status"]==expected_status and
         (threshold=="not_assessed" or (registration=="registered" and measurement=="measured")),
         "Inconsistent FP16 raw-output threshold receipt")
    eq=score.get("fp16_map_equivalence",dict(status="not_assessed",measurement_status="not_assessed",
                                            signed_delta_pp=None,absolute_delta_pp=None,tolerance_pp=.2))
    need(eq["tolerance_pp"]==.2,"Unexpected engineering mAP tolerance")
    if eq["measurement_status"]=="measured":
        scores=score["scores_fraction"]
        d=100*(Decimal(str(scores["trt_fp16"]["mAP"]))-Decimal(str(scores["pytorch_fp32"]["mAP"])))
        status="within_threshold" if abs(d)<Decimal("0.2") else "outside_threshold"
        need(eq["status"]==status and eq["signed_delta_pp"]==float(d) and eq["absolute_delta_pp"]==float(abs(d)),
             "FP16 mAP tolerance receipt differs from the signed measured change")
        detail=f"FP16 minus PyTorch = {float(d):+.6g} pp, |Δ| = {float(abs(d)):.6g} pp"
    else:
        need(eq["measurement_status"]=="not_assessed" and eq["status"]=="not_assessed" and
             eq["signed_delta_pp"] is None and eq["absolute_delta_pp"] is None,"Invalid pending mAP receipt")
        detail="signed and absolute change unassessed"
    wording={"within_threshold":"WITHIN LIMIT","outside_threshold":"OUTSIDE LIMIT","not_assessed":"NOT ASSESSED"}
    numeric_line=f"FP16 head numerics: {measurement.replace('_',' ')}; threshold {wording[threshold]} ({registration.replace('_',' ')})"
    map_line=f"Subset mAP engineering tolerance |Δ| < 0.2 pp: {wording[eq['status']]} · {detail}"
    return dict(numerical_assessment=numeric,numeric_preregistration=registration,
                map_equivalence=eq,numerics_label=numeric_line,map_label=map_line)


def render_deployment(args,ev,plt):
    missing=[]
    if not args.accuracy or not (args.accuracy/"receipt.json").is_file():
        missing.append("completed subset mAP/NDS accuracy receipt")
    if len(args.timing)!=3:
        missing.append("three separately completed backend timing directories")
    missing.extend(str(p/"receipt.json") for p in args.timing if not (p/"receipt.json").is_file())
    if missing:
        return None,dict(missing=missing,fp16_checks=fp16_checks({}),caption="Deployment results are pending.")
    score=ev.json(args.accuracy/"receipt.json")
    timing=[ev.json(p/"receipt.json") for p in args.timing]
    if score.get("status")!="completed" or any(r.get("status")!="completed" for r in timing):
        return None,dict(accuracy_status=score.get("status"),timing_statuses=[r.get("status") for r in timing],
                         fp16_checks=fp16_checks(score),
                         caption="Incomplete deployment evidence; latency/accuracy figure withheld.")
    need(score["command"]=="score" and score["frames"]>=500 and score["scenes"]>0,"Invalid fixed subset scores")
    for r in timing:
        need((r["command"],r["warmup"],r["measured"])==("benchmark",20,200),"Timing protocol mismatch")
        for key in ("subset_sha256","paired_sha256","paired_scores_sha256","paired_score_lock_sha256",
                    "evaluation_data_sha256","onnx_sha256","gpu","sm"):
            need(r[key]==score[key],f"Deployment comparison differs on {key}")
    by={r["backend"]:(p,r) for r,p in zip(timing,args.timing,strict=True)}
    need(set(by)==set(BACKENDS),"Missing a backend or duplicate run")
    rows={}
    frame_order=None
    for backend in BACKENDS:
        folder,r=by[backend]
        raw=ev.json(args.accuracy/backend/"metrics_summary.json")
        v=score["scores_fraction"][backend]
        need(v==dict(mAP=raw["mean_ap"],NDS=raw["nd_score"]) and all(0<=x<=1 for x in v.values()),
             "Deployment score differs from official raw metric")
        row=dict(**v)
        for step in ("dense","end_to_end"):
            samples=ev.csv(folder/(step+"_timing.csv"))
            need([int(s["index"]) for s in samples]==list(range(20,220)),"Incomplete timing samples")
            wall=np.array([float(s["wall_ms"]) for s in samples])
            need(np.isfinite(wall).all() and min(wall)>0,"Nonpositive or nonfinite timing samples")
            quant=np.percentile(wall,[50,95])
            stored=r[step]["wall"]
            need(np.allclose(quant,[stored["p50"],stored["p95"]],rtol=1e-10,atol=1e-9),
                 "Wall times disagree with raw CSV")
            row[step]={"p50":float(quant[0]),"p95":float(quant[1])}
            if step=="end_to_end":
                order=[s["sample_token"] for s in samples]
                need(len(set(order))==200 and (frame_order is None or order==frame_order),
                     "Incomparable deployment timing keyframes")
                frame_order=order
        rows[backend]=row
    checks=fp16_checks(score)
    fig,axes=plt.subplots(1,3,figsize=(13,5.2),layout="constrained")
    p=np.arange(3)
    for ax,step,title in zip(axes[:2],("dense","end_to_end"),("Dense on resident BEV","Read to global boxes")):
        for shift,key,color,hatch in ((-.18,"p50","#006F91",""),(.18,"p95","#A04000","//")):
            ax.bar(p+shift,[rows[b][step][key] for b in BACKENDS],width=.34,color=color,hatch=hatch,label=key.upper())
        ax.set(title=title,ylabel="Synchronized wall time (ms)",ylim=(0,None))
        ax.legend()
    ax=axes[2]
    for shift,key,color,hatch in ((-.18,"mAP","#006F91",""),(.18,"NDS","#A04000","//")):
        ax.bar(p+shift,[100*rows[b][key] for b in BACKENDS],width=.34,color=color,hatch=hatch,label=key)
    ax.set(title=f"{score['frames']} frames / {score['scenes']} scenes",ylabel="Subset devkit score (%)",ylim=(0,100))
    ax.legend()
    for ax in axes:
        ax.set_xticks(p,["PyTorch\nFP32","TensorRT\nFP32","TensorRT\nFP16"])
        ax.grid(axis="y",alpha=.2)
    fig.suptitle(f"{score['gpu']} · dense deployment and end-to-end inference · 20 warm-up + 200 timed calls\n"
                 f"{checks['numerics_label']}\n{checks['map_label']}",fontsize=11)
    return fig,dict(backend_results=rows,paired_summary_sha256=score["paired_sha256"],
                    subset_sha256=score["subset_sha256"],gpu=score["gpu"],sm=score["sm"],
                    frames=score["frames"],scenes=score["scenes"],timed_frames=frame_order,fp16_checks=checks,
                    caption="Wall time includes synchronized GPU completion. Dense repeats one resident BEV. "
                    "End-to-end includes raw sweep reads, preprocessing, decoding and global boxes with unrestricted OS cache. "
                    "Detection scores use a fixed whole-scene subset and official devkit arithmetic. "
                    + checks["numerics_label"]+". "+checks["map_label"]+".")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for command in FILES:
        p=sub.add_parser(command)
        p.add_argument("--output",type=Path,required=True,help="Fresh directory for this figure and source manifest")
        if command in ("main","cases"):
            p.add_argument("--scores",type=Path,required=True)
        if command=="cases":
            p.add_argument("--dataroot",type=Path,required=True)
            p.add_argument("--run",type=Path,required=True,help="Completed paired inference shards")
        if command=="deployment":
            p.add_argument("--accuracy",type=Path,help="Completed deployment score directory")
            p.add_argument("--timing",type=Path,nargs="*",default=[],help="Three completed benchmark directories")
    args=parser.parse_args(argv)
    args.output.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    ev=Evidence()
    status=dict(status="failed",command=args.command,runner_sha256=sha(Path(__file__)),
                matplotlib=matplotlib.__version__,numpy=np.__version__,sources_sha256=ev.sources)
    try:
        with plt.rc_context({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                             "figure.facecolor":"white","axes.facecolor":"white","font.size":9}):
            fig,details={"main":render_main,"cases":render_cases,"deployment":render_deployment}[args.command](args,ev,plt)
            save_json(args.output/"figure_data.json",details)
            if fig is None:
                status.update(status="missing_evidence",reason=details["caption"])
                return 2
            path=args.output/FILES[args.command]
            fig.savefig(path,dpi=210,facecolor="white",transparent=False)
            plt.close(fig)
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                dims=list(im.size)
            status.update(status="rendered",figure=path.name,sha256=sha(path),pixel_size=dims,dpi=210,
                          caption=details["caption"],figure_data_sha256=sha(args.output/"figure_data.json"))
            return 0
    except FileNotFoundError as exc:
        status.update(status="missing_evidence",reason=str(exc))
        return 2
    except Exception as exc:
        status["reason"]=f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_json(args.output/"figure_status.json",status)


if __name__=="__main__":
    sys.exit(main())
