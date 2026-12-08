"""Evaluate frozen CenterPoint on the single-scan, equal-budget recovery protocol."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/"src"),str(REPO/"scripts")]
import v5_centerpoint_smoke as frozen
from v5_fullval_clean import FullIndex
from v5_paired_detector import deterministic_torch
from perception_lab.world_model.full_detector_input import FORMAT, read_detector_input

PCDET_COMMIT="2cb28fd7614331094f5f93f991535f5c3ca34e1a"


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def publish_exclusive(temp, destination):
    # The temp file is closed and on the destination volume. Windows rename also
    # works on exFAT and fails if another publisher already created destination.
    if os.name == "nt":
        os.rename(temp, destination)
    else:
        os.link(temp, destination)


def save_new(path, obj):
    """Atomic, exclusive JSON publication; resume keeps previously completed scenes."""
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False,encoding="utf8") as f:
        tmp=Path(f.name)
        try:
            json.dump(obj,f,allow_nan=False,separators=(",",":"))
            f.close()
            publish_exclusive(tmp,path)
        finally:
            f.close()
            tmp.unlink(missing_ok=True)


def load(path):
    return json.loads(path.read_bytes())


def csv_new_or_identical(path, rows):
    """Resume after a crash without publishing a partially written CSV."""
    columns=list(rows[0])
    if not path.exists():
        with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False,encoding="utf8",newline="") as f:
            tmp=Path(f.name)
            try:
                writer=csv.DictWriter(f,fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
                f.close()
                try:
                    publish_exclusive(tmp,path)
                except FileExistsError:
                    # A competing writer may have published the same CSV. Verify it below.
                    pass
            finally:
                f.close()
                tmp.unlink(missing_ok=True)
    with path.open(encoding="utf8",newline="") as stream:
        actual=list(csv.DictReader(stream))
    if actual != [{k:"" if v is None else str(v) for k,v in item.items()} for item in rows]:
        raise ValueError(f"Saved CSV differs from the checked records: {path.name}")


def modalities(method):
    # Flags describe every modality contributing to recovery and subsequent detection.
    m=re.fullmatch(r"(M1|M7|T1|T2|T3)_seed_[0-9]+",method)
    family=m.group(1) if m else method.removesuffix("_matched")
    if family not in ("static","gated","shuffle","M1","M7","T1","T2","T3"):
        raise ValueError(f"Unregistered method {method}")
    return {**frozen.SENSOR_FLAGS,"use_camera":family in ("M7","T2","T3"),
            "use_radar":family in ("gated","shuffle","M7","T2","T3") or method.endswith("_matched")}


def input_matrix(rows, roster, methods, budgets):
    if "static" not in methods or len(set(methods))!=len(methods) or set(budgets)!={512,1024} or len(budgets)!=2:
        raise ValueError("Expected declared unique methods and both fixed budgets")
    matrix={(m,b):{} for m in methods for b in budgets}
    for r in rows:
        pair=(r["arm"],int(r["budget"]))
        token=r["sample_token"]
        if pair not in matrix or token in matrix[pair] or token not in roster:
            raise ValueError("Unexpected method, budget or duplicate sample")
        if (r["split"]!="val" or r["dataset_version"]!=frozen.VERSION or r["format"]!=FORMAT
                or (r["scene"],r["anchor_lidar_token"])!=roster[token]):
            raise ValueError("Wrong split, sensor, scene or reference frame in detector input")
        modalities(r["arm"])
        if r["status"]=="ok":
            if not r["relative_path"] or not r["visible_path"] or not re.fullmatch("[0-9a-f]{64}",r["sha256"]):
                raise ValueError("Missing input recipe for successful row")
        elif (r["status"]!="fallback_visible_only" or not r["reason"] or r["relative_path"] or r["donor_sha256"]
                or not r["visible_path"] or int(r["points"])<=0 or not re.fullmatch("[0-9a-f]{64}",r["sha256"])):
            raise ValueError("Recovery fallback must preserve and score the actual remaining scan")
        matrix[pair][token]=r
    if any(set(frames)!=set(roster) for frames in matrix.values()):
        raise ValueError("Every method and budget must account for every official frame")
    return matrix


def setup(args,index,torch):
    import pcdet
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
    from pcdet.models import build_network

    tools=args.tools_dir.resolve(strict=True)
    if tools.parent/"pcdet" != Path(pcdet.__file__).resolve().parent:
        raise ValueError("Installed OpenPCDet and configuration checkout differ")
    def git(*flags):
        return subprocess.check_output(["git","-C",str(tools.parent),*flags],text=True).strip()
    if git("rev-parse","HEAD")!=PCDET_COMMIT or git("diff","HEAD","--name-only","--","pcdet","tools/cfgs"):
        raise ValueError("Expected the frozen OpenPCDet source without tracked modifications")
    config=tools/frozen.PILLAR_CONFIG
    hashes=[(config,frozen.PILLAR_CONFIG_SHA256),(tools/"cfgs/dataset_configs/nuscenes_dataset.yaml",frozen.BASE_CONFIG_SHA256),
            (args.checkpoint,frozen.PILLAR_WEIGHT_SHA256)]
    for p,h in hashes:
        if frozen.sha256(p)!=h:
            raise ValueError(f"Changed frozen artifact {p.name}")
    cwd=Path.cwd()
    try:
        os.chdir(tools)
        cfg=cfg_from_yaml_file(str(config),EasyDict())
    finally:
        os.chdir(cwd)
    config_digest=digest(cfg)
    cfg.DATA_CONFIG.INFO_PATH.test=[]
    data=NuScenesDataset(cfg.DATA_CONFIG,cfg.CLASS_NAMES,training=False,root_path=index.root,logger=logging.getLogger("full.detector"))
    data.root_path=index.root
    with patch.object(np,"int",int,create=True):
        net=build_network(cfg.MODEL,len(cfg.CLASS_NAMES),data)
    audit=frozen.audit_weights(net,torch.load(args.checkpoint,map_location="cpu",weights_only=True)["model_state"])
    if not audit["valid"]:
        raise ValueError("Incomplete or mismatched checkpoint load")
    identity=dict(commit=PCDET_COMMIT,weights=frozen.PILLAR_WEIGHT_SHA256,config=frozen.PILLAR_CONFIG_SHA256,
                  base_config=frozen.BASE_CONFIG_SHA256,resolved_config=config_digest,model_state=digest(audit),
                  cuda_extensions={p.relative_to(tools.parent).as_posix():frozen.sha256(p) for p in (tools.parent/"pcdet").rglob("*.so")},
                  torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    return net.cuda().eval(),data,cfg.CLASS_NAMES,identity


def forward(torch,net,data,names,index,points,token):
    from pcdet.models import load_data_to_gpu
    from pcdet.datasets.nuscenes.nuscenes_utils import transform_det_annos_to_nusc_annos
    seed=frozen.seed_for_token(token,20261205)
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
    ref=index.get("sample",token)["data"]["LIDAR_TOP"]
    data.infos=[{"token":token,"lidar_path":index.get("sample_data",ref)["filename"]}]
    # Only the stack provider changes. Upstream preprocessing, detector, NMS and export still run.
    with patch.object(data,"get_lidar_with_sweeps",return_value=points.copy()) as reader:
        item=data[0]
        reader.assert_called_once()
    if item["metadata"]["token"]!=token:raise ValueError("Official reader returned the wrong token")
    batch=data.collate_batch([item])
    load_data_to_gpu(batch)
    raw,_=net(batch)
    ann=data.generate_prediction_dicts(batch,raw,names)
    boxes=transform_det_annos_to_nusc_annos(ann,index)["results"][token]
    if len(boxes)>500 or any(b["sample_token"]!=token for b in boxes):
        raise ValueError("Invalid official-format boxes")
    digest(boxes)
    return boxes


def infer(args):
    torch=deterministic_torch()
    from nuscenes.utils.splits import val
    index=FullIndex(args.root,args.root/frozen.VERSION,val)
    expected={t:(s,index.get("sample",t)["data"]["LIDAR_TOP"]) for s,seq in index.scenes.items() for t in seq}
    protocol=load(args.recovery/"protocol.json")
    if (protocol["split"]!="val" or protocol["evaluated_frames"]!=6019 or protocol["full_roster_frames"]!=6019
            or protocol["scene"] is not None):
        raise ValueError("Only a complete official-val source ledger is eligible")
    with (args.recovery/"detector_inputs.csv").open(encoding="utf8",newline="") as f:
        matrix=input_matrix(csv.DictReader(f),expected,protocol["methods"],protocol["budgets"])
    net,data,names,environment=setup(args,index,torch)
    source={p.name:frozen.sha256(p) for p in (Path(__file__),REPO/"src/perception_lab/world_model/full_detector_input.py",
            REPO/"scripts/v5_paired_detector.py",REPO/"scripts/v5_fullval_clean.py",REPO/"scripts/v5_centerpoint_smoke.py")}
    run=dict(environment=environment,code=source,input_manifest=frozen.sha256(args.recovery/"detector_inputs.csv"),
             recovery_protocol=frozen.sha256(args.recovery/"protocol.json"),smoke_frames=args.smoke_frames,
             detector_input="visible original current scan + registered recovered donors; all dt=0",
             format=FORMAT,methods=protocol["methods"],budgets=protocol["budgets"],seed=20261205)
    record=args.output/"inference_protocol.json"
    if record.exists():
        if load(record)!=run:raise ValueError("Cannot resume with altered inference lineage")
    else:save_new(record,run)
    tokens=list(expected)[:args.smoke_frames] if args.smoke_frames else list(expected)
    subsets=defaultdict(list)
    for token in tokens: subsets[expected[token][0]].append(token)
    with torch.inference_mode():
        for (method,budget),frames in matrix.items():
            directory=args.output/f"{method}__{budget}"
            probed=False
            for scene,scene_tokens in subsets.items():
                shard=directory/"scenes"/(scene+".json")
                if shard.exists():
                    check_shard(load(shard),digest(run),scene_tokens,method,budget)
                    continue
                space=shutil.disk_usage(args.output)
                if space.used/space.total>=.90:
                    raise OSError("Detector output disk reached 90% utilization; existing complete scenes are reusable")
                records=[]
                for token in scene_tokens:
                    r=frames[token]
                    item=dict(sample_token=token,scene=scene,arm=method,budget=budget,source_sha256=r["sha256"],
                              status=r["status"],reason=r["reason"],points=int(r["points"]),boxes=[])
                    if r["status"] in ("ok","fallback_visible_only"):
                        # Provenance errors invalidate the protocol and must never be treated as ordinary missed detections.
                        points=read_detector_input(args.recovery,r)
                        try:
                            torch.cuda.synchronize(); start=perf_counter()
                            boxes=forward(torch,net,data,names,index,points,token)
                            torch.cuda.synchronize()
                            item["inference_ms"]=(perf_counter()-start)*1000
                        except RuntimeError as exc:
                            item.update(status="inference_error",reason=f"{type(exc).__name__}: {exc}",source_status=r["status"])
                            if isinstance(exc,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
                        else:
                            if not probed:
                                if digest(forward(torch,net,data,names,index,points,token))!=digest(boxes):
                                    raise RuntimeError(f"Same-input repeat differs for {token}")
                                probed=True
                            item["boxes"]=boxes
                    records.append(item)
                save_new(shard,dict(protocol=digest(run),records=records,records_sha256=digest(records)))
                print(f"{method} budget={budget} scene={scene} frames={len(records)} "
                      f"status={dict(Counter(r['status'] for r in records))}",flush=True)
            save_prediction_export(directory,digest(run),method,budget,subsets)


def check_shard(blob,identity,tokens,arm,budget):
    rows=blob["records"]
    if (blob["protocol"]!=identity or blob["records_sha256"]!=digest(rows)
            or [r["sample_token"] for r in rows]!=list(tokens)
            or any(r["arm"]!=arm or r["budget"]!=budget for r in rows)):
        raise ValueError("Prediction shard identity, contents or frame order mismatch")
    return rows


def save_prediction_export(directory,identity,arm,budget,subsets):
    results={}; ledger=[]
    for scene,seq in subsets.items():
        for item in check_shard(load(directory/"scenes"/(scene+".json")),identity,seq,arm,budget):
            if item["status"]=="inference_error" and item["boxes"]:raise ValueError("Failed rows cannot contain predictions")
            results[item["sample_token"]]=item["boxes"]
            ledger.append({k:item[k] for k in ("scene","sample_token","status","reason","points","source_sha256")} |
                          dict(source_status=item.get("source_status",item["status"]),boxes=len(item["boxes"]),
                               inference_ms=item.get("inference_ms")))
    prediction=directory/"predictions.json"
    record=directory/"inference_receipt.json"
    obj=dict(meta=modalities(arm),results=results)
    if prediction.exists():
        if load(prediction)!=obj:raise ValueError("Saved prediction differs from checked shards")
    else:save_new(prediction,obj)
    csvpath=directory/"frames.csv"
    csv_new_or_identical(csvpath,ledger)
    receipt=dict(method=arm,budget=budget,protocol=identity,frames=len(ledger),scenes=len(subsets),
                 status=dict(Counter(r["status"] for r in ledger)),prediction_sha256=frozen.sha256(prediction),
                 frames_sha256=frozen.sha256(csvpath))
    if not record.exists():
        save_new(record,receipt)
    elif load(record)!=receipt:
        raise ValueError("Saved inference receipt differs from checked shards")


def compare_smoke(args):
    smoke=load(args.smoke/"inference_protocol.json")
    full=load(args.inference/"inference_protocol.json")
    if smoke.get("smoke_frames")!=100 or full.get("smoke_frames")!=0 or smoke!={**full,"smoke_frames":100}:
        raise ValueError("Expected the same frozen lineage in separate 100-frame and full processes")
    results=[]
    for arm in full["methods"]:
        for budget in full["budgets"]:
            key=f"{arm}__{budget}"
            hashes={}
            predictions=[]
            for role,root in (("smoke",args.smoke),("full",args.inference)):
                path=root/key/"predictions.json"
                receipt=load(root/key/"inference_receipt.json")
                hashes[role]=frozen.sha256(path)
                expected=100 if role=="smoke" else 6019
                if (receipt["prediction_sha256"]!=hashes[role] or receipt["frames"]!=expected
                        or (role=="smoke" and receipt["status"].get("inference_error",0))):
                    raise ValueError("Smoke or full prediction receipt mismatch")
                predictions.append(load(path))
            small,large=predictions
            rows=small["results"]
            if (len(rows)!=100 or small["meta"]!=large["meta"] or set(rows)-large["results"].keys()
                    or any(rows[token]!=large["results"][token] for token in rows)):
                raise ValueError(f"Independent smoke/full prediction differs for {key}")
            results.append(dict(method=arm,budget=budget,identical_samples=100,**hashes))
    obj=dict(protocol=digest(full),comparisons=results,passed=True)
    if args.output.exists():
        if load(args.output)!=obj:raise ValueError("Existing overlap receipt is inconsistent")
    else:
        save_new(args.output,obj)


SECTOR_METRICS = (("mean_ap", "pp", 100), ("recall_mean_threshold", "pp", 100), ("ate_at_2m", "m", 1))
SCENE_DRAWS = 10_000
SCENE_SEED = 20261207


def sector_scene_bootstrap(arm, budget, scenes, reference):
    """Equal-scene paired differences for the custom dynamic sector against static."""
    if not scenes or set(scenes) != set(reference):
        raise ValueError("Candidate and static reference must account for the same scene roster")
    rows = []
    for metric, unit, scale in SECTOR_METRICS:
        values, missing_candidate, missing_reference = [], [], []
        for scene in sorted(scenes):
            candidate_row, reference_row = scenes[scene], reference[scene]
            if int(candidate_row["frames"]) != int(reference_row["frames"]):
                raise ValueError(f"Different frame counts for paired scene {scene}")
            a, b = candidate_row[metric], reference_row[metric]
            if a in ("", None):
                missing_candidate.append(scene)
            if b in ("", None):
                missing_reference.append(scene)
            if a not in ("", None) and b not in ("", None):
                pair = np.asarray([a, b], dtype=np.float64)
                if not np.isfinite(pair).all() or np.any(pair < 0) or (unit == "pp" and np.any(pair > 1)):
                    raise ValueError(f"Invalid {metric} in scene {scene}")
                values.append(scale * (pair[0] - pair[1]))
        delta = np.asarray(values, dtype=np.float64)
        n = len(delta)
        lower = upper = None
        if n >= 2:
            # A single resampled scene index selects the paired candidate/static difference.
            rng = np.random.default_rng(SCENE_SEED)
            means = np.empty(SCENE_DRAWS, dtype=np.float64)
            for start in range(0, SCENE_DRAWS, 500):
                draws = rng.integers(n, size=(min(500, SCENE_DRAWS-start), n))
                means[start:start + len(draws)] = delta[draws].mean(axis=1)
            lower, upper = map(float, np.percentile(means, [2.5, 97.5], method="linear"))
        omitted = sorted(set(missing_candidate) | set(missing_reference))
        rows.append(dict(method=arm, reference="static", budget=budget, metric=metric, delta_unit=unit,
                         scope="custom_dynamic_sector_equal_scene_candidate_minus_static",
                         total_scenes=len(scenes), paired_scenes=n, missing_scenes=len(omitted),
                         missing_scene_names="|".join(omitted), candidate_missing="|".join(missing_candidate),
                         static_missing="|".join(missing_reference), mean_delta=float(delta.mean()) if n else None,
                         ci95_lower=lower, ci95_upper=upper, bootstrap_seed=SCENE_SEED,
                         planned_draws=SCENE_DRAWS, executed_draws=SCENE_DRAWS if n >= 2 else 0,
                         interval="paired_scene_percentile_95" if n >= 2 else "fewer_than_two_paired_scenes"))
    return rows


def score(args):
    from nuscenes.utils.splits import val
    import v5_score_sector as sector
    from v5_score_fullval import official_eval,compact_metrics,expected_tokens
    run=load(args.inference/"inference_protocol.json")
    if run["smoke_frames"]:raise ValueError("Smoke subsets cannot produce Full validation metrics")
    overlap=load(args.overlap)
    if overlap.get("passed") is not True or overlap.get("protocol")!=digest(run):
        raise ValueError("No matching independent smoke/full overlap gate")
    overlap_records={(r["method"],r["budget"]):r for r in overlap["comparisons"]}
    expected=expected_tokens(args.root/frozen.VERSION,val)
    identity=digest(run)
    paired=[]
    for method in run["methods"]:
        for budget in run["budgets"]:
            directory=args.inference/f"{method}__{budget}"
            receipt=load(directory/"inference_receipt.json")
            path=directory/"predictions.json"
            if (receipt["protocol"]!=identity or receipt["method"]!=method or receipt["budget"]!=budget or
                    receipt["frames"]!=6019 or receipt["scenes"]!=150 or receipt["prediction_sha256"]!=frozen.sha256(path) or
                    receipt["frames_sha256"]!=frozen.sha256(directory/"frames.csv") or
                    overlap_records[method,budget]["identical_samples"]!=100 or
                    overlap_records[method,budget]["full"]!=receipt["prediction_sha256"]):
                raise ValueError("Incomplete detector lineage or changed predictions")
            obj=load(path)
            if set(obj["results"])!=set(expected) or obj["meta"]!=modalities(method):
                raise ValueError("Full sample or sensor declaration mismatch")
            if receipt["status"].get("inference_error",0)==6019:
                raise ValueError("Every detector frame failed; official evaluation cannot proceed")
            dst=args.output/directory.name
            score_id=dict(source=receipt["prediction_sha256"],protocol=identity,
                          code={p.name:frozen.sha256(p) for p in (Path(__file__),Path(sector.__file__),REPO/"scripts/v5_score_fullval.py")})
            final=dst/"summary.json"
            if final.exists():
                result=load(final)
                if result["score_identity"]!=score_id:raise ValueError("Saved score belongs to another run")
            else:
                dst.mkdir(exist_ok=True,parents=True)
                # Incomplete attempts are preserved; only publish a summary after both metrics finish.
                attempt=Path(tempfile.mkdtemp(prefix="attempt_",dir=dst))
                official_eval(args.root,path,attempt/"official")
                sector.run(args.root,path,attempt/"sector")
                metrics=compact_metrics(load(attempt/"official/metrics_summary.json"))
                sect=load(attempt/"sector/sector_metrics.json")
                dyn=next(r for r in sect["metrics"] if r["stratum"]=="dynamic")
                with (directory/"frames.csv").open(encoding="utf8",newline="") as f:
                    latencies=[float(r["inference_ms"]) for r in csv.DictReader(f) if r["inference_ms"]]
                if not latencies:raise ValueError("No successful detector inference; scores are invalid")
                result=dict(score_identity=score_id,method=method,budget=budget,frames=6019,scenes=150,
                    status=receipt["status"],official=metrics["official_fractions"],tp=metrics["official_tp_errors"],
                    class_ap=metrics["class_ap_fraction"],dynamic=dyn,files=attempt.name,
                    detector_ms={k:float(v) for k,v in zip(("mean","median","p95"),
                                 (np.mean(latencies),np.median(latencies),np.percentile(latencies,95)))})
                save_new(final,result)
            paired.append(result)
    bundle=args.output/"all_methods.json"
    if not bundle.exists():save_new(bundle,paired)
    elif load(bundle)!=paired:raise ValueError("Existing result table differs from the individual scores")
    baseline={r["budget"]:r for r in paired if r["method"]=="static"}
    table=[]
    for r in paired:
        b=baseline[r["budget"]]
        def delta(k):
            return None if r["dynamic"][k] is None or b["dynamic"][k] is None else r["dynamic"][k]-b["dynamic"][k]
        ap=delta("mean_ap"); recall=delta("recall_mean_threshold")
        table.append(dict(method=r["method"],budget=r["budget"],frames=r["frames"],**r["official"],**r["tp"],
            dynamic_AP=r["dynamic"]["mean_ap"],dynamic_recall=r["dynamic"]["recall_mean_threshold"],
            dynamic_ATE=r["dynamic"]["ate_at_2m"],delta_mAP_vs_static_pp=100*(r["official"]["mAP"]-b["official"]["mAP"]),
            delta_NDS_vs_static_pp=100*(r["official"]["NDS"]-b["official"]["NDS"]),delta_dynamic_AP_pp=None if ap is None else 100*ap,
            delta_dynamic_recall_pp=None if recall is None else 100*recall,delta_dynamic_ATE_m=delta("ate_at_2m"),
            fallbacks=r["status"].get("fallback_visible_only",0),failures=r["status"].get("inference_error",0),
            **{"detector_ms_"+k:v for k,v in r["detector_ms"].items()}))
    csv_new_or_identical(args.output/"metrics_and_paired_differences.csv",table)
    per_scene={}
    for result in paired:
        key=(result["method"],result["budget"])
        path=args.output/f"{key[0]}__{key[1]}"/result["files"]/"sector"/"scene_metrics.csv"
        with path.open(encoding="utf8",newline="") as f:
            per_scene[key]={r["scene"]:r for r in csv.DictReader(f) if r["stratum"]=="dynamic"}
        if len(per_scene[key])!=150:
            raise ValueError("Missing dynamic-sector scene record")
    scene_differences=[]
    scene_intervals=[]
    for (arm,budget),scenes in per_scene.items():
        scene_intervals.extend(sector_scene_bootstrap(arm,budget,scenes,per_scene["static",budget]))
        for scene,r in sorted(scenes.items()):
            reference=per_scene["static",budget][scene]
            item=dict(method=arm,budget=budget,scene=scene,frames=r["frames"])
            for name,_,unit_scale in SECTOR_METRICS:
                item[name]=r[name]
                item["static_"+name]=reference[name]
                item["delta_"+name+("_m" if unit_scale==1 else "_pp")]=(
                    unit_scale*(float(r[name])-float(reference[name])) if r[name] and reference[name] else None)
            scene_differences.append(item)
    csv_new_or_identical(args.output/"per_scene_dynamic_differences.csv",scene_differences)
    csv_new_or_identical(args.output/"dynamic_sector_scene_bootstrap.csv",scene_intervals)


def prepare_maps(args):
    import v5_archive_members as archives
    from PIL import Image
    maps=load(args.root/frozen.VERSION/"map.json")
    names=sorted({r["filename"] for r in maps})
    if not names or any(not k.startswith("maps/") or not archives.allowed(k) for k in names):
        raise ValueError("Invalid required map list in official metadata")
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"requested.csv").open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f); writer.writerow(["relative_filename"]);writer.writerows([[k] for k in names])
    status=archives.main(["--manifest",str(args.output/"requested.csv"),"--archives",str(args.archive),
                          "--report-dir",str(args.output/"verification"),"--extract-to",str(args.root)])
    if status not in (0,None):raise RuntimeError("Official map extraction failed; inspect the archive report")
    hashes={}
    for name in names:
        with Image.open(args.root/name) as im:
            if im.format!="PNG":raise ValueError("Invalid official map format")
            im.verify()
        hashes[name]=frozen.sha256(args.root/name)
    save_new(args.output/"map_hashes.json",hashes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    p=modes.add_parser("infer")
    for name in ("root","output","recovery","checkpoint","tools-dir"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--smoke-frames",default=0,type=int,choices=range(101),metavar="0..100")
    p=modes.add_parser("score")
    for name in ("root","output","inference","overlap"):p.add_argument("--"+name,type=Path,required=True)
    p=modes.add_parser("compare-smoke")
    for name in ("smoke","output","inference"):p.add_argument("--"+name,type=Path,required=True)
    p=modes.add_parser("prepare-maps")
    for name in ("root","output","archive"):p.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    for k,v in vars(args).items():
        if isinstance(v,Path):setattr(args,k,v.resolve())
    {"infer":infer,"score":score,"prepare-maps":prepare_maps,"compare-smoke":compare_smoke}[args.mode](args)


if __name__=="__main__":
    main()
