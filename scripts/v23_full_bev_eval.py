"""Score frozen CNNs or fixed BEV controls, keeping inference separate from offline truth."""
import argparse
from copy import copy
from pathlib import Path
import json
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from mini_train import BASELINES, Evaluation, baseline_prediction, probabilities, stack, statistics, synchronize
from train_v23_full import sha
from v23_full_admission import read_admission
from perception_lab.world_model.full_training_data import FullDataset
from perception_lab.world_model.mini_model import GROUPS, MiniWorldModel

TRANSFORMERS=("T1","T2","T3")
LEARNED=(*GROUPS,*TRANSFORMERS)


def inference_sources():
    source=ROOT/"src/perception_lab/world_model"
    files=[source/"mini_model.py", source/"full_training_data.py", Path(__file__).with_name("mini_train.py"),
           Path(__file__).with_name("v23_full_batch_eval.py"),Path(__file__).with_name("v23_full_scene_metrics.py")]
    for directory,name in ((source,"v24_model.py"),(source,"v24_attention.py"),(source,"full_motion_prior.py"),
                           (source,"full_recovery.py"),(Path(__file__).parent,"v24_full_inputs.py"),
                           (Path(__file__).parent,"v23_full_motion_prior.py")):
        files.append(directory/name)
    return {p.name:sha(p) for p in files}


def load_model_views(method,weights,device,dataset,*,spatial=True,temporal=True,intervention="clean"):
    if method in TRANSFORMERS:
        from v24_full_inputs import TransformerDataset
        from perception_lab.world_model.v24_model import FullTransformer
        model=FullTransformer(method,spatial=spatial,temporal=temporal)
        physical=intervention if intervention not in ("history_off","quality_off") else "clean"
        view=TransformerDataset.from_base(dataset,method,intervention=physical)
    else:
        model=MiniWorldModel(method)
        view=copy(dataset)
        view.group=method
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    return model.to(device).eval(),view


def sensor_control(inputs,intervention):
    """Frozen-weight evidence removal. Work on copies shared by neither input branch."""
    if intervention not in ("history_off","quality_off"):
        return inputs
    controlled={k:v.clone() for k,v in inputs.items()}
    if intervention=="quality_off":
        controlled["lidar"][:,:,1:3]=0
    else:
        controlled["lidar"][:,:-1]=0
        controlled["lidar"][:,:-1,2]=1
        for name in ("radar","image","camera_valid","motion_valid","motion_prior","warped_history"):
            if name in controlled:
                controlled[name][:,:-1]=0
        # The T3 physics adapter derives all its candidates from past source points,
        # including any channels stored at the anchor time.
        for name in ("motion_valid","motion_prior","warped_history"):
            if name in controlled:
                controlled[name].zero_()
    return controlled


def check_frozen(args):
    if args.split=="mini_smoke":
        if args.freeze is not None or args.gate is not None:
            raise ValueError("Mini diagnostics use a separate protocol")
        return {}
    if not args.freeze or not args.gate:
        raise ValueError("Full scoring requires a frozen candidate and verified Full supervision")
    receipt=json.loads(args.freeze.read_bytes())
    hashes=read_admission(args.manifest,args.gate,kernel=args.kernel,data_root=args.root)
    if (receipt.get("manifest_sha256")!=hashes or receipt.get("scorer_sha256")!=sha(Path(__file__)) or
            receipt.get("historical_metric_sha256")!=sha(Path(__file__).with_name("mini_train.py")) or
            receipt.get("kernel_sha256")!=sha(args.kernel) or receipt.get("threshold")!=.5 or
            receipt.get("inference_sources_sha256")!=inference_sources() or receipt.get("gate_sha256")!=sha(args.gate)):
        raise ValueError("Scoring source, gate, manifest or threshold differs from freeze")
    if args.split=="val" and not all(receipt.get("candidates",{}).get(m) for m in (*GROUPS,"T1","T2","T3")):
        raise ValueError("Freeze the full comparison roster before opening official validation")
    if args.method in LEARNED:
        choices=receipt.get("candidates",{}).get(args.method,{})
        if choices.get(str(args.seed))!=sha(args.weights):
            raise ValueError("Checkpoint is absent from frozen group/seed roster")
        return receipt["checkpoint_proof"][f"{args.method}/{args.seed}"].get("model_options",{})
    return {}


@torch.inference_mode()
def run(args):
    if args.method in LEARNED and not args.weights:
        raise ValueError("A checkpoint is required for a learned model")
    if args.method in BASELINES and args.weights:
        raise ValueError("Fixed controls do not use a checkpoint")
    if args.limit is not None and (args.split!="mini_smoke" or args.limit<1):
        raise ValueError("Partial scoring is reserved for mini diagnostics")
    options=check_frozen(args)
    if args.intervention not in ("clean","history_off","quality_off") and args.method not in ("M7","T3"):
        raise ValueError("Modality interventions require a multimodal model")
    if args.method=="M7" and args.intervention not in ("clean","velocity_zero","camera_off","radar_off","history_off","quality_off"):
        raise ValueError("This CNN does not implement the requested physical intervention")
    device=torch.device(args.device)
    group=args.method if args.method in GROUPS else ("M7" if args.method in ("T2","T3") else "M1")
    ds=FullDataset(args.root,args.manifest,args.split,args.cache,group,args.seed,kernel=args.kernel)
    if (args.split=="mini_smoke") != (ds.meta.name=="v1.0-mini"):
        raise ValueError("Dataset version does not match requested split")
    observed=ds.rows[:args.limit]
    args.output.mkdir(parents=True,exist_ok=False)
    model=None
    if args.weights:
        model,ds=load_model_views(args.method,args.weights,device,ds,**options,intervention=args.intervention)
        if args.method=="M7" and args.intervention=="radar_off":
            model.has_radar=False
    evaluation=Evaluation(args.output/"frames.csv")
    coverage={}
    timings=[]
    examples={}
    for row in observed:
        start=perf_counter()
        obs=ds.observation(row)
        center=ds.sector_center(row["anchor"])
        damaged=ds.lidar(row["anchor"],row["anchor"],center)
        clean_input=stack([obs],device)
        masked_input=dict(clean_input)
        masked_input["lidar"]=torch.cat((clean_input["lidar"][:,:3],torch.from_numpy(damaged)[None,None].to(device)),dim=1)
        synchronize(device)
        compute=perf_counter()
        predictions={}
        for task,inputs,heads in (("future",clean_input,3),("posterior",masked_input,1)):
            inputs=sensor_control(inputs,args.intervention)
            if model is None:
                prediction=baseline_prediction(args.method,inputs["lidar"][:,-1,:1].cpu().numpy(),heads)
            else:
                with torch.autocast(device.type,enabled=device.type=="cuda"):
                    intervention="clean" if args.intervention in ("history_off","quality_off") else args.intervention
                    if args.method in GROUPS:
                        intervention={"velocity_zero":"radar_zero","radar_off":"clean"}.get(intervention,intervention)
                    elif intervention in ("velocity_zero","velocity_shuffle"):
                        # The dataset rerasterizes measured radar velocities for these controls.
                        intervention="clean"
                    prediction=probabilities(model(inputs,task=task,intervention=intervention))
            predictions[task]={k:v[0] for k,v in prediction.items()}
        synchronize(device)
        duration=perf_counter()-compute
        timings.append([duration,perf_counter()-start])
        truth=ds.truth(row,obs["lidar"][-1])
        targets=ds.labels[row["anchor"]]["targets"]
        anchor=SimpleNamespace(scene=row["scene"],i=row["anchor"],keyframe=True,complete=True,center=center,
                               timestamps=[row["anchor_us"]+t["delta_us"] for t in targets])
        for i,t in enumerate(targets):
            key=(row["scene"],t["offset"])
            unknown=(~(truth["occ"][i]|truth["free"][i])).sum()
            entry=coverage.setdefault(key,[0,0])
            entry[0]+=int(unknown)
            entry[1]+=truth["occ"][i].size
        for task,pred in predictions.items():
            method=args.method if args.intervention=="clean" else args.method+"_"+args.intervention
            for result in statistics(pred,truth,anchor,task,duration*1000,method,args.seed):
                evaluation.add(result)
                if result["domain"]=="known_occ" and result["sweep_offset"]==10 and result["iou"] is not None:
                    for name in ("first","lowest","highest"):
                        if name in examples:
                            old=examples[name]["iou"]
                            if name=="first" or (name=="lowest" and result["iou"]>=old) or (name=="highest" and result["iou"]<=old):
                                continue
                        examples[name]=dict(scene=row["scene"],anchor=row["anchor"],iou=float(result["iou"]),
                            current=obs["lidar"][-1,0].astype(bool),damaged=damaged[0].astype(bool),
                            future_occ=truth["occ"][1:],future_free=truth["free"][1:],
                            recovery_occ=truth["occ"][0],recovery_free=truth["free"][0],
                            future_prediction=predictions["future"]["occ"].astype(np.float16),
                            recovered=predictions["posterior"]["occ"][0].astype(np.float16),
                            camera_gate=predictions["future"]["camera_gate"][0].astype(np.float16),
                            radar_gate=predictions["future"]["radar_gate"][0].astype(np.float16))
    rows=evaluation.close()
    elapsed=np.asarray(timings)*1000
    for name,item in examples.items():
        np.savez_compressed(args.output/("case_"+name+".npz"),**item)
    result=dict(method=args.method,intervention=args.intervention,seed=args.seed,split=args.split,frames=len(observed),rows=rows,
                scope="Complete keyframe windows only; recovery all-keyframe benchmark has a separate roster",
                threshold=.5,weight_sha256=sha(args.weights) if args.weights else None,
                known_grid="free and occupied evidence; unknown excluded from known IoU",
                time_ms={key:dict(mean=float(x.mean()),p50=float(np.median(x)),p95=float(np.percentile(x,95)))
                         for key,x in zip(("both_heads_with_transfer","raw_or_cached_input_to_both_heads"),elapsed.T)},
                unknown_full_grid=[dict(scene=s,offset=h,unknown=n,total=d) for (s,h),(n,d) in coverage.items()],
                raw_frame_csv_sha256=sha(args.output/"frames.csv"))
    with (args.output/"summary.json").open("x",encoding="utf8") as stream:
        json.dump(result,stream,allow_nan=False,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","manifest","cache","kernel","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("weights","freeze","gate"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--method",choices=(*LEARNED,*BASELINES),required=True)
    p.add_argument("--intervention",choices=("clean","history_off","quality_off","velocity_zero","velocity_shuffle","radar_off","prior_off","camera_off"),default="clean")
    p.add_argument("--split",choices=("dev","val","mini_smoke"),required=True)
    p.add_argument("--seed",type=int,default=20261204)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--limit",type=int)
    run(p.parse_args())
