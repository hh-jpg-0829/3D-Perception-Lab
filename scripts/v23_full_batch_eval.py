"""Freeze completed model runs and execute the registered official-val comparisons."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from train_v23_full import exclusive_run, sha, write_json
from v23_full_freeze_candidates import freeze
from v23_full_scene_metrics import paired_table

METHODS=("M1","M4","M5","M7","T1","T2","T3")
SCRIPTS=Path(__file__).resolve().parent


def verification_key(run):
    config=json.loads((run/"protocol.json").read_bytes())["config"]
    return config["group"],int(config["seed"])


def find_runs(roots):
    result={}
    for root in roots:
        for marker in sorted(root.rglob("queue_complete.json")):
            run=marker.parent
            if not (run/"protocol.json").is_file():
                continue
            c=json.loads((run/"protocol.json").read_bytes())["config"]
            if c["mode"]!="train" or not all(c.get(k,True) for k in ("spatial","temporal")):
                continue
            key=verification_key(run)
            if key in result:
                raise ValueError(f"Duplicate finished group/seed {key}")
            result[key]=run
    if {group for group,_ in result}!=set(METHODS):
        raise ValueError("Missing complete canonical group at final freeze")
    return result


def jobs(runs,base_seed):
    if any((group,base_seed) not in runs for group in METHODS):
        raise ValueError("All seven canonical models must share the primary comparison seed")
    yield from ((m,0,"clean") for m in ("all_occupied","all_empty","persistence"))
    for group,seed in sorted(runs):
        yield group,seed,"clean"
        if group in ("M1","M7","T1","T2","T3"):
            yield group,seed,"history_off"
        if group in ("M7","T3"):
            yield group,seed,"quality_off"
        if group=="T3":
            for control in ("velocity_zero","velocity_shuffle","radar_off","camera_off","prior_off"):
                yield group,seed,control


def execute(root,name,args,proof,required_files,show=False):
    folder=root/name
    marker=folder/"complete.json"
    if show:
        print(name,subprocess.list2cmdline([str(a) for a in args]),flush=True)
        return None
    if marker.exists():
        item=json.loads(marker.read_bytes())
        previous=folder/item["attempt"]
        if item["proof"]!=proof or any(sha(previous/f)!=v for f,v in item["sha256"].items()):
            raise ValueError(f"Cannot resume changed measurement {name}")
        return previous
    folder.mkdir(parents=True,exist_ok=True)
    attempt="attempt_"+uuid4().hex[:12]
    dest=folder/attempt
    cmd=[str(a) for a in args]+["--output",str(dest)]
    with (folder/(attempt+".log")).open("xb") as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    write_json(marker,dict(proof=proof,attempt=attempt,command=cmd,sha256={f:sha(dest/f) for f in required_files}))
    return dest


def main(args):
    runs=find_runs(args.model_root)
    common=["--root",args.root,"--manifest",args.manifest,"--kernel",args.kernel,
            "--gate",args.admission,"--split","val","--device",args.device]
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    with exclusive_run(out):
        receipt=freeze(args.manifest,args.admission,args.kernel,runs.values())
        frozen=out/"frozen_candidates.json"
        if frozen.exists():
            old=json.loads(frozen.read_bytes())
            if {k:v for k,v in old.items() if k!="frozen_at_utc"}!={k:v for k,v in receipt.items() if k!="frozen_at_utc"}:
                raise ValueError("Use a new evaluation directory after a change")
        elif not args.dry_run:
            write_json(frozen,receipt)
        proof=sha(frozen) if frozen.exists() else "DRY_RUN"
        common+=["--freeze",frozen]
        scores={}
        for method,seed,control in jobs(runs,args.primary_seed):
            name=f"{method}_{seed}_{control}"
            cmd=[sys.executable,"-Bu",SCRIPTS/"v23_full_bev_eval.py",*common,"--cache",args.cache,
                 "--method",method,"--seed",str(seed),"--intervention",control]
            if (method,seed) in runs:
                cmd+=["--weights",runs[method,seed]/"best.pt"]
            scores[name]=execute(out,name,cmd,proof,("summary.json","frames.csv"),args.dry_run)
        geom=[sys.executable,"-Bu",SCRIPTS/"v23_full_recovery_eval.py",*common,"--paired-physical",
              "--export-detector-inputs","--cache-root",args.cache]
        for (group,seed),run in sorted(runs.items()):
            if group in ("M1","M7","T1","T2","T3"):
                geom+=["--cnn",group,str(seed),run/"best.pt"]
        geometry=execute(out,"geometry",geom,proof,("protocol.json","summary.json","frames.csv","detector_inputs.csv"),args.dry_run)
        if args.dry_run:
            return
        geometry_statistics=execute(out,"geometry_statistics",
            [sys.executable,"-Bu",SCRIPTS/"v23_full_recovery_statistics.py","--frames",geometry/"frames.csv"],
            sha(geometry/"frames.csv"),("paired_scene_ci.json",))
        comparisons={}
        for method,seed,control in jobs(runs,args.primary_seed):
            if method not in METHODS:
                continue
            name=f"{method}_{seed}_{control}"
            ref="persistence_0_clean" if control=="clean" else f"{method}_{seed}_clean"
            comparisons[name]=paired_table(scores[name]/"frames.csv",scores[ref]/"frames.csv",10000,20261207)
        for candidate,reference in (("M4","M1"),("M5","M1"),("M7","M1"),("T1","M1"),("T2","M7"),("T3","T2")):
            for group,seed in runs:
                if group!=candidate or (reference,seed) not in runs:
                    continue
                a=f"{candidate}_{seed}_clean"
                b=f"{reference}_{seed}_clean"
                comparisons[a+"_vs_"+b]=paired_table(scores[a]/"frames.csv",scores[b]/"frames.csv",10000,20261207)
        write_json(out/"scene_comparisons.json",comparisons)
        write_json(out/"complete.json",dict(timestamp=datetime.now(timezone.utc).isoformat(),freeze_sha256=proof,
                  forecast={k:str(p.relative_to(out)) for k,p in scores.items()},geometry=str(geometry.relative_to(out)),
                  geometry_statistics=str(geometry_statistics.relative_to(out))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","manifest","admission","kernel","cache","output"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--model-root",required=True,action="append",type=Path)
    p.add_argument("--primary-seed",default=20261204,type=int)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--dry-run",action="store_true")
    main(p.parse_args())
