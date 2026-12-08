"""Freeze verified training checkpoints and evaluation implementations before scoring."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

from train_v23_full import sha, training_source_hashes
from v23_full_admission import read_admission
from v23_full_bev_eval import inference_sources
from v23_full_recovery_eval import recovery_hashes


def check_training_sources(group, recorded):
    if group.startswith("T"):
        from train_v24_full import model_sources
        live = model_sources()
    else:
        live = training_source_hashes()
    if recorded != live:
        raise ValueError(f"Training implementation differs from the current release for {group}")


def freeze(manifest, admission, kernel, runs):
    hashes=read_admission(manifest,admission,kernel=kernel,data_root=Path(json.loads(admission.read_bytes())["data_root"]))
    candidates,proof={},{}
    for run in runs:
        protocol=json.loads((run/"protocol.json").read_bytes())
        config=protocol["config"]
        if config["mode"]!="train" or protocol["manifest"]!=hashes or protocol["kernel"]!=sha(kernel):
            raise ValueError(f"Incompatible training protocol: {run}")
        if protocol["gate"]!=sha(admission):
            raise ValueError(f"Different admission receipt: {run}")
        group,seed=config["group"],str(config["seed"])
        if group not in ("M1","M4","M5","M7","T1","T2","T3") or seed in candidates.get(group,{}):
            raise ValueError("Unexpected or duplicate model/seed")
        check_training_sources(group, protocol.get("sources"))
        record=json.loads((run/"queue_complete.json").read_bytes())
        for name in ("best.pt","latest.pt","epochs.json"):
            if record["outputs"][name] != sha(run/name):
                raise ValueError(f"Checkpoint or logs do not match completed queue: {run}/{name}")
        epochs=json.loads((run/"epochs.json").read_bytes())
        if len(epochs)!=int(config["epochs"]) or [e["epoch"] for e in epochs]!=list(range(1,len(epochs)+1)):
            raise ValueError("Incomplete epoch history")
        best=max(epochs,key=lambda r:r["development"]["selection_score"])
        candidates.setdefault(group,{})[seed]=record["outputs"]["best.pt"]
        options={k:config[k] for k in ("spatial","temporal") if k in config}
        proof[f"{group}/{seed}"]=dict(best_epoch=best["epoch"],dev_selection_score=best["development"]["selection_score"],model_options=options,
                                     protocol_sha256=sha(run/"protocol.json"),completion_sha256=sha(run/"queue_complete.json"))
    return dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=hashes,
                gate_sha256=sha(admission),kernel_sha256=sha(kernel),threshold=.5,candidates=candidates,
                scorer_sha256=sha(Path(__file__).with_name("v23_full_bev_eval.py")),
                historical_metric_sha256=sha(Path(__file__).with_name("mini_train.py")),
                inference_sources_sha256=inference_sources(),recovery_sources_sha256=recovery_hashes(),checkpoint_proof=proof)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("manifest","admission","kernel","output"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--run",dest="runs",action="append",type=Path,required=True)
    args=p.parse_args()
    result=freeze(args.manifest,args.admission,args.kernel,args.runs)
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
