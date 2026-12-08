"""One predeclared I4 history-length diagnostic on the two development windows only."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
import os
from pathlib import Path

from v33_odometry import ROOT, custom_sequence, read_rows, score, write_table
from v35_odom_run import OLD, fingerprints


def trial(out):
    out.mkdir(parents=True,exist_ok=False)
    protocol=ROOT/"configs/v35_odom_history_trial.json"
    design=json.loads(protocol.read_bytes())
    base=json.loads((ROOT/"configs/v33_odometry.json").read_bytes())
    if design["single_change"] != {"submap.window":2} or base["submap"]["window"]!=4:
        raise ValueError("Expected frozen four-to-two history experiment")
    windows=design["windows"]
    if windows != [["04",0,149],["07",327,476]]:
        raise ValueError("This trial is restricted to the historical development windows")
    cfg=json.loads(json.dumps(base))
    cfg["submap"]["window"]=2
    (out/"freeze.json").write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),
        protocol=design,protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
        trial_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        frozen_project=fingerprints(),baseline=base,candidate=cfg),indent=2),encoding="utf8")
    rows=[]
    for seq,first,last in windows:
        dest=out/seq
        dest.mkdir()
        root=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "data/kitti_odometry"
        custom_sequence(root,seq,list(range(first,last+1)),"I4",dest,cfg)
        score(root,seq,dest,"I4")
        for length,path in ((4,OLD/"odometry/development"/seq/"all/I4"),(2,dest)):
            row=read_rows(path/"metrics.csv")[0]
            rows.append(dict(history_frames=length,**row))
    write_table(out/"comparison.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    trial(p.parse_args().out)
