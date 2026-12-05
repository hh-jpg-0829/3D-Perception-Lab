"""Run all eligible V2.1 split scorers with per-process logs in a new experiment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--stage",nargs="+",choices=("budget","dynamic","observation","spacetime"),
                        default=("budget","dynamic","observation","spacetime"))
    args=parser.parse_args()
    score=Path(__file__).with_name("wm21_score.py")
    for stage in args.stage:
        fit=args.run/"fit/verified"/stage
        if not (fit/"frozen.json").is_file():
            raise ValueError(f"Stage must finish before scoring: {fit}")
        for split in ("validation","test"):
            dest=args.run/"score"/stage/split
            log=args.run/f"score_{stage}_{split}.log"
            cmd=[sys.executable,"-B","-W","error",str(score),"--stage",str(fit),"--data",str(args.data),
                 "--observation",str(args.run/"observation"),"--split",split,"--output",str(dest)]
            print(f"Scoring {stage}/{split}",flush=True)
            with log.open("x",encoding="utf8") as handle:
                handle.write(json.dumps(cmd)+"\n")
                handle.flush()
                subprocess.run(cmd,stdout=handle,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    main()
