"""Recount six spread-out frames directly from scans and packed predictions."""
import argparse
import csv
import hashlib
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from v35_ground01 import csv_rows, frozen, sha, write_json


SAMPLE=(0,73,199,320,421,599)
SCOPES=("all","r0_10","r10_20","r20_plus","xnear","xmid","xfar")


def decode(bits,count):
    a=np.frombuffer(bits,dtype=np.uint8)
    return np.unpackbits(a,bitorder="little")[:count]!=0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    root=parser.parse_args().out
    selected={}
    with (root/"results/frames.csv").open(encoding="utf8",newline="") as stream:
        for r in csv.DictReader(stream):
            frame=int(r["frame"])
            if frame in SAMPLE:
                k=(frame,r["condition"],int(r["perturb_seed"]),r["method"],int(r["train_seed"]),r["support"],r["scope"])
                if k in selected:
                    raise ValueError("Repeated scoring key")
                selected[k]=r
    snap=frozen(root)
    plan=snap["protocol"]
    base=Path(plan["data"])
    manifest={(r["condition"],int(r["perturb_seed"]),int(r["frame"])):r
              for r in csv_rows(root/"observations/manifest.csv")}
    checked=0
    with ExitStack() as stack:
        selections=stack.enter_context(ZipFile(root/"observations/rows.zip"))
        files={}
        for condition,perturb in plan["conditions"]:
            for family in ("geometry","network"):
                files[family,condition,perturb]=stack.enter_context(
                    ZipFile(root/family/f"{condition}_{perturb}"/"predictions.zip"))
        for f in SAMPLE:
            scan=np.fromfile(base/"velodyne"/f"{f:06}.bin","<f4").reshape(-1,4)
            labels=np.fromfile(base/"labels"/f"{f:06}.label","<u4")&65535
            roi=np.where(((scan[:,:3]>=[-10,-12,-2.5])&(scan[:,:3]<=[35,12,2])).all(axis=1))[0]
            for condition,perturb in plan["conditions"]:
                raw=decode(selections.read(f"{condition}_{perturb}/{f:06}"),len(scan))
                support=roi[raw[roi]]
                if hashlib.sha256(support.astype("<i4").tobytes()).hexdigest()!=manifest[condition,perturb,f]["roi_sha256"]:
                    raise ValueError("Original ROI rows differ")
                y=labels[support]
                x=scan[support,0]
                r=np.hypot(x,scan[support,1])
                # Precompute direct boolean subsets; the production scorer uses a single integer histogram.
                subsets=[np.ones(len(x),bool),r<10,(r>=10)&(r<20),r>=20,x<5,(x>=5)&(x<20),x>=20]
                defs={"strict":np.isin(y,[40,44,60]),"expanded":np.isin(y,[40,44,48,49,60,72])}
                valid=(y!=0)&(y!=1)
                for method in ("P0","P3_1x","P3_2x","P3_4x","patchworkpp","raw3"):
                    network=method.startswith("P")
                    family="network" if network else "geometry"
                    for modelseed in (plan["train_seeds"] if network else [0]):
                        name=f"{f:06}/{method}/{modelseed}"
                        mask=decode(files[family,condition,perturb].read(name),len(y))
                        masks={"observed":mask}
                        if condition!="clean":
                            masks["clean_on_survivors"]=decode(files[family,"clean",0].read(name),len(roi))[raw[roi]]
                        for support_name,pred in masks.items():
                            for scope,s in zip(SCOPES,subsets,strict=True):
                                key=(f,condition,perturb,method,modelseed,support_name,scope)
                                row=selected.pop(key)
                                for metric,target in defs.items():
                                    for suffix,truth,guess in (("tp",target,pred),("fp",~target,pred),
                                                               ("fn",target,~pred),("tn",~target,~pred)):
                                        if int((valid&s&truth&guess).sum())!=int(row[f"{metric}_{suffix}"]):
                                            raise ValueError(f"Raw confusion mismatch {key}")
                                if int(((y==72)&s&pred).sum())!=int(row["class72_hits"]):
                                    raise ValueError(f"Terrain recount mismatch {key}")
                                checked+=1
    if selected:
        raise ValueError(f"Unexpected raw scoring rows {len(selected)}")
    write_json(root/"recount.json",dict(frames=list(SAMPLE),verified_confusion_rows=checked,
                                     discrepancy_rows=0,raw_score_sha256=sha(root/"results/frames.csv")))
    print("verified count rows",checked,flush=True)


if __name__=="__main__":
    main()
