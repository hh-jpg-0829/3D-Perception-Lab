"""Quantify moving-instance associations and the sensitivity of visible-center offsets."""
import argparse
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from wm21_audit import digest
from wm_prepare import check_config, csv_output, json_output
from perception_lab.evaluation.odometry import lidar_reference
from perception_lab.fusion.projection import read_odometry_calibration
from perception_lab.world_model.data import relative_from_anchor


def statistics(v1,archive,out):
    config=json.loads((v1/"data/protocol.json").read_bytes())
    grid=check_config(config)
    report=json.loads((v1/"data/report.json").read_bytes())
    if digest(v1/"data/inputs.csv")!=report["evidence_sha256"]["inputs.csv"]:
        raise ValueError("Unregistered raw index")
    with (v1/"data/inputs.csv").open(newline="",encoding="utf8") as stream:
        expected={r["path"]:r["sha256"] for r in csv.DictReader(stream)}
    out.mkdir(parents=True,exist_ok=False)
    pairs,summaries=[],[]
    for split,routes in config["splits"].items():
        for seq,(first,last) in routes.items():
            root=archive/("data/v34_holdout/replication" if seq=="01" else "data/kitti_odometry")
            folder=root/"sequences"/seq
            pp,cp=root/"poses"/f"{seq}.txt",folder/"calib.txt"
            if digest(pp)!=expected[pp.as_posix()] or digest(cp)!=expected[cp.as_posix()]:
                raise ValueError("Unexpected pose or calibration")
            poses=lidar_reference(np.loadtxt(pp),read_odometry_calibration(cp).tr)
            instances={}
            for i in range(first,last+1):
                raw=[]
                for path in (folder/"velodyne"/f"{i:06d}.bin",folder/"labels"/f"{i:06d}.label"):
                    data=path.read_bytes()
                    if sha256(data).hexdigest()!=expected[path.as_posix()]:
                        raise ValueError(f"Changed raw data: {path}")
                    raw.append(data)
                xyz=np.frombuffer(raw[0],"<f4").reshape(-1,4)[:,:3]
                tag=np.frombuffer(raw[1],"<u4")
                sem=tag & 65535
                keep=(sem>=252)&(sem<=259)&((tag>>16)!=0)
                p=xyz[keep]
                t=tag[keep]
                roi=((p>=[grid.x[0],grid.y[0],grid.z[0]]) & (p<[grid.x[1],grid.y[1],grid.z[1]])).all(1)
                p,t=p[roi],t[roi]
                instances[i]={int(label):p[t==label].astype(np.float64) for label in np.unique(t)}
            for h in config["horizons"]:
                counts=Counter()
                gap,span=[],[]
                for i in range(first,last-h+1):
                    source,target=instances[i],instances[i+h]
                    trans=relative_from_anchor(poses[i],poses[i+h])
                    counts["identified_source_instances"]+=len(source)
                    for tag in source.keys()&target.keys():
                        counts["same_id_class_matched"]+=1
                        a,b=source[tag],target[tag]
                        if min(len(a),len(b))<20:
                            continue
                        counts["matched_ge20_points_per_frame"]+=1
                        bw=b@trans[:3,:3].T+trans[:3,3]
                        mean=(bw.mean(0)-a.mean(0))[:2]
                        median=(np.median(bw,0)-np.median(a,0))[:2]
                        # q10 and q90 surface shifts need not agree under occlusion or rotation.
                        shift=np.quantile(bw[:,:2],[.1,.9],axis=0)-np.quantile(a[:,:2],[.1,.9],axis=0)
                        sensitivity=float(np.linalg.norm(mean-median))
                        spread=float(np.linalg.norm(shift[1]-shift[0]))
                        gap.append(sensitivity)
                        span.append(spread)
                        pairs.append(dict(sequence=seq,anchor=i,horizon=h,instance_id=tag>>16,semantic_id=tag&65535,
                                          current_points=len(a),future_points=len(b),
                                          mean_dx_m=mean[0],mean_dy_m=mean[1],median_dx_m=median[0],median_dy_m=median[1],
                                          mean_median_distance_m=sensitivity,edge_shift_disagreement_m=spread))
                summaries.append(dict(sequence=seq,horizon=h,source_candidates=counts["identified_source_instances"],
                                      matched=counts["same_id_class_matched"],adequate=counts["matched_ge20_points_per_frame"],
                                      median_center_disagreement_m=float(np.median(gap)) if gap else None,
                                      p95_center_disagreement_m=float(np.percentile(gap,95)) if gap else None,
                                      median_edge_disagreement_m=float(np.median(span)) if span else None,
                                      p95_edge_disagreement_m=float(np.percentile(span,95)) if span else None))
    csv_output(out/"matched_visible_offsets.csv",pairs)
    csv_output(out/"support.csv",summaries)
    json_output(out/"receipt.json",dict(source_sha256=digest(Path(__file__)),min_points_per_view=20,
                task="diagnostic displacement of visible returns; aligned future in anchor coordinates; same upper-16 ID and same moving semantic class",
                frame_scope="all h-separated pairs inside each authorized raw segment; source and target selected in respective scan ROIs",
                units="meters, not velocity",outputs={p.name:digest(p) for p in out.glob("*.csv")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("v1","archive","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    statistics(a.v1,a.archive,a.out)
