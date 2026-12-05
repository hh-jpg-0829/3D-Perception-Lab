"""Pool complete per-sequence v3.3 odometry metrics with equal drive weights."""
import argparse
from pathlib import Path

import numpy as np

from perception_lab.evaluation.odometry import error_stats
from run_icp_odometry import write_table
from v33_odometry import read_rows


METRICS=("ate_first_rmse_m","ate_se3_rmse_m","z_rmse_m","roll_deg_rmse","pitch_deg_rmse",
         "rpe1_translation_m_rmse","rpe1_rotation_deg_rmse","rpe5_translation_m_rmse",
         "rpe5_rotation_deg_rmse","rpe10_translation_m_rmse","rpe10_rotation_deg_rmse",
         "total_ms_mean","total_ms_median","total_ms_p95","map_payload_bytes","peak_rss_bytes",
         "read_ms_mean","preprocess_ms_mean","completeness","failure_rate")


def assemble(paths, out):
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    deltas=[]
    subsets=[]
    methods=[f"I{i}" for i in range(6)]
    for folder in paths:
        table=read_rows(folder/"all_methods.csv")
        by_method={r["method"]:r for r in table}
        if len(table)!=6 or set(by_method)!=set(methods):
            raise ValueError("Six methods must be present")
        rows.extend(table)
        for row in table:
            pairs=read_rows(folder/row["method"]/"pairs.csv")
            for label,lower in (("turn_abs_yaw_ge_1deg",True),("straight_abs_yaw_lt_1deg",False)):
                group=[r for r in pairs if (abs(float(r["ref_yaw_deg"]))>=1)==lower]
                good=[r for r in group if r["usable"]=="True"]
                summary=dict(sequence=row["sequence"],method=row["method"],subset=label,
                             requested_links=len(group),usable_links=len(good))
                for field in ("translation_error_m","rotation_error_deg"):
                    stats=error_stats([float(r[field]) for r in good])
                    for key in ("mean","median","p95","rmse"):
                        summary[field+"_"+key]=stats[key]
                subsets.append(summary)
    seqs=list(dict.fromkeys(r["sequence"] for r in rows))
    if len(seqs)!=len(paths):
        raise ValueError("Duplicate sequence")
    equal=[]
    for method in methods:
        subset=[r for r in rows if r["method"]==method]
        mean=dict(sequence="equal_sequence_mean",method=method,sequence_count=len(seqs))
        for metric in METRICS:
            values=[float(r[metric]) for r in subset if r[metric]!=""]
            mean[metric]=float(np.mean(values)) if len(values)==len(seqs) else None
        equal.append(mean)
    for seq in [*seqs,"equal_sequence_mean"]:
        group={r["method"]:r for r in [*rows,*equal] if r["sequence"]==seq}
        for method,row in group.items():
            for base in ("I0","I1","I5"):
                if base==method:
                    continue
                for metric in ("ate_first_rmse_m","ate_se3_rmse_m","z_rmse_m","rpe1_translation_m_rmse",
                               "rpe1_rotation_deg_rmse","total_ms_p95","peak_rss_bytes"):
                    a,b=row[metric],group[base][metric]
                    valid=a not in (None,"") and b not in (None,"")
                    y,x=(float(a),float(b)) if valid else (None,None)
                    deltas.append(dict(sequence=seq,method=method,reference=base,metric=metric,
                         method_value=y,baseline_value=x,absolute_method_minus_baseline=y-x if valid else None,
                         relative_reduction_pct=100*(x-y)/x if valid and x>0 else None))
    write_table(out/"odometry_by_sequence.csv",rows)
    write_table(out/"odometry_equal_drive.csv",equal)
    write_table(out/"odometry_improvements.csv",deltas)
    write_table(out/"odometry_yaw_subsets.csv",subsets)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,nargs="+",required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    assemble(a.inputs,a.output_dir)
