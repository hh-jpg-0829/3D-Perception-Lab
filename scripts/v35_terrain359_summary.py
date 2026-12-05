"""Summarize 07/000359 diagnostics over seeds without pooling repeated point counts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from v34_robo3d import load_table, table


def grouped(rows, names):
    output = defaultdict(list)
    for row in rows:
        output[tuple(row[name] for name in names)].append(row)
    return output.items()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    metrics = load_table(root/"frame_metrics.csv")
    keys = ("condition","perturb_seed","method")
    summary = []
    for key, rows in grouped(metrics, keys):
        result = dict(zip(keys,key), models=len(rows))
        for name in ("terrain_recall","expanded_iou","strict_iou","expanded_fpr"):
            v = np.array([float(r["observed_"+name]) for r in rows])
            baseline = np.array([float(r["paired_clean_"+name]) for r in rows])
            result[name+"_mean"] = np.mean(v)
            result[name+"_sample_sd"] = np.std(v,ddof=1) if len(v)>1 else ""
            result[name+"_delta_from_paired_clean"] = np.mean(v-baseline)
        summary.append(result)
    table(root/"condition_summary.csv",summary)
    target = lambda r:r["condition"]=="beam_missing" and r["perturb_seed"]=="1206"
    strata = [r for r in load_table(root/"terrain_strata.csv") if target(r)
              and r["method"]=="P3w2" and r["train_seed"]=="20261128"]
    ref = [r for r in load_table(root/"frame_metrics.csv") if target(r)]
    pair = [r for r in load_table(root/"interventions.csv") if target(r) and
            r["method"]=="P3w2" and r["train_seed"]=="20261128"]
    cells = [r for r in load_table(root/"local_geometry_and_transitions.csv") if target(r)]
    classes = [r for r in load_table(root/"sampling_class_changes.csv") if target(r) and
               r["expanded_ground"]=="False" and r["ignored"]=="False"]
    increments=[]
    for (label,), rows in grouped(classes, ("semantic_id",)):
        increments.append(dict(label=label, support=int(rows[0]["support"]),
                      net_positives_2x_minus_1x=np.mean([int(r["gained"])-int(r["lost"]) for r in rows]),
                      net_seed_20261128=next(int(r["gained"])-int(r["lost"]) for r in rows if r["train_seed"]=="20261128")))
    result=dict(strata=strata, support=load_table(root/"support.csv"),
        top_cells=sorted(cells,key=lambda r:int(r["newly_missed"]),reverse=True)[:8],
        class_fp_delta=sorted(increments,key=lambda r:abs(r["net_positives_2x_minus_1x"]),reverse=True),
        mechanism=pair, features=[r for r in load_table(root/"plane_features.csv") if target(r)],
        coefficients=[r for r in load_table(root/"fitted_planes.csv") if target(r) or r["condition"]=="clean"],
        individual=[{k:r[k] for k in ("method","train_seed","observed_terrain_recall","observed_expanded_iou","observed_expanded_fpr",
                                        "paired_clean_terrain_recall","paired_clean_expanded_iou")} for r in ref])
    with (root/"case_summary.json").open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2)


if __name__ == "__main__":
    main()
