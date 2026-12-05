"""Plot raw epoch records for every registered training seed; export resources and figure provenance."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def loss_pairs(row):
    if "train_bce" in row:
        return [("Occupancy BCE", "train_bce", "val_bce")]
    pairs = [("Occupancy BCE", "train_occupancy_bce", "val_occupancy_bce")]
    for task in ("dynamic", "observable"):
        if "train_" + task + "_bce" in row:
            pairs.append((task.capitalize()+" BCE", "train_"+task+"_bce", "val_"+task+"_bce"))
    return pairs


def plot_variant(stage, name, runs, output):
    runs.sort(key=lambda pair:pair[0]["seed"])
    pairs = loss_pairs(runs[0][1][0])
    figure, axes = plt.subplots(len(pairs)+1, len(runs), squeeze=False, sharex=True, sharey="row",
                                figsize=(12.0, 2.55*(len(pairs)+1)+0.85), layout="constrained")
    for column, (receipt, rows) in enumerate(runs):
        epochs = np.array([int(r["epoch"]) for r in rows])
        if not np.array_equal(epochs, np.arange(1,len(rows)+1)):
            raise ValueError("Missing or duplicate epoch")
        best = receipt["epochs"]["best"]["epoch"]
        for level, (ylabel, train, val) in enumerate(pairs):
            ax = axes[level,column]
            for field, label, color, style in ((train,"Training","#0072B2","-"),(val,"Validation 07","#A13F00","--")):
                ax.plot(epochs, [float(r[field]) for r in rows], label=label, color=color, ls=style)
            if column == 0:
                ax.set_ylabel(ylabel)
                ax.legend(fontsize=8,frameon=False)
        iou = axes[-1,column]
        for h, color, style in ((1,"#0072B2","-"),(3,"#A13F00","--"),(5,"#006B52","-.")):
            values = np.array([float(r[f"val_iou_{h}"]) for r in rows])
            iou.plot(epochs, values*100, label=f"+{h}", color=color, ls=style)
            iou.scatter([best], [values[best-1]*100], marker="o", color=color, s=18)
        if column == 0:
            iou.set_ylabel("Validation 07 IoU (%)")
            iou.legend(fontsize=8,ncol=3,frameon=False)
        iou.set(xlabel="Epoch", xlim=(1,40))
        axes[0,column].set_title(f"Seed {receipt['seed']}  |  selected epoch {best}", fontsize=10)
        for ax in axes[:,column]:
            ax.grid(axis="y", alpha=.2)
            if stage == "budget":
                ax.axvline(12, ls=":", lw=1, color="#666666")
    figure.suptitle(f"{name}   /   raw training trajectories", fontsize=14)
    path = output / f"{stage}_{name}.png"
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)
    with Image.open(path) as image:
        shape = list(image.size)
        image.verify()
    return {"file":path.name,"sha256":sha(path),"pixels":shape,"stage":stage,"variant":name}


def compare_previous(directory, current, current_epochs):
    """Different historical reruns are provenance checks, never the 2x2 paired budget contrast."""
    previous = read(directory/"checkpoint.json")
    with (directory/"epochs.csv").open(newline="",encoding="utf8") as f:
        before = list(csv.DictReader(f))
    common = min(len(current_epochs),len(before))
    deltas = []
    for a,b in zip(current_epochs[:common],before[:common],strict=True):
        if a["epoch"]!=b["epoch"]:
            raise ValueError("Historical and current epoch indices disagree")
        ious = np.array([float(a[f"val_iou_{h}"]) for h in (1,3,5)])
        old_ious = np.array(list(map(float,b["val_iou"].split())))
        deltas.append([abs(float(a["train_bce"])-float(b["train_bce"])),
                       float(np.abs(ious-old_ious).max())])
    d = np.array(deltas)
    return dict(model=current["model"],seed=current["seed"],common_epochs=common,
                v2_epochs=previous["epochs_run"],v21_epochs=current["epochs_run"],
                v2_selected=previous["epoch"],v21_selected=current["epochs"]["best"]["epoch"],
                largest_absolute_train_bce_difference=float(d[:,0].max()),
                largest_absolute_val_horizon_iou_difference=float(d[:,1].max()),
                v2_epochs_sha256=sha(directory/"epochs.csv"),v2_metadata_sha256=sha(directory/"checkpoint.json"))


def write_depth_gate(fit, output, resources):
    design_path = fit / "ablation_design.json"
    design = read(design_path)
    scores = {(r["variant"], r["seed"]): r["val_mean_iou"] for r in resources if r["stage"] == "spacetime"}
    rows = []
    for branch, suffix in (("occupancy", ""), ("dynamic_auxiliary", "_dyn025")):
        for seed in design["seeds"]:
            two, four = scores["space2"+suffix, seed], scores["space4"+suffix, seed]
            rows.append(dict(branch=branch, seed=seed, two_layer_07_mean_iou=two, four_layer_07_mean_iou=four,
                             delta_four_minus_two_pp=(four-two)*100, strict_gain=four>two))
    write_csv(output/"depth_gate.csv", rows)
    return dict(rule=design["attention"]["six_layer_gate"], preregistration_sha256=sha(design_path),
                sequence="07", required_gains=len(rows), strict_gains=sum(r["strict_gain"] for r in rows),
                six_layer_eligible=all(r["strict_gain"] for r in rows), table="depth_gate.csv")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--v2-fit",type=Path,help="Optional historical rerun comparison on shared epochs")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    figures, resources, epoch_hashes, replay = [], [], {}, []
    for stage in ("budget","dynamic","observation","spacetime"):
        folder=args.fit/stage
        reg=read(folder/"preregistration.json")
        freeze=read(folder/"frozen.json")
        if sha(folder/"preregistration.json") != freeze["preregistration_sha256"]:
            raise ValueError("Registration mismatch")
        groups=defaultdict(list)
        for rel, checksum in sorted(freeze["checkpoints"].items()):
            path=folder/rel
            if sha(path)!=checksum:
                raise ValueError("Checkpoint receipt mismatch")
            receipt=read(path)
            epoch_file=path.parent/"epochs.csv"
            epoch_hashes[epoch_file.relative_to(args.fit).as_posix()] = sha(epoch_file)
            with epoch_file.open(newline="",encoding="utf8") as f:
                rows=list(csv.DictReader(f))
            if len(rows)!=receipt["epochs_run"]:
                raise ValueError("Epoch inventory mismatch")
            for tag, metadata in receipt["epochs"].items():
                if sha(path.parent/(tag+".pt")) != metadata["sha256"]:
                    raise ValueError("Weight digest mismatch")
                row=rows[metadata["epoch"]-1]
                scores=[float(row[f"val_iou_{h}"]) for h in (1,3,5)]
                if (int(row["epoch"]) != metadata["epoch"] or scores != metadata["val_iou"]
                        or not np.isclose(np.mean(scores),metadata["val_mean_iou"],rtol=0,atol=1e-12)):
                    raise ValueError("Selected epoch and recorded validation scores disagree")
            groups[receipt["variant"]].append((receipt, rows))
            if args.v2_fit and stage == "budget":
                replay.append(compare_previous(args.v2_fit/path.parent.name,receipt,rows))
            best = receipt["epochs"]["best"]
            resources.append(dict(stage=stage,variant=receipt["variant"],seed=receipt["seed"],
                parameters=receipt["parameters"],epochs_run=receipt["epochs_run"],best_epoch=best["epoch"],
                val_iou_1=best["val_iou"][0],val_iou_3=best["val_iou"][1],val_iou_5=best["val_iou"][2],
                val_mean_iou=best["val_mean_iou"],
                peak_allocated_mib=receipt["peak_allocated_mib"],peak_reserved_mib=receipt["peak_reserved_mib"],
                train_wall_s=receipt["train_wall_s"],
                epoch_median_s=float(np.median([float(r["elapsed_s"]) for r in rows])),
                train_samples=receipt["train_samples"],val_samples=receipt["val_samples"],
                best_sha256=best["sha256"],checkpoint=str(path)))
        for name,runs in groups.items():
            if sorted(item[0]["seed"] for item in runs) != sorted(reg["config"]["seeds"]):
                raise ValueError("A registered seed is missing")
            figures.append(plot_variant(stage,name,runs,args.output))
    write_csv(args.output/"training_resources.csv",resources)
    if replay:
        write_csv(args.output/"historical_replay.csv",replay)
    gate=write_depth_gate(args.fit,args.output,resources)
    with (args.output/"manifest.json").open("x",encoding="utf8") as f:
        json.dump(dict(figures=figures,raw_epochs_sha256=epoch_hashes,source_sha256=sha(Path(__file__)),
            matplotlib=matplotlib.__version__,numpy=np.__version__,training_runs=len(resources),
            depth_gate=gate, table_sha256={p.name:sha(p) for p in sorted(args.output.glob("*.csv"))},
            total_epochs=sum(r["epochs_run"] for r in resources),
            visual_encoding="Each column is one independent training seed. Lines stop at its last epoch. "
                            "Three occupancy IoUs use 07-calibrated cutoffs at each epoch. Dots indicate "
                            "the validation-selected checkpoint. On budget panels the dotted line marks epoch 12. "
                            "Losses are training/validation means over batches; auxiliary losses shown before weighting. "
                            "No smoothing, extrapolation or pooled statistical intervals."),f,indent=2)


if __name__=="__main__":
    main()
