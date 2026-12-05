"""Plot registered misses and geometric recovery from saved masks and indexed proposals."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def mask(path,key):
    with np.load(path,allow_pickle=False) as f:
        return np.unpackbits(f[key],axis=-1).astype(bool)


def main(data,run,out):
    out.mkdir(parents=True,exist_ok=False)
    with np.load(data/"test.npz",allow_pickle=False) as f:
        truth=f["future"][:,2]
        moving=f["dynamic"][:,2]
        current=f["history"][:,-1]
        anchors=f["frame"]
    # Separate examples per primary-seed model, with a fixed selection rule.
    candidates=(("budget","cnn"),("dynamic","cnn_dyn025"),("spacetime","space2_dyn025"))
    cases=[]
    for stage,name in candidates:
        path=run/"score"/stage/"test"/f"{name}_20261203__best__best"/"masks.npz"
        pred=mask(path,"occupancy")[:,2]
        new=moving&~current
        n=int(np.argmax((new&~pred).sum(axis=(1,2))))
        with np.load(path,allow_pickle=False) as f:
            dyn=np.unpackbits(f["dynamic"][n,2],axis=-1).astype(bool) if "dynamic" in f else None
        fig, axes=plt.subplots(1,3,figsize=(12,4.3),layout="constrained",sharex=True,sharey=True)
        def show(ax,grid,colors,title):
            ax.imshow(grid.T,origin="lower",extent=(-8,40,-24,24),cmap=ListedColormap(colors),
                      vmin=0,vmax=len(colors)-1,interpolation="nearest")
            ax.set(title=title,xlabel="Anchor x (m)",aspect="equal")
        base=truth[n].astype(int)
        base[moving[n]]=2
        show(axes[0],base,["#ffffff","#9ca3af","#111827"],"Future returns | black: moving")
        overlay=np.zeros_like(base)
        overlay[pred[n]&truth[n]]=1
        overlay[pred[n]&~truth[n]]=2
        overlay[~pred[n]&truth[n]]=3
        show(axes[1],overlay,["#ffffff","#929292","#0072b2","#d55e00"],"Occupancy | gray TP, blue FP, orange FN")
        if dyn is None:
            overlay=np.zeros_like(base)
            overlay[new[n]&pred[n]]=1
            overlay[new[n]&~pred[n]]=2
            show(axes[2],overlay,["#ffffff","#0072b2","#d55e00"],"New moving | blue hit, orange miss")
        else:
            overlay=np.zeros_like(base)
            overlay[dyn&moving[n]]=1
            overlay[dyn&~moving[n]]=2
            overlay[~dyn&moving[n]]=3
            show(axes[2],overlay,["#ffffff","#202020","#0072b2","#d55e00"],"Dynamic head | black TP, blue FP, orange FN")
        anchor=int(anchors[n])
        axes[0].set_ylabel("Anchor y (m)")
        fig.suptitle(f"01 / {anchor:06d} to {anchor+5:06d} | {name} | seed 20261203")
        fig.savefig(out/f"failure_{name}.png",dpi=155)
        plt.close(fig)
        cases.append(dict(model=name,seed=20261203,anchor=anchor,target=anchor+5,
                          new=int(new[n].sum()),new_hits=int((new[n]&pred[n]).sum()),
                          dynamic_hits=int((dyn&moving[n]).sum()) if dyn is not None else None,
                          dynamic_fp=int((dyn&~moving[n]).sum()) if dyn is not None else None))
    with (out/"case_counts.csv").open("x",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,list(cases[0]))
        w.writeheader()
        w.writerows(cases)
    # First preregistered anchor, independent of recovery scores.
    with np.load(run/"recovery/000003.npz") as f:
        real,past=f["target_xyz"],f["candidate_xyz"]
        withheld=f["withheld_30"]
        observed=np.ones(len(real),bool)
        observed[withheld]=False
        fig,axes=plt.subplots(1,3,figsize=(12,4.3),layout="constrained",sharex=True,sharey=True)
        for ax,title,pts in zip(axes,("Withheld measured targets","History proposals","CNN-gated history proposals"),
                               (real[withheld],past[f["proposal_history_30"]],past[f["proposal_cnn_20261203_30"]]),strict=True):
            ax.scatter(*real[observed,:2].T,s=.4,color="#cccccc",rasterized=True)
            ax.scatter(*pts[:,:2].T,s=.9,color="#005b8a",rasterized=True)
            ax.set(xlabel="Anchor x (m)",xlim=(-8,40),ylim=(-24,24),title=title,aspect="equal")
        axes[0].set_ylabel("Anchor y (m)")
        fig.suptitle("01 / 000003 to 000004 | synthetic 30° sector | gray: retained measurements")
        fig.savefig(out/"recovery_000004.png",dpi=155)
        plt.close(fig)
    (out/"figure_notes.json").write_text(json.dumps(dict(
        failure_rule="largest count of missed new moving cells at +5, first tie, primary seed 20261203",
        recovery_rule="first preset anchor, 30-degree sector, primary seed",
        coordinates="all panels use the same anchor coordinate axes and extent")),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("data","run","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    main(a.data,a.run,a.output)
