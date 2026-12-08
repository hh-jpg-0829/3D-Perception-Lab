"""Measure evidence behind current echo blockers on 07 and diagnostic 01."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from wm21_audit import digest
from wm21_observation import RAY_STRIDE, Z_EDGES, load_sequence
from wm_prepare import REPO, check_config, csv_output, json_output
from perception_lab.world_model.wm21_observation import _geometry, load_traversal


def blocker_matrix(grid, heights, clearance):
    """Precompute exact positive-length voxel intersections by center-target ray.

    Columns index XY-height voxels. Rows index endpoint XY columns with one row
    per query height. Exclude voxels whose far ray endpoint is less than
    'clearance' meters before the query, measured in horizontal distance.
    """
    x=grid.x[0]+grid.resolution*np.arange(grid.shape[0]+1)
    y=grid.y[0]+grid.resolution*np.arange(grid.shape[1]+1)
    z=np.array(Z_EDGES)
    centers=[(edges[:-1]+edges[1:])*.5 for edges in (x,y)]
    pointers,indices=[0],[]
    nvox=np.prod(grid.shape)*(len(z)-1)
    for xc in centers[0]:
        for yc in centers[1]:
            radius=np.hypot(xc,yc)
            for height in heights:
                p=np.array([xc,yc,height])
                if radius>clearance:
                    parts=[np.array([0.,1.])]
                    for coord,edges in zip(p,(x,y,z)):
                        if coord:
                            s=edges/coord
                            parts.append(s[(s>0)&(s<1)])
                    t=np.unique(np.concatenate(parts))
                    use=(np.diff(t)>1e-12)&(t[1:]<=1-clearance/radius)
                    mid=((t[:-1]+t[1:])*.5)[use,None]*p
                    cells=[np.searchsorted(edges,mid[:,i],side="right")-1 for i,edges in enumerate((x,y,z))]
                    ids=np.ravel_multi_index(tuple(cells),(*grid.shape,len(z)-1))
                    indices.extend(ids.tolist())
                pointers.append(len(indices))
    return csr_matrix((np.ones(len(indices),dtype=bool),np.asarray(indices),pointers),
                      shape=(len(pointers)-1,nvox))


def cnn_predict(history, v2, receipt):
    import torch
    from perception_lab.world_model.models import build_model
    checkpoint=next(e for e in receipt["checkpoints"] if e["model"]=="cnn" and e["seed"]==20261203)
    path=v2/"fit/cnn_20261203/weights.pt"
    if (digest(path)!=checkpoint["checkpoint_sha256"] or
        digest(REPO/"src/perception_lab/world_model/models.py")!=receipt["sources"]["models.py"]):
        raise ValueError("Frozen repair model SHA mismatch")
    torch.set_num_threads(1)
    model=build_model("cnn",4,3).cpu().eval()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    threshold=torch.tensor(checkpoint["thresholds"],dtype=torch.float32)[None,:,None,None]
    with torch.inference_mode():
        return np.concatenate([(model(b.float()).sigmoid()>=threshold).numpy()
                               for b in torch.from_numpy(history).split(16)])


def chart(out, seq, case, grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    _,anchor,state,shadow,fut,free,pred=case
    colors=["#eeeeee","#56b4e9","#202020"]
    cm=ListedColormap(colors)
    panels=[(state,"Current observed state",cm,2),
            (shadow,"Three-height shadow proxy",ListedColormap(["#eeeeee","#a34a00"]),1),
            (np.where(fut,2,np.where(free,1,0)),"Future measured state",cm,2),
            (np.where(shadow&fut,2,np.where(shadow,1,0)),"Newly measured in shadow",ListedColormap(["#eeeeee","#F0D6BE","#202020"]),2),
            (np.where(shadow&pred,2,np.where(shadow,1,0)),"CNN predicts occupied in shadow",ListedColormap(["#eeeeee","#F0D6BE","#202020"]),2),
            (np.where(shadow&pred&free,2,np.where(shadow,1,0)),"CNN hit, future free evidence",ListedColormap(["#eeeeee","#F0D6BE","#b33e00"]),2)]
    fig,axes=plt.subplots(2,3,figsize=(11.5,8.3),sharex=True,sharey=True,layout="constrained")
    for ax,(data,title,cmap,vmax) in zip(axes.ravel(),panels):
        ax.imshow(data,extent=[*grid.y,*grid.x],origin="lower",interpolation="nearest",cmap=cmap,
                  vmin=0,vmax=vmax)
        ax.set(title=title,xlabel="anchor y (m)",ylabel="anchor x (m)")
    fig.suptitle(f"Sequence {seq} | anchor {anchor:06d} | horizon +5 raw scans")
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,("Unknown / outside mask","Free evidence","Measured / predicted hit"))]+
               [Patch(color="#F0D6BE",label="Shadow region"),Patch(color="#b33e00",label="Prediction on future free evidence")],
               loc="outside lower center",ncol=3)
    fig.savefig(out/f"shadow_{seq}_{anchor:06d}.png",dpi=155)
    plt.close(fig)


def analyze(v1,v2,v21,archive,out):
    t0=perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    obs=v21/"observation"
    sign=json.loads((obs/"receipt.json").read_bytes())
    config=json.loads((v1/"data/protocol.json").read_bytes())
    grid=check_config(config)
    hist_receipt=json.loads((v2/"fit/frozen.json").read_bytes())
    kernel=load_traversal(obs/"native"/("wm21.dll" if (obs/"native/wm21.dll").is_file() else "wm21.so"))
    hashes={r["path"]:r["sha256"] for r in csv.DictReader((v1/"data/inputs.csv").read_text().splitlines())}
    # Each query uses a representative height inside a separate audited slab.
    heights=[-.85,0.,1.2]
    clearance=1.
    mat=blocker_matrix(grid,heights,clearance)
    distance=np.hypot((grid.x[0]+.25+np.arange(grid.shape[0])*.5)[:,None],
                      (grid.y[0]+.25+np.arange(grid.shape[1])*.5)[None,:])
    results,coverage,examples,frozen_masks=[],[],[],{}
    for split,seq in (("validation","07"),("test","01")):
        root=archive/("data/v34_holdout/replication" if seq=="01" else "data/kitti_odometry")
        if (digest(obs/f"{split}.npz")!=sign["hashes"][f"{split}.npz"] or
            digest(v1/"data"/f"{split}.npz")!=sign["baseline_hashes"][f"{split}.npz"]):
            raise ValueError("Cache hash mismatch")
        scans,_=load_sequence(root,seq,*config["splits"][split][seq],hashes)
        with np.load(v1/"data"/f"{split}.npz") as raw,np.load(obs/f"{split}.npz") as ob:
            frames,hist,future=raw["frame"],raw["history"],raw["future"]
            if not np.array_equal(raw["frame"],ob["frame"]) or set(raw["sequence"])!={seq}:
                raise ValueError("Window alignment mismatch")
            hf,ff=ob["history_free"][:,-1],ob["future_free"]
        cnn=cnn_predict(hist,v2,hist_receipt)
        check=None
        if seq=="01":
            path=v2/"score01/primary_predictions.npz"
            with np.load(path) as old:
                if not np.array_equal(old["frame"],frames) or not np.array_equal(old["truth"],future):
                    raise ValueError("Frozen model prediction/target mismatch")
                gpu=old["extended_cnn"]
                check=int(np.count_nonzero(cnn!=gpu))
                cnn=gpu
        frozen_masks[seq]=dict(cpu_replay_vs_archived_gpu_bit_differences=check,
                               selected_prediction="archived GPU" if seq=="01" else "CPU replay")
        totals,stats={},{}
        cases=[]
        for i,anchor in enumerate(frames):
            xyz,origin,z,hit=_geometry(scans[int(anchor)],np.eye(4),grid,Z_EDGES)
            rays=np.ascontiguousarray(xyz[::RAY_STRIDE])
            seen=np.zeros_like(hit)
            kernel(rays,len(rays),origin,grid.x[0],grid.y[0],grid.resolution,*grid.shape,z,len(z)-1,hit,seen)
            occ=hit.any(2)
            if not np.array_equal(occ,hist[i,-1]) or not np.array_equal(seen.all(2)&~occ,hf[i]):
                raise ValueError("Unreproduced current observations")
            shadow_layers=np.asarray(mat @ hit.ravel().astype(bool)).reshape(*grid.shape,3)
            unknown=~(occ|hf[i])
            shadow=shadow_layers.all(2)&unknown
            for lo,hi in ((0,10),(10,20),(20,30),(30,100)):
                ring=(distance>=lo)&(distance<hi)
                key=(lo,hi)
                c=stats.setdefault(key,Counter())
                c.update(dict(cells=int(ring.sum()),unknown=int((ring&unknown).sum()),
                              shadow=int((ring&shadow).sum()),any_layer_shadow=int((ring&unknown&shadow_layers.any(2)).sum())))
                for layer in range(3):
                    c[f"traversed_layer{layer}"]+=int((ring&seen[:,:,layer].astype(bool)).sum())
            for j,h in enumerate((1,3,5)):
                pred=cnn[i,j]
                true,free=future[i,j],ff[i,j]
                counts=dict(shadow=int(shadow.sum()),later_hit=int((shadow&true).sum()),
                            later_free=int((shadow&free).sum()),later_unknown=int((shadow&~(true|free)).sum()),
                            predicted_hit=int((shadow&pred).sum()),matched_hit=int((shadow&pred&true).sum()),
                            predicted_on_free=int((shadow&pred&free).sum()),
                            predicted_on_unknown=int((shadow&pred&~(true|free)).sum()),
                            unpredicted_measured_hit=int((shadow&~pred&true).sum()),
                            fusion_hit=int((shadow&(hist[i].sum(0)>=2)).sum()))
                totals.setdefault(h,Counter()).update(counts)
                results.append(dict(sequence=seq,frame=int(anchor),horizon=h,**counts))
                if h==5 and counts["shadow"] and counts["later_hit"]:
                    score=counts["later_hit"]/counts["shadow"]
                    cases.append((score,int(anchor),np.where(occ,2,np.where(hf[i],1,0)),shadow,true,free,pred))
        for key,c in stats.items():
            coverage.append(dict(sequence=seq,current_windows=len(frames),range_min_m=key[0],range_max_m=key[1],**c))
        for h,c in totals.items():
            examples.append(dict(sequence=seq,horizon=h,windows=len(frames),**c))
        if cases:
            case=sorted(cases,key=lambda row:(row[0],row[1]))[len(cases)//2]
            chart(out,seq,case,grid)
            frozen_masks[seq]["example_anchor"]=case[1]
        print(seq,totals[5],flush=True)
    csv_output(out/"shadow_by_window.csv",results)
    csv_output(out/"shadow_by_sequence.csv",examples)
    csv_output(out/"height_traversal_by_range.csv",coverage)
    json_output(out/"receipt.json",dict(source_sha256=digest(Path(__file__)),observation_receipt_sha256=digest(obs/"receipt.json"),
                model="V2 extended CNN, primary seed 20261203",checkpoint_sha256=digest(v2/"fit/cnn_20261203/weights.pt"),
                source_prediction_sha256=digest(v2/"score01/primary_predictions.npz"),
                query_height_m=heights,min_horizontal_clearance_m=clearance,
                shadow_rule="All three center-rays cross an occupied voxel at least 1 m nearer; current cell unknown.",
                case_rule="median +5 fraction of later hits in nonempty shadows with at least one later hit; tie by frame",
                sequence=frozen_masks,elapsed_seconds=perf_counter()-t0,
                outputs={p.name:digest(p) for p in out.iterdir() if p.is_file()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("v1","v2","v21","archive","out"):
        p.add_argument("--"+arg,required=True,type=Path)
    a=p.parse_args()
    analyze(a.v1,a.v2,a.v21,a.archive,a.out)
