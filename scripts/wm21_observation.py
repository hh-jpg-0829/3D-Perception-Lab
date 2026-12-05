"""Build signed-off per-window height-layer free-evidence masks on the frozen V1 maps."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
from wm21_audit import digest
from wm_prepare import REPO, check_config, csv_output, json_output
from perception_lab.evaluation.odometry import lidar_reference
from perception_lab.fusion.projection import read_odometry_calibration
from perception_lab.world_model.data import relative_from_anchor
from perception_lab.world_model.wm21_observation import load_traversal, observe


CPP = REPO / "src/perception_lab/world_model/wm21_observation.cpp"
SOURCES = [Path(__file__), CPP, REPO/"src/perception_lab/world_model/wm21_observation.py",
           REPO/"scripts/wm21_audit.py", REPO/"scripts/wm_prepare.py",
           REPO/"src/perception_lab/world_model/data.py", REPO/"src/perception_lab/evaluation/odometry.py",
           REPO/"src/perception_lab/fusion/projection.py"]
Z_EDGES = (-1.3, -.4, .4, 3.)
RAY_STRIDE = 8


def build_native(output):
    output.mkdir(exist_ok=False)
    if os.name == "nt":
        vs = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio"
        vc = next(iter(sorted(vs.glob("*/*/VC/Auxiliary/Build/vcvars64.bat"), reverse=True)), None)
        if vc is None:
            raise RuntimeError("Install-free run requires existing MSVC x64 Build Tools")
        target = output / "wm21.dll"
        bat = output / "compile.cmd"
        # Both source and target paths are local archive paths; no external packages.
        bat.write_text(f'@echo off\ncall "{vc}"\nif errorlevel 1 exit /b 1\n'
                       f'cl /nologo /std:c++17 /O2 /LD /EHsc "{CPP}" /link /OUT:"{target}"\n',
                       encoding="ascii")
        cmd = [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", "compile.cmd"]
    else:
        target = output / "wm21.so"
        cmd = ["c++", "-std=c++17", "-O2", "-shared", "-fPIC", str(CPP), "-o", str(target)]
    with (output / "compiler.log").open("x") as handle:
        subprocess.run(cmd, cwd=output, stdout=handle, stderr=subprocess.STDOUT, check=True)
    return target


def validate_kernel(kernel,grid):
    random=np.random.default_rng(2989)
    transform=np.eye(4)
    for origin in ((0.,0.,0.),(-11.,2.,1.),(40.,24.,3.)):
        transform[:3,3]=origin
        xyz=random.uniform([-45,-35,-4], [45,35,4], size=(95,3))
        points=np.column_stack((xyz,np.zeros(len(xyz))))
        points=np.concatenate([points,[[0,0,0,0],[.5,0,0,0],[-1,0,0,0],[0,1.5,0,0]]])
        args=dict(z_edges=Z_EDGES)
        a=observe(points,transform,grid,**args)
        b=observe(points,transform,grid,kernel=kernel,**args)
        for left,right in zip(a,b):
            np.testing.assert_array_equal(left,right)


def load_sequence(root,seq,first,last,hashes):
    folder=root/"sequences"/seq
    scans={}
    for idx in range(first,last+1):
        p=folder/"velodyne"/f"{idx:06d}.bin"
        blob=p.read_bytes()
        if sha256(blob).hexdigest()!=hashes[p.as_posix()]:
            raise ValueError(f"Scan checksum mismatch: {p}")
        scans[idx]=np.frombuffer(blob,dtype="<f4").reshape(-1,4)
    posesfile,calibfile=root/"poses"/f"{seq}.txt",folder/"calib.txt"
    for p in (posesfile,calibfile):
        if digest(p)!=hashes[p.as_posix()]:
            raise ValueError(f"Pose or calibration mismatch: {p}")
    poses=lidar_reference(np.loadtxt(posesfile,ndmin=2),read_odometry_calibration(calibfile).tr)
    return scans,poses


def build(args):
    out=args.out.resolve()
    v1=args.v1.resolve()
    config=json.loads((v1/"data/protocol.json").read_bytes())
    grid=check_config(config)
    report_file=v1/"data/report.json"
    report=json.loads(report_file.read_bytes())
    frozen=json.loads((v1/"train/fit/frozen.json").read_bytes())
    if (digest(report_file)!=frozen["data_audit_sha256"]
            or digest(v1/"data/protocol.json")!=report["protocol_sha256"]
            or digest(v1/"data/inputs.csv")!=report["evidence_sha256"]["inputs.csv"]):
        raise ValueError("Unregistered V1 data inputs or protocol")
    with (v1/"data/inputs.csv").open(encoding="utf8",newline="") as handle:
        hashes={r["path"]:r["sha256"] for r in csv.DictReader(handle)}
    out.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    source_hashes={p.resolve().relative_to(REPO).as_posix():digest(p) for p in SOURCES}
    native=build_native(out/"native")
    kernel=load_traversal(native)
    validate_kernel(kernel,grid)
    shutil.copy2(CPP,out/"native"/CPP.name)
    versions=dict(z_edges=list(Z_EDGES),ray_stride=RAY_STRIDE,first_row=0,
                  boundaries="half-open; stop on first voxel with any measured endpoint",
                  free_rule="no occupied height and ray traversal in every height slab",
                  protocol_sha256=report["protocol_sha256"],native_sha256=digest(native),
                  sources=source_hashes)
    json_output(out/"preregistered.json",versions)
    receipts,rows={},[]
    xx=grid.x[0]+(np.arange(grid.shape[0])+.5)*grid.resolution
    yy=grid.y[0]+(np.arange(grid.shape[1])+.5)*grid.resolution
    distance=np.hypot(xx[:,None],yy[None,:])
    for split,routes in config["splits"].items():
        prev=v1/"data"/f"{split}.npz"
        if digest(prev)!=report["evidence_sha256"][prev.name]:
            raise ValueError("Unsafe binary cache mismatch")
        with np.load(prev,allow_pickle=False) as old:
            history,future=old["history"],old["future"]
            sequence,frames=old["sequence"],old["frame"]
            offsets,horizons=old["history_offsets"],old["horizons"]
        hf,ff=np.empty_like(history),np.empty_like(future)
        for seq,(first,last) in routes.items():
            root=args.archive/("data/v34_holdout/replication" if seq=="01" else "data/kitti_odometry")
            scans,poses=load_sequence(root,seq,first,last,hashes)
            eligible=np.flatnonzero(sequence==seq)
            def one(i):
                anchor=int(frames[i])
                for series,steps,old_maps,new_maps in (("history",offsets,history,hf),("future",horizons,future,ff)):
                    for j,delta in enumerate(steps):
                        idx=int(anchor+delta)
                        trans=relative_from_anchor(poses[anchor],poses[idx]) if delta else np.eye(4)
                        occ,free,_=observe(scans[idx],trans,grid,z_edges=Z_EDGES,ray_stride=RAY_STRIDE,kernel=kernel)
                        if not np.array_equal(occ,old_maps[i,j]) or (free&occ).any():
                            raise ValueError(f"Row map mismatch: {seq}/{anchor}/{series}/{delta}")
                        new_maps[i,j]=free
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for _ in pool.map(one,eligible):
                    pass
            for h,horizon in enumerate(horizons):
                for low,high in ((0,10),(10,20),(20,30),(30,100)):
                    ring=(distance>=low)&(distance<high)
                    ot=int(future[eligible,h][:,ring].sum())
                    ft=int(ff[eligible,h][:,ring].sum())
                    total=int(ring.sum())*len(eligible)
                    rows.append(dict(split=split,sequence=seq,horizon=int(horizon),range_min_m=low,
                                     range_max_m=high,windows=len(eligible),total=total,occupied=ot,free=ft,
                                     unknown=total-ot-ft,observed_share=(ot+ft)/total))
            print(f"{split}/{seq} complete at {perf_counter()-start:.1f}s",flush=True)
            del scans,poses
        dest=out/f"{split}.npz"
        temporary=out/f"{split}.partial"
        with temporary.open("xb") as stream:
            np.savez_compressed(stream,history_free=hf,future_free=ff,sequence=sequence,
                                frame=frames,horizons=horizons,history_offsets=offsets)
        temporary.rename(dest)
        receipts[dest.name]=digest(dest)
        json_output(out/f"{split}_receipt.json",dict(split=split,windows=len(frames),
                    sha256=receipts[dest.name],original_cache_sha256=report["evidence_sha256"][dest.name],
                    preregistration_sha256=digest(out/"preregistered.json"),occupied_bitwise_equal=True))
    csv_output(out/"range_coverage.csv",rows)
    figures=plot_examples(out,v1,grid)
    json_output(out/"receipt.json",dict(**versions,hashes=receipts,
                baseline_hashes={key:report["evidence_sha256"][key] for key in receipts},
                range_coverage_file="range_coverage.csv",range_coverage_sha256=digest(out/"range_coverage.csv"),
                figures=figures,numpy=np.__version__,elapsed_seconds=perf_counter()-start,
                workers=args.workers,argv=sys.argv))


def plot_examples(out,v1,grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    fig,axes=plt.subplots(2,3,figsize=(11.5,7.6),layout="constrained",sharex=True,sharey=True)
    colors=["#F2F2F2","#56B4E9","#242424"]
    for ax,split,seq in zip(axes,("validation","test"),("07","01")):
        with np.load(v1/"data"/f"{split}.npz") as old,np.load(out/f"{split}.npz") as new:
            # Deterministic median raw anchor index, before model outputs.
            i=len(new["frame"])//2
            anchor=int(new["frame"][i])
            occ,free=old["future"][i,2],new["future_free"][i,2]
            dynamic=old["dynamic"][i,2]
            current=old["history"][i,-1]
        state=np.where(occ,2,np.where(free,1,0))
        extent=[*grid.y,*grid.x]
        for p,data,title,cmap,vmax in zip(ax,(state,dynamic,dynamic&~current),
                ("Observed states","Moving occupied cells","New moving cells"),
                (ListedColormap(colors),ListedColormap(["#F2F2F2","#A13F00"]),ListedColormap(["#F2F2F2","#A13F00"])),
                (2,1,1)):
            p.imshow(data,origin="lower",extent=extent,cmap=cmap,vmin=0,vmax=vmax,interpolation="nearest")
            p.set(title=f"{title}\n{seq}/{anchor:06d} to +5",xlabel="anchor y (m)",ylabel="anchor x (m)")
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,("Unknown","Free evidence","Occupied"))]+
               [Patch(color="#A13F00",label="Moving-label cell")],loc="outside lower center",ncol=4)
    target=out/"observability_and_moving.png"
    fig.savefig(target,dpi=160)
    plt.close(fig)
    return {target.name:digest(target)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("v1","archive","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    params=parser.parse_args()
    if params.workers<1:
        parser.error("workers must be positive")
    build(params)
