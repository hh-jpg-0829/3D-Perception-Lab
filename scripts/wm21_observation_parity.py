"""Cross-check every 3-D visibility slab from the compiled DDA against exact interval splitting."""
import argparse
import json
from pathlib import Path

import numpy as np
from wm21_audit import digest
from wm21_observation import Z_EDGES
from wm_prepare import json_output
from perception_lab.world_model.data import BEVGrid
from perception_lab.world_model.wm21_observation import _geometry, _reference_rays, load_traversal


def compare(archive,out):
    receipt=json.loads((archive/"receipt.json").read_bytes())
    library=next(p for p in (archive/"native/wm21.dll",archive/"native/wm21.so") if p.exists())
    if digest(library)!=receipt["native_sha256"]:
        raise ValueError("Unexpected compiled library")
    compiled=load_traversal(library)
    grid=BEVGrid(x=(-2.,4.),y=(-3.,3.),z=(Z_EDGES[0],Z_EDGES[-1]),resolution=.5)
    rng=np.random.default_rng(20261204)
    failures,total=0,0
    cases=[]
    origins=[(0.,0.,0.),(-4.,0.,0.),(5.,1.,4.),(4.,3.,3.),(-2.,-3.,-1.3)]
    boundaries=np.array([[-2.,-3.,-1.3],[4.,3.,3.],[0.,0.,0.],[0.,.5,.4],[.5,0.,-.4],
                         [3.5,2.5,.4],[3.,2.,-.4],[0.,0.,3.],[4.,0.,0.],[-2.,0.,0.]])
    for sample in range(100):
        origin=np.array(origins[sample%5]) if sample<50 else rng.uniform([-5,-5,-2],[5,5,4])
        n=80+sample
        endpoints=np.concatenate((rng.uniform([-6,-5,-3],[6,5,4],(n,3)),boundaries),axis=0)
        pose=np.eye(4)
        pose[:3,3]=origin
        points=np.column_stack((endpoints-origin,np.zeros(len(endpoints))))
        xyz,o,z,hit=_geometry(points,pose,grid,Z_EDGES)
        rays=np.ascontiguousarray(xyz[::(1+sample%8)])
        reference=_reference_rays(rays,o,z,hit,grid)
        native=np.zeros_like(hit)
        compiled(rays,len(rays),o,grid.x[0],grid.y[0],grid.resolution,*grid.shape,z,len(z)-1,hit,native)
        diff=int(np.count_nonzero(reference!=native))
        failures+=diff
        total+=reference.size
        cases.append(dict(sample=sample,rays=len(rays),voxels=reference.size,disagreements=diff))
    out.mkdir(parents=True,exist_ok=False)
    json_output(out/"parity.json",dict(source_sha256=digest(Path(__file__)),seed=20261204,
                                      native_sha256=digest(library),samples=cases,voxels=total,disagreements=failures))
    if failures:
        raise ValueError(f"{failures} native / reference height-voxel differences")
    print(f"{len(cases)} independent synthetic scenes, {total} height voxels, {failures} differing")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--observation",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    compare(args.observation,args.out)
