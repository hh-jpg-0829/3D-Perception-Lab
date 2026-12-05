"""Development seed-mask consistency on 04/000000, distinct from semantic IoU."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from v33_ground_eval import predict
from v33_ground_profiles import table
from perception_lab.pointcloud.kitti import load_kitti_bin
from perception_lab.pointcloud.processing import crop_roi_mask


def main(data, output):
    output.mkdir(parents=True,exist_ok=False)
    scan=load_kitti_bin(data/"sequences/04/velodyne/000000.bin")
    rows=np.flatnonzero(crop_roi_mask(scan,[-10,-12,-2.5],[35,12,2]))
    roi=scan[rows]
    zone=np.searchsorted([5.,20.],roi[:,0],side="right")
    pairs=[]
    archive={"rows":rows}
    for method in ["raw3","voxel3","raw4","voxel4","raw3budget","voxel3budget"]:
        masks=np.asarray([predict(method,scan,roi,rows,None,seed=i)[0] for i in range(20)])
        archive[method]=np.packbits(masks,axis=1,bitorder="little")
        for idx,name in enumerate(("near","mid","far")):
            subset=masks[:,zone==idx]
            for a,b in combinations(range(20),2):
                union=np.count_nonzero(subset[a]|subset[b])
                pairs.append(dict(method=method,subset=name,seed_a=a,seed_b=b,
                                  pair_iou=np.count_nonzero(subset[a]&subset[b])/union if union else None))
    np.savez_compressed(output/"masks.npz",**archive)
    table(output/"pairs.csv",pairs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    main(a.data,a.output)
