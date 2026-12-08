"""Check the remaining candidate seeds; same-frame feature sharing is for accuracy only."""
import argparse
import hashlib
from contextlib import ExitStack
import os
from pathlib import Path

import numpy as np
import torch

from perception_lab.learning.v33_pointnet import (
    ROI_MAX, ROI_MIN, make_model, observation_features, plane_channels,
)
from perception_lab.learning.v34_fast_planes import fit_observed_p3_planes
from perception_lab.pointcloud.kitti import load_kitti_bin
from perception_lab.pointcloud.processing import crop_roi_mask
from v33_pointnet_train import write_csv, write_json
from v34_latency import checkpoint


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--outputs", default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "outputs", type=Path)
    parser.add_argument("--data", default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "data/kitti_odometry/sequences", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    seeds = (20261128, 20261129)
    models, histories, checks, masks, hashes = {}, {}, [], {}, {}
    with ExitStack() as stack:
        for seed in seeds:
            path = checkpoint(args.outputs,"P3",2,seed)
            hashes[seed] = hashlib.sha256(path.read_bytes()).hexdigest()
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if (ck["variant"], ck["seed"]) != ("P3", seed):
                raise ValueError(f"Checkpoint identity mismatch {path}")
            model = make_model("P3")
            model.load_state_dict(ck["model_state"])
            models[seed] = model.eval().cuda()
            for seq,split in (("04","validation"),("07","diagnosis")):
                histories[seed,seq] = stack.enter_context(np.load(path.parent/(split+"_masks.npz"), allow_pickle=False))
        for seq,lo,hi in (("04",190,271),("07",327,477)):
            for frame in range(lo,hi):
                key = f"{seq}_{frame:06}"
                scan = load_kitti_bin(args.data/seq/"velodyne"/f"{frame:06}.bin")
                rows_ref, raw = observation_features(scan,use_plane=True)
                rows = np.flatnonzero(crop_roi_mask(scan,ROI_MIN,ROI_MAX))
                if not np.array_equal(rows_ref,rows):
                    raise AssertionError("ROI row IDs changed")
                roi = scan[rows]
                planes = fit_observed_p3_planes(roi[:,:3])
                extra = plane_channels(roi[:,:3],planes)
                roi[:,:3] = (roi[:,:3]-(ROI_MAX+ROI_MIN)/2) / ((ROI_MAX-ROI_MIN)/2)
                fast = np.column_stack((roi,extra))
                inputs = [torch.from_numpy(x)[None].cuda() for x in (raw,fast)]
                for seed,model in models.items():
                    raw_logits,fast_logits = [model(x)[0].cpu().numpy() for x in inputs]
                    raw_mask,fast_mask = raw_logits>=0, fast_logits>=0
                    history = np.unpackbits(histories[seed,seq][key],bitorder="little",count=len(rows))
                    masks[f"{seed}/{key}"] = np.packbits(fast_mask,bitorder="little")
                    checks.append(dict(sequence=seq,frame=frame,seed=seed,rows=len(rows),
                        live_mask_diff=int((raw_mask!=fast_mask).sum()),
                        raw_vs_archive_diff=int((raw_mask!=history).sum()),
                        fast_vs_archive_diff=int((fast_mask!=history).sum()),
                        max_abs_logit_diff=float(np.max(np.abs(raw_logits-fast_logits)))))
    write_csv(args.out/"frames.csv",checks)
    np.savez_compressed(args.out/"optimized_masks.npz",**masks)
    write_json(args.out/"result.json",dict(weight=2,seeds=seeds,per_seed_frames=231,sha256=hashes,
        total_rows=sum(r["rows"] for r in checks),max_abs_logit_diff=max(r["max_abs_logit_diff"] for r in checks),
        differences={k:sum(r[k] for r in checks) for k in ("live_mask_diff","raw_vs_archive_diff","fast_vs_archive_diff")}))
    print((args.out/"result.json").read_text(encoding="utf8"))


if __name__=="__main__":
    main()
