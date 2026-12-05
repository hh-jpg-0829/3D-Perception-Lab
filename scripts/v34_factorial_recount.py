"""Recount the 18 primary runs directly from the original development scans, labels and masks."""
import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--kitti", type=Path, required=True)
    args = parser.parse_args()
    result = args.root / "results"
    plan = json.loads((args.root / "protocol.json").read_bytes())
    config = json.loads((Path(__file__).resolve().parents[1] / "configs/v3_pointnet_ground.json").read_bytes())
    assets = [r for r in read_csv(result / "assets.csv") if r["variant"] in ("P0", "P3")]
    if len(assets) != 18:
        raise ValueError("Expected all 18 main runs")
    splits = {"validation": ["04", 190, 270], "diagnosis": ["07", 327, 476]}
    if plan["development_scoring"] != splits:
        raise ValueError("Development frames differ from frozen protocols")
    before = perf_counter()
    mask_count = frame_count = point_count = 0
    for split, (sequence, first, last) in splits.items():
        with ExitStack() as stack:
            runs = []
            for asset in assets:
                directory = Path(asset["path"]).parent
                archive = stack.enter_context(np.load(directory / f"{split}_masks.npz", allow_pickle=False))
                records = {int(r["frame"]): r for r in read_csv(directory / "per_frame.csv") if r["sequence"] == sequence}
                runs.append((directory.name, archive, records))
            for frame in range(first, last + 1):
                directory = args.kitti / "sequences" / sequence
                scan = np.fromfile(directory / "velodyne" / f"{frame:06}.bin", dtype="<f4").reshape(-1, 4)
                labels = np.fromfile(directory / "labels" / f"{frame:06}.label", dtype="<u4") & 65535
                if len(scan) != len(labels) or not np.isfinite(scan).all():
                    raise ValueError(f"Invalid paired scan {sequence}/{frame}")
                roi = ((scan[:, :3] >= config["roi_min"]) & (scan[:, :3] <= config["roi_max"])).all(axis=1)
                ids = labels[roi]
                valid = ~np.isin(ids, [0, 1])
                terrain = ids == 72
                truth = {"strict": np.isin(ids, [40, 44, 60]), "expanded": np.isin(ids, [40, 44, 48, 49, 60, 72])}
                point_count += len(ids)
                frame_count += 1
                for name, archive, records in runs:
                    packed = archive[f"{sequence}_{frame:06}"]
                    if packed.size != (len(ids) + 7) // 8 or packed.dtype != np.uint8:
                        raise ValueError(f"Unexpected packed mask for {name}/{frame}")
                    pred = np.unpackbits(packed, count=len(ids), bitorder="little").astype(bool)
                    computed = {"roi_points": len(ids), "terrain": terrain.sum(), "terrain_tp": (pred & terrain).sum()}
                    for key, positive in truth.items():
                        tn, fp, fn, tp = np.bincount(2 * positive[valid] + pred[valid], minlength=4)
                        for field, n in zip(("tn", "fp", "fn", "tp", "ignored"), (tn, fp, fn, tp, (~valid).sum())):
                            computed[f"{key}_{field}"] = n
                    row = records[frame]
                    if any(int(row[k]) != expected for k, expected in computed.items()):
                        raise ValueError(f"Raw mask vs archived counts differ in {name}/{sequence}/{frame}")
                    mask_count += 1
    report = dict(unique_scans=frame_count, paired_model_masks=mask_count, unique_frame_roi_rows=point_count,
                  count_mismatches=0, seconds=perf_counter() - before, data=args.kitti.resolve().as_posix())
    with (result / "raw_recount.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
