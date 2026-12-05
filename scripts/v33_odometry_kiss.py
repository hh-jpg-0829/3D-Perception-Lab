"""Run the released KISS-ICP wheel. This process never reads labels or reference poses."""
import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from kiss_icp.config import load_config
from kiss_icp.kiss_icp import KissICP
from kiss_icp.pybind import kiss_icp_pybind


def run(root, sequence, first, last, output):
    output.mkdir(parents=True, exist_ok=False)
    cfg = load_config(None)
    process = psutil.Process()
    frames = list(range(first, last+1))
    poses = np.full((len(frames),4,4), np.nan)
    segments = np.full(len(frames), -1)
    rows = []
    tracker = None
    segment = -1
    for i, frame in enumerate(frames):
        start = perf_counter()
        row = dict(frame=frame, status="input_gap", read_ms=0., preprocess_ms=0., registration_ms=0.)
        try:
            raw = np.fromfile(root/"sequences"/sequence/"velodyne"/f"{frame:06}.bin",
                              dtype="<f4").reshape(-1,4)
            read = perf_counter()
            if not len(raw) or not np.isfinite(raw).all():
                raise ValueError("empty or nonfinite scan")
            points = raw[:,:3].astype(np.float64)
            # Same native correction and per-point timestamps as the upstream KITTI Odometry loader.
            cloud = np.asarray(kiss_icp_pybind._correct_kitti_scan(kiss_icp_pybind._Vector3dVector(points)))
            new = tracker is None
            if new:
                tracker = KissICP(cfg)
                segment += 1
            prepared = perf_counter()
            row.update(read_ms=(read-start)*1000, preprocess_ms=(prepared-read)*1000,
                       raw_points=len(raw), status="registration_failure")
            _, source = tracker.register_frame(cloud, np.empty(0))
            finished = perf_counter()
            pose = tracker.last_pose
            rot = pose[:3,:3]
            if (len(source) < 6 or tracker.local_map.empty() or not np.isfinite(pose).all()
                    or not np.allclose(rot.T@rot,np.eye(3),atol=1e-6,rtol=0)
                    or not np.isclose(np.linalg.det(rot),1.,atol=1e-6,rtol=0)):
                raise ValueError("invalid pose, empty map, or insufficient source measurements")
            poses[i], segments[i] = pose, segment
            row.update(status="start" if new else "native_pose", registration_ms=(finished-prepared)*1000,
                       total_ms=(finished-start)*1000, source_points=len(source))
            # Snapshot after timed update: xyz payload only, separate from native allocator / process RSS.
            map_xyz = tracker.local_map.point_cloud()
            row.update(target_points_after=len(map_xyz), map_payload_bytes=map_xyz.nbytes)
        except (OSError, ValueError, RuntimeError) as exc:
            row.update(detail=str(exc),total_ms=(perf_counter()-start)*1000)
            tracker = None
        mem = process.memory_info()
        row.update(rss_bytes=mem.rss,peak_rss_bytes=getattr(mem,"peak_wset",mem.rss))
        rows.append(row)
    np.savez(output/"track.npz",frame_ids=frames,poses=poses,segments=segments)
    with (output/"frames.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    (output/"release.json").write_text(json.dumps(dict(release=version("kiss-icp"),config=cfg.model_dump(),
                   binding=kiss_icp_pybind.__file__,timestamps="empty per upstream KITTIOdometryDataset",
                   validity="finite proper poses; native backend does not return convergence counts"),indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--sequence",required=True)
    p.add_argument("--first",required=True,type=int)
    p.add_argument("--last",required=True,type=int)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    run(a.data_root,a.sequence,a.first,a.last,a.output_dir)
