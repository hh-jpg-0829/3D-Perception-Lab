"""Portable compact input recipes for per-frame frozen CenterPoint evaluation."""
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np


FORMAT = "lidar_ref_xyzi_dt0_f32"


def file_sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def array_sha(points):
    return sha256(np.ascontiguousarray(points,dtype="<f4").tobytes()).hexdigest()


def read_detector_input(root, row):
    if row["status"] not in ("ok","fallback_visible_only") or row["format"]!=FORMAT:
        raise ValueError("A successful reference-LiDAR recipe is required")
    root=Path(root).resolve(strict=True)
    arrays=[]
    for key,digest in (("visible_path","visible_sha256"),("relative_path","donor_sha256")):
        if key=="relative_path" and row["status"]=="fallback_visible_only":
            if row[key] or row[digest] or not row["reason"]:
                raise ValueError("Visible-only recipe has unexpected donors or no reason")
            continue
        relative=Path(row[key])
        path=(root/relative).resolve(strict=True)
        if relative.is_absolute() or not path.is_relative_to(root) or file_sha(path)!=row[digest]:
            raise ValueError("Detector input member identity mismatch")
        points=np.load(path,allow_pickle=False)
        if (points.ndim!=2 or points.shape[1]!=5 or points.dtype!=np.dtype("<f4")
                or not np.isfinite(points).all() or np.any(points[:,4]!=0)):
            raise ValueError("Expected finite little-endian float32 XYZ/intensity/dt=0")
        arrays.append(points)
    if len(arrays[0])==0 or (len(arrays)>1 and len(arrays[1])!=int(row["budget"])):
        raise ValueError("Detector donor count disagrees with budget")
    result=np.concatenate(arrays) if len(arrays)>1 else arrays[0]
    if len(result)!=int(row["points"]) or array_sha(result)!=row["sha256"]:
        raise ValueError("Reconstructed detector input disagrees with frozen digest or size")
    return result
