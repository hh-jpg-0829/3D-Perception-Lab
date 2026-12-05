"""Development-only decomposition of frozen 04/07 vertical drift and diagnostic 128→129 matches."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

from perception_lab.evaluation.odometry import error_stats
from perception_lab.pointcloud import crop_roi_mask, load_kitti_bin, load_semantickitti_label
from perception_lab.pointcloud.ground import GroundConfig, segment_ground_piecewise
from perception_lab.pointcloud.icp import estimate_normals
from run_icp_odometry import sample_clouds, write_table


def roll_pitch(rotation):
    """Intrinsic roll and pitch (ZYX composition), degrees."""
    return np.degrees([np.arctan2(rotation[2, 1], rotation[2, 2]),
                       np.arctan2(-rotation[2, 0], np.hypot(rotation[2, 1], rotation[2, 2]))])


def diagnose(archive, root, out):
    out.mkdir(parents=True, exist_ok=False)
    pkg = Path(__file__).resolve().parents[1]
    pipeline = yaml.safe_load((pkg/"configs/perception_kitti.yaml").read_bytes())
    sampling = yaml.safe_load((pkg/"configs/icp_kitti.yaml").read_bytes())["sampling"]
    trajectories = np.load(archive, allow_pickle=False)
    rows, summaries = [], []
    for seq in ("04","07"):
        ids, ref = trajectories[seq+"_ids"], trajectories[seq+"_reference"]
        for method in ("point_to_point","point_to_plane"):
            prefix = seq+"_"+method+"_C"
            est = trajectories[prefix+"_poses"]
            if np.any(trajectories[prefix+"_segments"] != 0):
                raise ValueError("Decomposition requires an unbroken track")
            subset = []
            for i in range(1, len(ids)):
                rel = trajectories[prefix+"_links"][i]
                true_rel = np.linalg.solve(ref[i-1],ref[i])
                local_error = rel[:3,3] - true_rel[:3,3]
                orientation_term = (est[i-1,2,:3]-ref[i-1,2,:3]) @ true_rel[:3,3]
                translation_term = est[i-1,2,:3] @ local_error
                dz = np.diff(est[i-1:i+1,2,3]-ref[i-1:i+1,2,3])[0]
                if not np.isclose(dz,orientation_term+translation_term,atol=1e-6):
                    raise ValueError("Increment decomposition did not close")
                r,p = roll_pitch(true_rel[:3,:3].T @ rel[:3,:3])
                rr,pp = roll_pitch(ref[i,:3,:3].T @ est[i,:3,:3])
                subset.append(dict(sequence=seq,method=method,previous=ids[i-1],current=ids[i],
                                   world_z_increment_m=dz,accumulated_z_error_m=est[i,2,3]-ref[i,2,3],
                                   relative_z_error_m=local_error[2],orientation_term_m=orientation_term,
                                   translation_term_m=translation_term,relative_roll_deg=r,relative_pitch_deg=p,
                                   absolute_roll_deg=rr,absolute_pitch_deg=pp))
            rows.extend(subset)
            values=np.array([r["world_z_increment_m"] for r in subset])
            summaries.append(dict(sequence=seq,method=method,links=len(values),
                final_z_error_m=est[-1,2,3]-ref[-1,2,3],negative_steps=int((values<0).sum()),
                worst_abs_increment_m=float(abs(values).max()),
                top5_absolute_increment_fraction=np.sort(abs(values))[-5:].sum()/abs(values).sum(),
                summed_orientation_m=sum(r["orientation_term_m"] for r in subset),
                summed_translation_m=sum(r["translation_term_m"] for r in subset)))
    write_table(out/"drift_steps.csv",rows)
    write_table(out/"decomposition.csv",summaries)
    clouds, label_proxy = [], []
    for frame in (128,129):
        folder=root/"sequences/04"
        raw=load_kitti_bin(folder/"velodyne"/f"{frame:06}.bin")
        keep=crop_roi_mask(raw,**pipeline["roi"])
        roi=raw[keep]
        _,mask=segment_ground_piecewise(roi[:,:3],config=GroundConfig(**pipeline["ground"]["parameters"]),
                                       seed=pipeline["ground"]["seed"])
        xyz=sample_clouds(roi,mask,sampling,groups=("C",))["C"]
        ids=load_semantickitti_label(folder/"labels"/f"{frame:06}.label",expected_points=len(raw))[keep]
        clouds.append(xyz)
        label_proxy.append(ids[cKDTree(roi[:,:3]).query(xyz)[1]])
    tgt,src=clouds
    normals,valid=estimate_normals(tgt)
    pose=trajectories["04_point_to_plane_C_links"][129]
    moved=src @ pose[:3,:3].T+pose[:3,3]
    d,ix=cKDTree(tgt[valid]).query(moved)
    use=d<=1.25
    match,chosen=moved[use],ix[use]
    n=normals[valid][chosen]
    residual=((tgt[valid][chosen]-match)*n).sum(axis=1)
    J=np.column_stack((np.cross(match,n),n))
    s=np.linalg.svd(J,compute_uv=False)
    normalized=J.copy()
    normalized[:,:3]/=10.0
    sn=np.linalg.svd(normalized,compute_uv=False)
    dynamic=np.isin(label_proxy[1][use],np.arange(252,260)) | np.isin(label_proxy[0][valid][chosen],np.arange(252,260))
    axes=np.abs(n).argmax(axis=1)
    diag=dict(sequence="04",previous=128,current=129,source=len(src),pairs=len(match),
              normal_dominant_xyz=np.bincount(axes,minlength=3).tolist(),
              mean_abs_normal=np.abs(n).mean(axis=0).tolist(),nn_distance_m=error_stats(d[use]),
              abs_plane_residual_m=error_stats(abs(residual)),residual_gt_10cm=int((abs(residual)>.1).sum()),
              dynamic_proxy_count=int(dynamic.sum()),dynamic_proxy_abs_residual=error_stats(abs(residual[dynamic])),
              others_abs_residual=error_stats(abs(residual[~dynamic])),
              J_singular_values=s.tolist(),normal_equation_kappa=float((s[0]/s[-1])**2),
              J_scaled_10m_singular_values=sn.tolist(),scaled_normal_equation_kappa=float((sn[0]/sn[-1])**2))
    (out/"pair_128_129.json").write_text(json.dumps(diag,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","data-root","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    diagnose(a.archive,a.data_root,a.out)
