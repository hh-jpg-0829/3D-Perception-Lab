"""Render the README's four KITTI panels from a raw scan and two archived experiment outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from perception_lab.pointcloud import load_kitti_bin
from perception_lab.pointcloud.pipeline import load_pipeline_config, run_pipeline


def build(scan, config, overlay, trajectory, output):
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("Choose a fresh output PNG and manifest path")
    result = run_pipeline(load_kitti_bin(scan), load_pipeline_config(config))
    fig = Figure(figsize=(13.4, 8.1), layout="constrained")
    FigureCanvasAgg(fig)
    (profile, boxes), (panel, track) = fig.subplots(2, 2)
    ink, teal, orange = "#263743", "#067364", "#b04419"
    for ax, name in zip((profile, boxes, panel, track),
                         ("A   Ground profile  /  04 · 000000", "B   Cluster footprints  /  04 · 000000",
                          "C   LiDAR depth on image_2  /  04 · 000000", "D   Odometry  /  07 · 327–476"),
                         strict=True):
        ax.set_title(name, loc="left", color=ink, fontsize=13, fontweight="bold", pad=10)
    for ground, color, label in ((False, "#a2a9aa", "Other ROI returns"), (True, teal, "Predicted ground")):
        xyz = result.roi[result.ground_mask == ground]
        profile.scatter(xyz[:, 0], xyz[:, 2], s=.6, c=color, linewidths=0, label=label)
    for edge in (5, 20):
        profile.axvline(edge, color=ink, lw=.9, ls="--")
    profile.set(xlim=(-10,35), ylim=(-2.5,2), xlabel="LiDAR X forward (m)", ylabel="LiDAR Z up (m)")
    profile.legend(loc="upper right", markerscale=5, fontsize=9)
    vox = result.voxel_points
    boxes.scatter(vox[:,0], vox[:,1], s=1, color="#737e88", linewidths=0)
    for box in result.boxes:
        boxes.add_patch(Rectangle(box.minimum[:2], box.size[0], box.size[1], fill=False,
                                  edgecolor=orange, linewidth=.95))
    boxes.set(xlim=(-10,35), ylim=(-12,12), xlabel="LiDAR X forward (m)", ylabel="LiDAR Y left (m)", aspect="equal")
    boxes.text(.015,.02,f"{len(result.boxes)} retained boxes", transform=boxes.transAxes,
               bbox=dict(facecolor="white",edgecolor="none",alpha=.9), fontsize=9)
    with Image.open(overlay) as image:
        panel.imshow(np.asarray(image.convert("RGB")))
    panel.set_axis_off()
    with np.load(trajectory, allow_pickle=False) as data:
        ids = data["07_ids"]
        if not np.array_equal(ids, np.arange(327,477)):
            raise ValueError("Expected the frozen 07 window for this overview")
        ref, estimate = data["07_reference"], data["07_C_constant_velocity_poses"]
        segments = data["07_C_constant_velocity_segments"]
        track.plot(ref[:,0,3], ref[:,1,3], color=ink, lw=3, label="Reference")
        for i, seg in enumerate(np.unique(segments[segments >= 0])):
            rows = np.flatnonzero(segments == seg)
            anchored = ref[rows[0]] @ estimate[rows]
            track.plot(anchored[:,0,3], anchored[:,1,3], "--", color=orange, lw=2,
                       label="Mixed voxels + CV" if i == 0 else None)
    track.set(xlabel="Initial LiDAR X (m)",ylabel="Initial LiDAR Y (m)",aspect="equal")
    track.legend(loc="upper left",fontsize=8)
    for ax in (profile,boxes,track):
        ax.grid(visible=True,alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=145,facecolor="white")
    provenance = dict(input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (scan, config, overlay, trajectory)},
                      roi_points=len(result.ground_mask),
                      predicted_ground=int(result.ground_mask.sum()), boxes=len(result.boxes),
                      trajectory_frames=len(ids), image_processing="Original rendered depth overlay scaled to panel")
    output.with_suffix(".json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("scan", "config", "overlay", "trajectory", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args=parser.parse_args()
    build(args.scan,args.config,args.overlay,args.trajectory,args.output)
