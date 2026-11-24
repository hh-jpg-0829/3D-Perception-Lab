"""KITTI image_2 overlays and a paired 6DoF extrinsic-displacement experiment."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageDraw
import yaml

from perception_lab.fusion.projection import (
    perturb_calibration, pixel_displacements, project_lidar, read_odometry_calibration,
)
from perception_lab.pointcloud import load_kitti_bin
from perception_lab.pointcloud.pipeline import load_pipeline_config, run_pipeline


PROJECT = Path(__file__).resolve().parents[1]
AXES = ("roll", "pitch", "yaw", "tx", "ty", "tz")
BANDS = ("near", "middle", "far", "all")
DEPTH_MAX_M = 60.0  # Fixed visualization limit shared by all frames.


def summary(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return dict(n=0, mean=None, median=None, p95=None)
    median, p95 = np.percentile(a, [50, 95], method="linear")
    return dict(n=len(a), mean=float(a.mean()), median=float(median), p95=float(p95))


def csv_file(path, rows, columns):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def covered_pixels(uv, width):
    pixels = np.floor(uv).astype(np.intp)
    return np.unique(pixels[:, 1] * width + pixels[:, 0]).size


def display_samples(projection, width, height):
    """Return pixels and nominal projection indices for visible 1-pixel-radius cross markers."""
    uv = np.floor(projection.uv).astype(np.intp)
    centers = np.arange(len(uv), dtype=np.intp)
    pixel_ids, point_ids = [], []
    for du, dv in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
        x, y = uv[:,0] + du, uv[:,1] + dv
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        pixel_ids.append(y[inside] * width + x[inside])
        point_ids.append(centers[inside])
    pix = np.concatenate(pixel_ids)
    points = np.concatenate(point_ids)
    order = np.lexsort((projection.rows[points], projection.depth[points], pix))
    _, first = np.unique(pix[order], return_index=True)
    chosen = order[first]
    return pix[chosen], points[chosen]


def render_overlays(image, projection, raw_labels, target, frame_name):
    w, h = image.size
    flat, indices = display_samples(projection, w, h)
    depth = projection.depth
    depth_colors = matplotlib.colormaps["viridis"](np.clip(depth / DEPTH_MAX_M, 0, 1), bytes=True)[:,:3]
    labels = raw_labels[projection.rows]
    categories = np.empty((len(labels), 3), dtype=np.uint8)
    categories[labels == -3] = [195,195,195]  # Original point outside Stage 2 ROI
    categories[labels == -2] = [24,180,130]
    categories[labels == -1] = [255,110,35]
    cluster = labels >= 0
    categories[cluster] = matplotlib.colormaps["tab20"](labels[cluster] % 20, bytes=True)[:,:3]
    for name, colors in (("depth",depth_colors),("geometry",categories)):
        rgb = np.array(image)
        rgb.reshape(-1, 3)[flat] = colors[indices]
        # A separate footer preserves the original pixel coordinate system.
        canvas = Image.new("RGB", (max(w, 640), h + 52), (30, 34, 38))
        canvas.paste(Image.fromarray(rgb), (0,0))
        draw = ImageDraw.Draw(canvas)
        draw.text((8,h+3), f"KITTI Odometry {frame_name} | image_2 | " + (
            "cam0 depth (m)" if name=="depth" else "Stage 2 geometric predictions"), fill="white")
        if name == "depth":
            gradient = matplotlib.colormaps["viridis"](np.linspace(0,1,210), bytes=True)[:,:3]
            canvas.paste(Image.fromarray(np.repeat(gradient[None,:,:], 10, axis=0)), (10,h+26))
            draw.text((226,h+23), "0 m (purple) to 60+ m (yellow)", fill="white")
        else:
            for x, color, label in ((8,(195,195,195),"outside ROI"),(138,(24,180,130),"ground"),
                                     (239,(255,110,35),"noise"),(332,(31,119,180),"clusters (IDs, cyclic palette)")):
                draw.rectangle((x,h+26,x+10,h+36),fill=color)
                draw.text((x+15,h+24),label,fill="white")
        canvas.save(target/f"{name}.png")


def conditions(config):
    for axis in AXES:
        rotation = axis in AXES[:3]
        magnitude = config["rotation_deg"] if rotation else config["translation_m"]
        for direction, factor in (("negative",-1),("positive",1)):
            amount = factor * magnitude
            yield f"{axis}_{direction}", axis, amount, "deg" if rotation else "m", (
                np.deg2rad(amount) if rotation else amount)


def evaluate(raw, image, calib, settings, pipeline_config, key, target):
    xyz = np.ascontiguousarray(raw[:, :3], dtype=np.float64)
    width, height = image.size
    area = width * height
    distance = np.linalg.norm(xyz, axis=1)
    lo, hi = settings["range_edges_m"]
    band = np.select([distance < lo, distance <= hi], [0,1], default=2).astype(np.uint8)
    start = perf_counter()
    nominal = project_lidar(xyz, calib, image.size, min_depth=settings["min_depth"])
    nominal_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    groups = run_pipeline(raw, pipeline_config)
    pipeline_ms = (perf_counter() - start) * 1000
    raw_labels = np.full(len(raw), -3, dtype=np.int32)
    raw_labels[groups.roi_rows] = groups.point_labels
    payload = dict(range_m=distance, range_band=band, nominal_rows=nominal.rows,
                   nominal_uv=nominal.uv, nominal_depth_m=nominal.depth, geometric_label=raw_labels)
    rows = []
    sweep_start = perf_counter()
    for condition, axis, amount, unit, delta in conditions(settings):
        t0 = perf_counter()
        changed = perturb_calibration(calib, axis, delta)
        proj = project_lidar(xyz, changed, image.size, min_depth=settings["min_depth"])
        common, disp = pixel_displacements(nominal, proj)
        elapsed = (perf_counter()-t0) * 1000
        payload[condition + "_rows"] = common
        payload[condition + "_px"] = disp
        for b, label in enumerate(BANDS):
            if label == "all":
                nom_uv, alt_uv, sample = nominal.uv, proj.uv, disp
            else:
                nom_uv = nominal.uv[band[nominal.rows] == b]
                alt_uv = proj.uv[band[proj.rows] == b]
                sample = disp[band[common] == b]
            stats = summary(sample)
            nom_px = covered_pixels(nom_uv,width)
            alt_px = covered_pixels(alt_uv,width)
            rows.append(key | dict(condition=condition, axis=axis, amount=amount, unit=unit, band=label,
                nominal_visible=len(nom_uv), perturbed_visible=len(alt_uv), common=stats["n"],
                nominal_pixels=nom_px, perturbed_pixels=alt_px, image_pixels=area,
                nominal_coverage=nom_px/area, perturbed_coverage=alt_px/area,
                mean_px=stats["mean"], median_px=stats["median"], p95_px=stats["p95"],
                perturb_project_match_ms=elapsed))
    sweep_ms = (perf_counter()-sweep_start)*1000
    io_start = perf_counter()
    np.savez_compressed(target/"displacements.npz", **payload)
    render_overlays(image, nominal, raw_labels, target, f"{key['sequence']}/{key['frame']}")
    return rows, dict(raw_points=len(raw), visible_nominal=len(nominal.rows),
        nominal_coverage=covered_pixels(nominal.uv,width)/area, width=width, height=height,
        outside_roi_visible=int(np.count_nonzero(raw_labels[nominal.rows] == -3)),
        ground_visible=int(np.count_nonzero(raw_labels[nominal.rows] == -2)),
        noise_visible=int(np.count_nonzero(raw_labels[nominal.rows] == -1)),
        clustered_visible=int(np.count_nonzero(raw_labels[nominal.rows] >= 0)),
        nominal_project_ms=nominal_ms, pipeline_ms=pipeline_ms, sweep_including_stats_ms=sweep_ms,
        overlay_and_npz_ms=(perf_counter()-io_start)*1000)


def aggregate(rows, frames, output, settings):
    combined = []
    for condition, axis, amount, unit, _ in conditions(settings):
        samples = {b: [] for b in BANDS}
        for frame in frames:
            if frame["status"] != "ok":
                continue
            path = output/"frames"/(frame["sequence"]+"_"+frame["frame"])/"displacements.npz"
            with np.load(path, allow_pickle=False) as raw:
                values = raw[condition+"_px"]
                ids = raw["range_band"][raw[condition+"_rows"]]
            samples["all"].append(values)
            for i, band in enumerate(BANDS[:3]):
                samples[band].append(values[ids==i])
        for band in BANDS:
            selected = [r for r in rows if r["condition"]==condition and r["band"]==band]
            pooled = summary(np.concatenate(samples[band]) if samples[band] else [])
            record = dict(condition=condition, axis=axis, amount=amount, unit=unit, band=band,
                          successful_frames=len(selected), **{"point_"+k:v for k,v in pooled.items()})
            for key in ("mean_px","median_px","p95_px","nominal_visible","perturbed_visible","common",
                        "nominal_coverage","perturbed_coverage","perturb_project_match_ms"):
                stats = summary([r[key] for r in selected if r[key] is not None])
                record.update({f"frame_{key}_{k}":v for k,v in stats.items()})
            combined.append(record)
    return combined


def plot_summary(rows, output, edges):
    fig = Figure(figsize=(12,7),layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2,3, sharex=True)
    for axis, name in zip(axes.flat, AXES, strict=True):
        for direction, marker, color in (("negative","o","#205983"),("positive","x","#a74419")):
            records = [r for r in rows if r["condition"]==f"{name}_{direction}" and r["band"]!="all"]
            if not records:
                continue
            for metric, style in (("mean","-"),("p95","--")):
                y = [np.nan if r[f"point_{metric}"] is None else r[f"point_{metric}"] for r in records]
                amount = records[0]["amount"]
                axis.plot(range(3),y,style,marker=marker,color=color,
                          label=f"{amount:+g} {records[0]['unit']} {metric}")
        axis.set_title(name)
        axis.set_xticks(range(3),[f"<{edges[0]:g}",f"{edges[0]:g}-{edges[1]:g}",f">{edges[1]:g}"])
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.18)
        axis.legend(fontsize=8)
    fig.supxlabel("Velodyne Euclidean range (m)")
    fig.supylabel("Pixel displacement on common in-image points (px)")
    fig.suptitle("KITTI Odometry | right-multiplied LiDAR-frame perturbations")
    fig.savefig(output/"displacement_by_range.png",dpi=150)


def run(root, scope_path, config_path, pipeline_path, output):
    started = datetime.now(timezone.utc).isoformat()
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    edges = np.asarray(settings["range_edges_m"])
    for field in ("rotation_deg","translation_m","min_depth"):
        if not np.isfinite(settings[field]) or settings[field] <= 0:
            raise ValueError(f"Invalid {field}")
    if edges.shape!=(2,) or not np.isfinite(edges).all() or not 0 < edges[0] < edges[1]:
        raise ValueError("Expected two positive increasing range limits")
    scope = json.loads(scope_path.read_bytes())
    pipeline_config = load_pipeline_config(pipeline_path)
    if not root.is_dir():
        raise ValueError(f"Unavailable data root: {root}")
    files = [scope_path, config_path, pipeline_path, Path(__file__), *sorted((PROJECT/"src/perception_lab").rglob("*.py"))]
    fingerprints = {str(p.resolve()):sha256(p.read_bytes()).hexdigest() for p in files}
    output.mkdir(parents=True,exist_ok=False)
    (output/"frames").mkdir()
    frames, rows = [], []
    layout = scope["dataset_layout"]
    for seq, requested in scope["sequences"].items():
        if "image_2" not in requested:
            continue
        lower, upper = requested["image_2"]
        if not requested["scans"][0] <= lower <= upper <= requested["scans"][1]:
            raise ValueError("Image frame range outside declared scan range")
        for frame in range(lower,upper+1):
            key = dict(sequence=seq,frame=f"{frame:06d}")
            args = dict(sequence=seq,frame=frame)
            frame_start = perf_counter()
            try:
                image_path = root/layout["image_2"].format(**args)
                with Image.open(image_path) as source:
                    if source.format!="PNG":
                        raise ValueError("image_2 must be PNG")
                    image = source.convert("RGB")
                calibration = read_odometry_calibration(root/layout["calib"].format(**args))
                raw = load_kitti_bin(root/layout["scan"].format(**args))
            except (ValueError, OSError) as error:
                frames.append(key | dict(status="input_issue",error=str(error),total_ms=(perf_counter()-frame_start)*1000))
                continue
            load_ms = (perf_counter()-frame_start)*1000
            with TemporaryDirectory(dir=output/"frames") as tmp:
                staged = Path(tmp)/"result"
                staged.mkdir()
                try:
                    frame_rows, info = evaluate(raw,image,calibration,settings,pipeline_config,key,staged)
                except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
                    frames.append(key | dict(status="processing_failed",error=str(error),load_ms=load_ms,
                                             total_ms=(perf_counter()-frame_start)*1000))
                    continue
                staged.rename(output/"frames"/f"{seq}_{frame:06d}")
            rows.extend(frame_rows)
            frames.append(key | dict(status="ok",error="",load_ms=load_ms,**info,total_ms=(perf_counter()-frame_start)*1000))
            print(f"{seq}/{frame:06d}: {info['visible_nominal']}/{len(raw)} nominal visible",flush=True)
    columns = ["sequence","frame","condition","axis","amount","unit","band","nominal_visible",
        "perturbed_visible","common","nominal_pixels","perturbed_pixels","image_pixels","nominal_coverage",
        "perturbed_coverage","mean_px","median_px","p95_px","perturb_project_match_ms"]
    csv_file(output/"per_frame_perturbation.csv",rows,columns)
    csv_file(output/"frames.csv",frames,list(dict.fromkeys(k for f in frames for k in f)) or ["sequence","frame","status"])
    combined = aggregate(rows,frames,output,settings)
    csv_file(output/"summary.csv",combined,list(combined[0]))
    ok = [f for f in frames if f["status"]=="ok"]
    count_errors = sum(f["status"]=="processing_failed" for f in frames)
    frame_stats = []
    for k in ("load_ms","nominal_project_ms","pipeline_ms","sweep_including_stats_ms","overlay_and_npz_ms",
              "total_ms","raw_points","visible_nominal","nominal_coverage","outside_roi_visible",
              "ground_visible","noise_visible","clustered_visible"):
        frame_stats.append(dict(metric=k, **summary([f[k] for f in ok])))
    csv_file(output/"frame_summary.csv",frame_stats,list(frame_stats[0]))
    if ok:
        plot_summary(combined,output,edges)
    complete = bool(frames) and len(ok)==len(frames)
    meta = dict(requested=len(frames), attempted=len(ok)+count_errors, succeeded=len(ok),
                processing_failed=count_errors if ok or count_errors else None,
                input_issues=len(frames)-len(ok)-count_errors, complete=complete, settings=settings,
                stage2_parameters=pipeline_config, root=str(root.resolve()), scope=scope["sequences"],
                coverage="unique floored center pixels / (image width * height); in-image duplicates retained for displacement",
                display="radius 1px cross markers; camera depth z-buffer, original row breaks exact depth ties",
                ranges="Velodyne Euclidean; lower and upper limits both in middle bin",
                comparison="common original raw scan rows visible in nominal and perturbed images",
                summaries="point_* pools individual point displacements; frame_* gives each defined frame equal weight",
                first_class_colors="Stage 2 geometric labels, outside ROI=-3, ground=-2, noise=-1, cluster IDs >=0",
                started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip(),
                command=[sys.executable,*sys.argv], numpy=np.__version__, python=sys.version,
                cpu=platform.processor(), source_sha256=fingerprints)
    with (output/"run_meta.json").open("x",encoding="utf-8") as f:
        json.dump(meta,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(f"{len(ok)}/{len(frames)} matching frames completed: {output}",flush=True)
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--scope",type=Path,default=PROJECT/"configs/v2_dataset_scope.json")
    parser.add_argument("--config",type=Path,default=PROJECT/"configs/fusion_kitti.yaml")
    parser.add_argument("--pipeline-config",type=Path,default=PROJECT/"configs/perception_kitti.yaml")
    args = parser.parse_args()
    sys.exit(0 if run(args.data_root,args.scope,args.config,args.pipeline_config,args.output_dir) else 2)
