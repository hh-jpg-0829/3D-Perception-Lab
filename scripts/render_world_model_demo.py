"""Render a scene clip with frozen M7/T3 predictions and time-matched nuScenes evidence."""

import argparse
import hashlib
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SEED = 20261204
THRESHOLD = 0.5
SOURCES = {
    "mini_model.py", "mini_train.py", "full_training_data.py", "v24_model.py",
    "v24_attention.py", "v24_full_inputs.py", "v23_full_motion_prior.py",
    "full_motion_prior.py", "full_recovery.py",
}
BG, CARD, BORDER = "#0b1421", "#111f31", "#26374b"
TEXT, MUTED = "#ecf6ff", "#a8b9cd"
CYAN, ORANGE, GREEN, OVERLAP = "#55d8ed", "#ffad66", "#8de4a1", "#f7e393"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@contextmanager
def formal_file(path, name):
    if path.is_dir():
        with (path / name).open("rb") as source:
            yield source
    else:
        with ZipFile(path) as archive, archive.open(f"run/dataset_verified/{name}") as source:
            yield source


def formal_rows(path, name, anchors):
    matches = {}
    with formal_file(path, name) as source:
        for line in source:
            row = json.loads(line)
            if row["anchor"] in anchors:
                if row["anchor"] in matches:
                    raise ValueError(f"Duplicate formal anchor in {name}: {row['anchor']}")
                matches[row["anchor"]] = row
    if set(matches) != anchors:
        raise ValueError(f"Clip contains anchors absent from formal {name}")
    return matches


def validate_clip(dataset, scene, start, count, formal_manifest):
    available = sorted(
        (row for row in dataset.rows if row["scene"] == scene),
        key=lambda row: row["anchor_us"],
    )
    if start is None:
        first = 0
    else:
        first = next((i for i, row in enumerate(available) if row["anchor"] == start), -1)
    if first < 0 or len(available[first:first + count]) != count:
        raise ValueError("The requested clip is absent or extends beyond complete scene windows")
    clip = available[first:first + count]
    anchors = {row["anchor"] for row in clip}
    inputs = formal_rows(formal_manifest, "inputs.jsonl", anchors)
    targets = formal_rows(formal_manifest, "targets.jsonl", anchors)
    timestamps = [row["anchor_us"] for row in clip]
    if any(not 350_000 <= right - left <= 650_000 for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("Choose consecutive 2 Hz keyframes without gaps")
    for row in clip:
        anchor = row["anchor"]
        reference = inputs[anchor]
        target = targets[anchor]
        if reference["split"] != "val" or target["split"] != "val":
            raise ValueError(f"{anchor} is outside the frozen official validation split")
        if any(row[k] != reference[k] for k in ("scene", "anchor_us", "history")):
            raise ValueError(f"Local sensor history differs from formal roster for {anchor}")
        if target["targets"] != dataset.labels[anchor]["targets"]:
            raise ValueError(f"Local target timestamps or tokens differ for {anchor}")
        future = target["targets"][-1]
        if future["offset"] != 10:
            raise ValueError(f"No exact +10 sweep reference for {anchor}")
    return clip


def check_checkpoints(args, inference_sources):
    freeze = json.loads(args.freeze.read_bytes())
    current = inference_sources()
    if freeze["threshold"] != THRESHOLD or any(
        current[name] != freeze["inference_sources_sha256"].get(name) for name in SOURCES
    ):
        raise ValueError("Inference source or probability threshold differs from the formal receipt")
    checks = {}
    for group, path in (("M7", args.m7), ("T3", args.t3)):
        sha = digest(path)
        if freeze["candidates"].get(group, {}).get(str(SEED)) != sha:
            raise ValueError(f"{group} checkpoint SHA-256 differs from the formal receipt")
        checks[group] = {
            "sha256": sha,
            "proof": freeze["checkpoint_proof"][f"{group}/{SEED}"],
        }
    return checks


def font(size, bold=False):
    family = ("DejaVuSans-Bold.ttf", "segoeuib.ttf") if bold else ("DejaVuSans.ttf", "segoeui.ttf")
    for name in family:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def rgba(r, g, b, a=255):
    return np.asarray([r, g, b, a], dtype=np.uint8)


def canopy(occupied, *, free=None, sector=None, prediction=None, dynamic=None,
           measured_dynamic=None, reference=False):
    """Use raw grid cells; do not dilate, smooth, or fill any predictions."""
    cells = np.empty((*occupied.shape, 4), np.uint8)
    cells[...] = rgba(8, 18, 31)
    if free is not None:
        cells[free] = rgba(19, 41, 61)
    if sector is not None:
        cells[sector] = rgba(41, 33, 39)
    if prediction is not None:
        cells[prediction & sector] = rgba(84, 187, 218)
    cells[occupied] = rgba(148, 177, 201) if reference or prediction is not None else rgba(115, 172, 199)
    if dynamic is not None:
        cells[dynamic] = rgba(141, 228, 161) if reference else rgba(255, 173, 102)
    if measured_dynamic is not None:
        cells[measured_dynamic] = rgba(141, 228, 161)
        cells[measured_dynamic & dynamic] = rgba(247, 227, 147)
    return Image.fromarray(np.flip(cells, (0, 1)), "RGBA").resize((272, 272), Image.Resampling.NEAREST)


def panel(canvas, box_x, index, title, subtitle, atlas, *, show_sector=False):
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((box_x, 120, box_x + 292, 472), radius=14, fill=CARD, outline=BORDER)
    draw.text((box_x + 13, 135), f"{index:02}", font=font(14, True), fill=CYAN)
    draw.text((box_x + 43, 132), title, font=font(19, True), fill=TEXT)
    draw.text((box_x + 13, 160), subtitle, font=font(14), fill=MUTED)
    x0, y0 = box_x + 10, 184
    size = atlas.width
    overlays = Image.new("RGBA", atlas.size)
    layer = ImageDraw.Draw(overlays)
    for offset in (68, 136, 204):
        layer.line((0, offset, size, offset), fill=(162, 194, 220, 26))
        layer.line((offset, 0, offset, size), fill=(162, 194, 220, 26))
    if show_sector:
        edge = round(size * math.tan(math.radians(15)))
        for sign in (-1, 1):
            layer.line((size // 2, size - 1, size // 2 + sign * edge, 0), fill=(255, 173, 102, 170))
    layer.polygon(((size // 2, size - 8), (size // 2 - 4, size - 2), (size // 2 + 4, size - 2)), fill=TEXT)
    atlas.alpha_composite(overlays)
    canvas.paste(atlas, (x0, y0))
    draw.rectangle((x0, y0, x0 + size - 1, y0 + size - 1), outline=BORDER)
    draw.text((x0, y0 + size + 2), "Left 20 m", font=font(11), fill=MUTED)
    draw.text((x0 + size - 55, y0 + size + 2), "Right 20 m", font=font(11), fill=MUTED)


def render(scene, frame_number, frames, record, arrays, sector):
    im = Image.new("RGB", (1240, 540), BG)
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((22, 19, 101, 42), radius=7, outline=CYAN)
    draw.text((33, 22), "REAL DATA", font=font(12, True), fill=CYAN)
    draw.text((111, 21), "nuScenes  /  MULTIMODAL BEV", font=font(13, True), fill=MUTED)
    draw.text((22, 50), "Seeing through a LiDAR gap", font=font(39, True), fill=TEXT)
    draw.text((24, 99), "LiDAR + front camera + front radar  •  40 m forward × 40 m across  •  0.25 m grid",
              font=font(14), fill=MUTED)
    block_x = 855
    draw.text((block_x, 28), f"{scene}   |   FRAME {frame_number:02}/{frames:02}", font=font(16, True), fill=CYAN)
    draw.text((block_x, 54), f"t +{record['clip_seconds']:.2f} s     future +{record['future_ms'] / 1000:.3f} s",
              font=font(17, True), fill=TEXT)
    draw.text((block_x, 79), f"anchor  {record['anchor'][:12]}…", font=font(13), fill=MUTED)

    observed = arrays["damaged"][0].astype(bool)
    occupied = arrays["m7_occ"] >= THRESHOLD
    moving = arrays["m7_dynamic"] >= THRESHOLD
    future_prediction = arrays["t3_dynamic"] >= THRESHOLD
    future_reference = arrays["future_dynamic"] if record["future_annotation_sample"] else None
    panel(im, 22, 1, "Damaged LiDAR", "Current sweep  /  30° sector removed",
          canopy(observed, free=arrays["damaged"][1].astype(bool), sector=sector), show_sector=True)
    panel(im, 323, 2, "M7 current recovery", "Observed return + inferred cells",
          canopy(observed, free=arrays["damaged"][1].astype(bool), sector=sector,
                 prediction=occupied, dynamic=moving & sector), show_sector=True)
    panel(im, 624, 3, "T3 future dynamics", "+10 sweeps  /  clean input + GT overlay",
          canopy(arrays["current_occ"], dynamic=future_prediction, measured_dynamic=future_reference))
    subtitle = "+10 sweeps  /  moving-box returns" if record["future_annotation_sample"] else "Exact-sweep motion labels unavailable"
    panel(im, 925, 4, "Measured future", subtitle,
          canopy(arrays["future_occ"], free=arrays["future_free"], dynamic=arrays["future_dynamic"], reference=True))

    for x, color, label in ((24, "#94b1c9", "Measured occupied"), (208, "#29516a", "Observed free"),
                            (366, CYAN, "M7 occupied score ≥ 0.5"), (591, ORANGE, "Dynamic score ≥ 0.5"),
                            (805, GREEN, "Return in moving box"), (1022, OVERLAP, "Prediction ∩ return")):
        draw.rounded_rectangle((x, 491, x + 12, 503), radius=3, fill=color)
        draw.text((x + 19, 487), label, font=font(13), fill=TEXT)
    draw.text((24, 517), "Frozen full-val checkpoints  ·  Recorded mini sensor clip  ·  Simulated current-scan dropout",
              font=font(12), fill=MUTED)
    draw.text((1216, 517), "Derived from nuScenes · Motional · CC BY-NC-SA 4.0",
              font=font(12), fill=MUTED, anchor="ra")
    return im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)


def run(args):
    import torch
    from mini_train import probabilities, stack
    from v23_full_bev_eval import inference_sources, load_model_views
    from perception_lab.world_model.full_training_data import FullDataset
    from perception_lab.world_model.mini_geometry import GRID

    if args.output.exists() or (args.receipt and args.receipt.exists()) or (args.arrays and args.arrays.exists()):
        raise FileExistsError("Choose new output, evidence and raw-array paths")
    if args.frames < 2 or not 1 <= args.fps <= 12:
        raise ValueError("Use at least two frames and a playback rate between 1 and 12 fps")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(args.device)
    model_checks = check_checkpoints(args, inference_sources)
    data = FullDataset(args.root, args.manifest, args.split, args.cache, "M7", SEED, kernel=args.kernel)
    clip = validate_clip(data, args.scene, args.start_anchor, args.frames, args.formal_manifest)
    m7, _ = load_model_views("M7", args.m7, device, data)
    t3, view = load_model_views("T3", args.t3, device, data, **model_checks["T3"]["proof"]["model_options"])
    data.prepare_labels()
    coordinates = (np.arange(GRID.shape[0]) + 0.5) * GRID.resolution
    angles = np.rad2deg(np.arctan2((coordinates + GRID.y[0])[None, :], (coordinates + GRID.x[0])[:, None]))
    sector = (angles >= -15) & (angles < 15)
    frames, records = [], []
    if args.arrays:
        args.arrays.mkdir(parents=True, exist_ok=False)
    for i, row in enumerate(clip, 1):
        anchor = row["anchor"]
        if data.sector_center(anchor) != 0:
            raise ValueError("The demo requires the formal fixed forward mask")
        clean = view.observation(row)
        damaged = data.lidar(anchor, anchor, 0.0)
        future_input = stack([clean], device)
        posterior_input = dict(future_input)
        posterior_input["lidar"] = torch.cat(
            (future_input["lidar"][:, :3], torch.from_numpy(damaged)[None, None].to(device)), dim=1,
        )
        with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
            post = probabilities(m7(posterior_input, task="posterior", intervention="clean"))
            forecast = probabilities(t3(future_input, task="future", intervention="clean"))
        truth = data.truth(row, clean["lidar"][-1])
        future = data.labels[anchor]["targets"][-1]
        arrays = {
            "damaged": damaged,
            "m7_occ": post["occ"][0, 0], "m7_dynamic": post["dynamic"][0, 0],
            "m7_uncertainty": post["uncertainty"][0, 0],
            "t3_occ": forecast["occ"][0, 2], "t3_dynamic": forecast["dynamic"][0, 2],
            "current_occ": truth["occ"][0], "future_occ": truth["occ"][3],
            "future_free": truth["free"][3], "future_dynamic": truth["occ"][3] & truth["dynamic"][3],
        }
        record = {
            "anchor": anchor,
            "anchor_us": row["anchor_us"],
            "clip_seconds": (row["anchor_us"] - clip[0]["anchor_us"]) / 1_000_000,
            "history": row["history"],
            "future_lidar": future["lidar"],
            "future_annotation_sample": future["annotation_sample"],
            "future_ms": future["delta_us"] / 1000,
            "masked_measured_cells": int(np.count_nonzero(arrays["current_occ"] & sector)),
            "visible_cells_in_masked_bev": int(np.count_nonzero(damaged[0].astype(bool) & sector)),
            "m7_inferred_cells": int(np.count_nonzero((arrays["m7_occ"] >= THRESHOLD) & sector)),
            "t3_dynamic_cells": int(np.count_nonzero(arrays["t3_dynamic"] >= THRESHOLD)),
            "future_dynamic_cells": int(np.count_nonzero(arrays["future_dynamic"])) if truth["annotated"][3] else None,
        }
        if args.arrays:
            with (args.arrays / (anchor + ".npz")).open("xb") as output:
                np.savez_compressed(output, **arrays)
        frames.append(render(args.scene, i, args.frames, record, arrays, sector))
        records.append(record)
        print(json.dumps({k: v for k, v in record.items() if k != "history"}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        frames[0].save(output, format="GIF", save_all=True, append_images=frames[1:],
                       duration=round(1000 / args.fps), loop=0, disposal=2, optimize=True)
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("x", encoding="utf-8") as output:
            json.dump({
                "scene": args.scene, "dataset": data.meta.name, "formal_split": "val",
                "seed": SEED, "threshold": THRESHOLD, "device": str(device), "torch": str(torch.__version__),
                "frame_count": len(records), "fps": args.fps, "mask_degrees": [-15, 15],
                "checkpoint_receipt_sha256": digest(args.freeze),
                "renderer_sha256": digest(Path(__file__)),
                "traversal_sha256": digest(args.kernel) if args.kernel else None,
                "models": model_checks, "frames": records, "gif_sha256": digest(args.output),
            }, output, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "formal-manifest", "cache", "freeze", "m7", "t3", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("kernel", "receipt", "arrays"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--start-anchor", help="Start at this complete LIDAR_TOP sample_data token")
    parser.add_argument("--split", default="mini_smoke", choices=("mini_smoke", "val"))
    parser.add_argument("--frames", type=int, default=12, help="Consecutive 2 Hz keyframes")
    parser.add_argument("--fps", type=int, default=4, help="Display rate, independent of sensor acquisition")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
