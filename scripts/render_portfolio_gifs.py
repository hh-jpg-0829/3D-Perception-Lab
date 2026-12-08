"""Render a synchronized nuScenes camera/CenterPoint comparison from frozen evidence."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]
from perception_lab.world_model.full_detector_input import array_sha
from perception_lab.world_model.full_recovery import (
    centerpoint_input, freeze_history, projected_xyz, select_budget, visible_detector_input,
)
from perception_lab.world_model.full_training_data import FullDataset
from perception_lab.world_model.mini_geometry import RAY_STRIDE, lidar_features, local_points, rigid, sector_rows
from scripts.v23_full_recovery_eval import candidate_observations, posterior_for


SIZE = (1248, 784)
BG, CARD, BORDER = "#0b1421", "#111f31", "#27394e"
INK, MUTED, CYAN = "#f0f5fa", "#a6b7c6", "#55d8ed"
ORANGE, GREEN = "#ffad66", "#8de4a1"
POINTS, ROAD, MASK = "#50667b", "#0b1625", "#243245"
PLOT = (52.0, 13.0)  # x forward, signed y left (metres)
BUDGET = 512
RECOVERY_SEED = 20261207
SCORE_MIN = .30
CAR_NAMES = {"vehicle.car": "car", "vehicle.truck": "truck", "vehicle.bus.rigid": "bus", "vehicle.bus.bendy": "bus"}


def json_bytes(path):
    return json.loads(Path(path).read_bytes())


def load_boxes(path, tokens, expected_sha):
    """Read only selected result rows, while binding the full raw gzip stream to its receipt."""
    if not tokens or any(not re.fullmatch(r"[0-9a-f]{32}", token) for token in tokens):
        raise ValueError("Expected nonempty real nuScenes sample tokens")
    pattern = re.compile(rb'"(' + b'|'.join(t.encode() for t in sorted(tokens)) + rb')"\s*:\s*\[')
    digest = hashlib.sha256()
    boxes, buffer = {}, b""
    pending = None
    with gzip.open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
            if boxes.keys() == tokens:
                continue
            buffer += chunk
            while buffer:
                if pending is None:
                    match = pattern.search(buffer)
                    if not match:
                        buffer = buffer[-128:]
                        break
                    pending = match.group(1).decode("ascii")
                    buffer = buffer[match.end() - 1:]
                # Prediction fields are flat objects. No nested list occurs after the
                # last object's closing brace, so find the collection's final bracket.
                end = re.search(rb'(?:\}\s*\]|^\[\s*\])', buffer)
                if not end:
                    if len(buffer) > 2 << 20:
                        raise ValueError("Invalid prediction row")
                    break
                row = json.loads(buffer[:end.end()])
                if pending in boxes or any(b["sample_token"] != pending for b in row):
                    raise ValueError("Unexpected frozen prediction identity")
                boxes[pending] = row
                pending, buffer = None, buffer[end.end():]
    if digest.hexdigest() != expected_sha or boxes.keys() != tokens:
        raise ValueError("Frozen predictions or demo sample coverage differ from the receipt")
    return boxes


def read_evidence(archive_path, prediction_dir, methods, sequence):
    logs, predictions = {}, {}
    sample_tokens = {sample for sample, _ in sequence}
    windows = {row["anchor"]: row for _, row in sequence}
    with ZipFile(archive_path) as archive:
        def member(suffix):
            matches = [n for n in archive.namelist() if n.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous archived member: {suffix}")
            return archive.read(matches[0])

        frozen = json.loads(member("/eval_admitted_v1/frozen_candidates.json"))
        raw_inputs = member("/dataset_verified/inputs.jsonl")
        if hashlib.sha256(raw_inputs).hexdigest() != frozen["manifest_sha256"]["inputs.jsonl"]:
            raise ValueError("Official window manifest digest mismatch")
        verified = set()
        for line in io.BytesIO(raw_inputs):
            official = json.loads(line)
            anchor = official["anchor"]
            if anchor in windows:
                local = windows[anchor]
                if (official["scene"] != local["scene"] or official["split"] != "val" or official["history"] != local["history"]
                        or official["anchor_us"] != local["anchor_us"]):
                    raise ValueError("Demo history differs from the formal causal window")
                verified.add(anchor)
        if verified != windows.keys():
            raise ValueError("Official window manifest lacks part of the demo")
        for method in methods:
            arm = f"{method}__{BUDGET}"
            base = f"/centerpoint_recovery_v1/full/{arm}/"
            receipt = json.loads(member(base + "inference_receipt.json"))
            if receipt["method"] != method or receipt["budget"] != BUDGET or receipt["frames"] != 6019:
                raise ValueError("Unexpected frozen detector condition")
            raw = member(base + "frames.csv")
            if hashlib.sha256(raw).hexdigest() != receipt["frames_sha256"]:
                raise ValueError("Frozen detector log hash mismatch")
            logs[method] = {row["sample_token"]: row for row in csv.DictReader(io.StringIO(raw.decode("utf8")))
                            if row["sample_token"] in sample_tokens}
            print(f"Verifying {arm} original predictions", flush=True)
            predictions[method] = load_boxes(prediction_dir / f"{arm}.predictions.json.gz",
                                             sample_tokens, receipt["prediction_sha256"])
            if any(int(logs[method][k]["boxes"]) != len(boxes) for k, boxes in predictions[method].items()):
                raise ValueError("Frozen detector box count mismatch")
    return frozen, logs, predictions


def clip(dataset, scene, start, count):
    record, = [s for s in dataset.table("scene") if s["name"] == scene]
    allowed = json_bytes(ROOT / "configs/v23_full_scene_split.json")["val"]
    if scene not in allowed:
        raise ValueError("The clip must belong to the official Full Val split")
    sample_index = {s["token"]: s for s in dataset.table("sample")}
    chain = []
    token = record["first_sample_token"]
    while token:
        row = sample_index[token]
        if row["scene_token"] != record["token"] or len(chain) >= record["nbr_samples"]:
            raise ValueError("Broken scene keyframe chain")
        chain.append(token)
        token = row["next"]
    if start < 0 or count < 2 or start + count > len(chain):
        raise ValueError("Invalid continuous keyframe interval")
    rows = {dataset.sensors[r["anchor"]]["sample_token"]: r for r in dataset.rows if r["scene"] == scene}
    expected = chain[start:start + count]
    if not set(expected) <= rows.keys():
        raise ValueError("Each selected keyframe needs a complete causal window")
    return [(token, rows[token]) for token in expected]


def recover(data, row, model, view, device):
    anchor = row["anchor"]
    transform = data.transform(anchor, anchor)
    raw = data.raw_points(anchor)
    ego = raw.copy()
    ego[:, :3] = local_points(raw[:, :3], transform)
    hidden = sector_rows(ego[:, :3])
    visible = ego[~hidden]
    _, free = lidar_features(raw[~hidden], transform, RAY_STRIDE, data.kernel)
    pool = freeze_history(candidate_observations(data, row), row["anchor_us"])
    seed = int.from_bytes(hashlib.sha256(f"{RECOVERY_SEED}/{anchor}".encode()).digest()[:8], "little")
    posterior = posterior_for(model, view, row, device)
    lidar_visible = visible_detector_input(visible, transform)
    xyz_static, xyz_gated = (projected_xyz(pool, mode, seed) for mode in ("static", "gated"))
    outputs = []
    for xyz, score in ((xyz_static, None), (xyz_gated, None), (xyz_gated, posterior)):
        selection = select_budget(pool, xyz, free, BUDGET, seed=seed, posterior=score)
        selected = selection.xyz
        packed = lidar_visible
        if selection.status == "ok":
            added = centerpoint_input(np.empty((0, 4), visible.dtype), pool, selection, transform)
            packed = np.concatenate((lidar_visible, added))
        outputs.append((selected, array_sha(packed), selection.status, len(packed)))
    return visible[:, :3], outputs


def fonts():
    def face(name, size):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            return ImageFont.load_default(size=size)
    return {"hero": face("DejaVuSans-Bold.ttf", 29), "label": face("DejaVuSans-Bold.ttf", 17),
            "body": face("DejaVuSans.ttf", 14), "small": face("DejaVuSans.ttf", 12)}


def frame_bev(painter, bounds):
    x0, y0, x1, y1 = bounds
    x_max, y_max = PLOT
    scale = min((x1 - x0) / x_max, (y1 - y0) / (2 * y_max))
    left, middle = x0 + (x1 - x0 - scale * x_max) / 2, (y0 + y1) / 2

    def project(x, y):
        return left + x * scale, middle - y * scale

    rect = (*project(0, y_max), *project(x_max, -y_max))
    painter.rectangle(rect, fill=ROAD)
    reach = min(x_max, y_max / np.tan(np.deg2rad(15)))
    corners = [project(0, 0), project(reach, y_max), project(x_max, y_max),
               project(x_max, -y_max), project(reach, -y_max)]
    painter.polygon(corners, fill=MASK)
    for x in range(0, 51, 10):
        painter.line([project(x, y_max), project(x, -y_max)], fill=BORDER)
        u, v = project(x, -y_max)
        painter.text((u + 2, v + 2), str(x), fill=MUTED, font=FONTS["small"])
    for y in (-10, -5, 0, 5, 10):
        painter.line([project(0, y), project(x_max, y)], fill=BORDER)
    painter.rectangle(rect, outline=BORDER)
    return project, scale


def draw_points(draw, points, project, color, scale, thick=False):
    if len(points) == 0:
        return
    x, y, z = points.T
    valid = (x >= 0) & (x < PLOT[0]) & (np.abs(y) < PLOT[1]) & (z >= -.5) & (z < 3.5)
    origin_x, origin_y = project(0, 0)
    pixels = np.column_stack((origin_x + x[valid] * scale, origin_y - y[valid] * scale)).astype(int)
    coords = [tuple(row) for row in np.unique(pixels, axis=0)]
    draw.point(coords, fill=color)
    if thick:
        draw.point([(u, v - 1) for u, v in coords], fill=color)


def box_ego(box, ego_from_global):
    transform = ego_from_global @ rigid(box)
    width, length, _ = box["size"]
    local = np.asarray([[length, width, 0], [length, -width, 0],
                        [-length, -width, 0], [-length, width, 0]], dtype=float) * .5
    return transform[:3, 3], local_points(local, transform)


def box_outline(draw, corners, project, color, *, dash=False, width=2):
    if not ((corners[:, 0] >= 0) & (corners[:, 0] <= PLOT[0]) & (np.abs(corners[:, 1]) <= PLOT[1])).all():
        return
    edges = [np.asarray(project(x, y)) for x, y, _ in corners]
    for u, v in zip(edges, edges[1:] + edges[:1]):
        if dash:
            length = float(np.linalg.norm(v - u))
            if length:
                for step in np.arange(0, length, 6):
                    draw.line([tuple(u + (v - u) * step / length),
                               tuple(u + (v - u) * min(step + 3, length) / length)], fill=color, width=width)
        else:
            draw.line([tuple(u), tuple(v)], fill=color, width=width)


def camera_panel(frame, data, row, box):
    x0, y0, x1, y1 = box
    camera = row["history"][-1]["cam"]
    sample = data.sensors[camera]
    with Image.open(data.root / sample["filename"]) as media:
        photo = media.convert("RGB")
    base_size = photo.size
    photo.thumbnail((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
    cx, cy = x0 + (x1 - x0 - photo.width) // 2, y0 + (y1 - y0 - photo.height) // 2
    k = np.asarray(data.calib[sample["calibrated_sensor_token"]]["camera_intrinsic"])
    edge_slope = np.tan(np.deg2rad(15.0))
    near, far = 4.0, 50.0
    points = np.array([[near, near * edge_slope, 0], [far, far * edge_slope, 0],
                       [far, -far * edge_slope, 0], [near, -near * edge_slope, 0]])
    in_cam = local_points(points, np.linalg.inv(data.transform(camera, row["anchor"])))
    if (in_cam[:, 2] <= 0).any():
        raise ValueError("Sector projection crossed camera plane")
    projected = in_cam @ k.T
    projected = projected[:, :2] / projected[:, 2:3] * (np.asarray(photo.size) / base_size)
    overlay = Image.new("RGBA", photo.size)
    painter = ImageDraw.Draw(overlay)
    painter.polygon(list(map(tuple, projected)), fill=(255, 177, 88, 52), outline=(255, 177, 88, 235), width=3)
    frame.paste(Image.alpha_composite(photo.convert("RGBA"), overlay).convert("RGB"), (cx, cy))


def card(draw, bounds, title, number):
    x0, y0, x1, y1 = bounds
    draw.rounded_rectangle(bounds, 12, fill=CARD, outline=BORDER, width=1)
    draw.rounded_rectangle((x0 + 13, y0 + 12, x0 + 41, y0 + 36), 4, fill=MASK)
    draw.text((x0 + 19, y0 + 15), number, fill=CYAN, font=FONTS["small"])
    draw.text((x0 + 52, y0 + 13), title, fill=INK, font=FONTS["label"])
    return x0 + 13, y0 + 45, x1 - 13, y1 - 26


def render(data, scene, number, total, index, row, annotated, predicted, points, learned, threshold):
    frame = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(frame)
    draw.text((22, 13), "Seeing through a LiDAR blind sector", fill=INK, font=FONTS["hero"])
    draw.text((23, 52), f"nuScenes {scene}  /  official Val clip  /  simulated 30-degree current-scan removal  /  512-point budget",
              fill=MUTED, font=FONTS["body"])
    draw.rounded_rectangle((1074, 22, 1225, 60), 8, fill=CARD, outline=BORDER)
    draw.text((1085, 33), f"KEYFRAME {index:02d}  |  {number:02d}/{total:02d}", fill=CYAN, font=FONTS["small"])
    cards = [(22, 82, 616, 389), (632, 82, 1226, 389), (22, 405, 616, 712), (632, 405, 1226, 712)]
    bounds = card(draw, cards[0], "Front camera  /  sector projected at road height", "01")
    camera_panel(frame, data, row, bounds)
    draw.text((35, 367), "Calibrated camera context  /  LiDAR-only simulated removal", fill=MUTED, font=FONTS["small"])
    pose = data.poses[data.sensors[row["anchor"]]["ego_pose_token"]]
    inverse = np.linalg.inv(rigid(pose))
    gt = [(box_ego(b, inverse), b["instance_token"] == annotated[1]) for b in annotated[0]]
    visible, recovery = points
    for i, title in enumerate(("Static history", "Radar velocity compensation", f"Multimodal posterior ranking ({learned})")):
        bounds = card(draw, cards[i + 1], title, f"{i + 2:02d}")
        x0, y0, x1, y1 = bounds
        project, scale = frame_bev(draw, (x0, y0, x1, y1 - 19))
        donor, agrees = recovery[i]
        draw_points(draw, visible, project, POINTS, scale)
        draw_points(draw, donor, project, CYAN, scale, thick=True)
        for (position, corners), target in gt:
            box_outline(draw, corners, project, GREEN, dash=True, width=2 if target else 1)
            if target and 0 <= position[0] < PLOT[0] and abs(position[1]) < PLOT[1]:
                u, v = project(position[0], position[1])
                draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill=GREEN)
        for b in predicted[i]:
            if b["detection_score"] >= threshold and b["detection_name"] in CAR_NAMES.values():
                _, corners = box_ego(b, inverse)
                box_outline(draw, corners, project, ORANGE)
        stamp = "Point input SHA-256 matches" if agrees else "Local point replay  /  frozen boxes"
        draw.text((cards[i + 1][0] + 15, cards[i + 1][3] - 22), stamp, fill=CYAN if agrees else MUTED, font=FONTS["small"])
        draw.text((cards[i + 1][2] - 98, cards[i + 1][3] - 22), "FORWARD (m)", fill=MUTED, font=FONTS["small"])
    draw.line((22, 727, 1225, 727), fill=BORDER, width=1)
    cursor = 25
    for label, color in (("30-degree sector", MASK), ("Observed points", POINTS), ("Restored points", CYAN),
                         ("Vehicle GT", GREEN), ("Frozen CenterPoint", ORANGE), ("GT vehicle of interest", GREEN)):
        if label == "GT vehicle of interest":
            draw.ellipse((cursor + 3, 743, cursor + 9, 749), fill=color)
        elif label == "Vehicle GT":
            draw.rectangle((cursor, 740, cursor + 12, 752), outline=color, width=2)
        else:
            draw.rounded_rectangle((cursor, 740, cursor + 12, 752), 3, fill=color, outline=MUTED if color in (MASK, POINTS) else color)
        draw.text((cursor + 19, 738), label, fill=INK, font=FONTS["small"])
        cursor += 34 + int(draw.textlength(label, font=FONTS["small"]))
    draw.text((24, 761), f"Vehicle detections shown at score >= {threshold:.2f}  |  Independent keyframe detections  |  nuScenes data: Motional, CC BY-NC-SA 4.0",
              fill=MUTED, font=FONTS["small"])
    return frame


def save_gif(frames, out, fps, size_limit=3_500_000):
    if not 3 <= fps <= 4 or len(frames) < 2:
        raise ValueError("Use a 3–4 FPS multi-keyframe animation")
    sample = Image.new("RGB", (SIZE[0] // 2, SIZE[1] // 2 * len(frames)))
    for i, frame in enumerate(frames):
        sample.paste(frame.resize((SIZE[0] // 2, SIZE[1] // 2)), (0, i * SIZE[1] // 2))
    reserved = (BG, CARD, BORDER, INK, MUTED, CYAN, ORANGE, GREEN, POINTS, ROAD, MASK)
    colors_rgb = [component for color in reserved for component in ImageColor.getrgb(color)]
    for colors in (256, 192, 144, 108):
        palette = Image.new("P", (1, 1))
        learned = sample.quantize(colors=colors - len(reserved)).getpalette()
        selected = colors_rgb + learned[:3 * (colors - len(reserved))]
        palette.putpalette(selected + [0] * (768 - len(selected)))
        indexed = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
        stream = io.BytesIO()
        indexed[0].save(stream, format="GIF", save_all=True, append_images=indexed[1:],
                        optimize=False, loop=0, duration=round(100 / fps) * 10, disposal=1)
        if stream.tell() <= size_limit:
            with out.open("xb") as handle:
                handle.write(stream.getbuffer())
            with Image.open(out) as written:
                if written.n_frames != len(frames) or written.size != SIZE:
                    raise ValueError("GIF lost sequence identity during packing")
            return
    raise ValueError("GIF exceeds publication byte limit at all palette sizes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "archive", "weights-part", "predictions", "output", "work"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--focus-instance", required=True)
    parser.add_argument("--start", type=int, required=True, help="Zero-based official scene keyframe")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--learned", choices=("M7", "T3"), default="M7")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--fps", type=float, default=4)
    parser.add_argument("--score-min", type=float, default=SCORE_MIN)
    args = parser.parse_args()
    from scripts.v23_full_bev_eval import load_model_views

    args.work.mkdir(parents=True, exist_ok=False)
    data = FullDataset(args.root, args.manifest, "mini_smoke", args.work / "cache", "M7", 0, kernel=args.kernel)
    sequence = clip(data, args.scene, args.start, args.count)
    samples = {sample for sample, row in sequence}
    method = f"{args.learned}_seed_20261204"
    methods = ("static", "gated", method)
    frozen, logs, predictions = read_evidence(args.archive, args.predictions, methods, sequence)
    with ZipFile(args.weights_part) as zip_file:
        [name] = [n for n in zip_file.namelist() if n.endswith(f"/train_{args.learned}/best.pt")]
        weight = zip_file.read(name)
    sha = hashlib.sha256(weight).hexdigest()
    if sha != frozen["candidates"][args.learned]["20261204"]:
        raise ValueError("Checkpoint does not match the frozen official Val weight")
    weights = args.work / "checkpoint.pt"
    weights.write_bytes(weight)
    model, view = load_model_views(args.learned, weights, args.device, data)
    category = {r["token"]: r["name"] for r in data.table("category")}
    instances = {r["token"]: category[r["category_token"]] for r in data.table("instance")}
    if instances.get(args.focus_instance) not in CAR_NAMES:
        raise ValueError("Focus token must name an official vehicle instance")
    annotations = {sample: [] for sample in samples}
    for box in data.table("sample_annotation"):
        if box["sample_token"] in annotations and instances[box["instance_token"]] in CAR_NAMES:
            annotations[box["sample_token"]].append(box)
    images, receipts = [], []
    for i, (sample, row) in enumerate(sequence):
        visible, recovered = recover(data, row, model, view, args.device)
        receipt = {}
        layers = []
        for arm, (xyz, checksum, status, points) in zip(methods, recovered, strict=True):
            reference = logs[arm][sample]
            if reference["scene"] != args.scene:
                raise ValueError("Prediction scene identity differs from the raw sample")
            agrees = checksum == reference["source_sha256"]
            receipt[arm] = dict(input_matches=agrees, points=points, original_points=int(reference["points"]), status=status)
            layers.append((xyz, agrees))
        receipts.append(dict(sample_token=sample, keyframe=args.start + i, conditions=receipt))
        images.append(render(data, args.scene, i + 1, len(sequence), args.start + i, row,
                             (annotations[sample], args.focus_instance), [predictions[arm][sample] for arm in methods],
                             (visible, layers), args.learned, args.score_min))
        print(f"Rendered {i + 1}/{len(sequence)}", {a: d["input_matches"] for a, d in receipt.items()}, flush=True)
    (args.work / "receipt.json").write_text(json.dumps(dict(scene=args.scene, weight_sha256=sha, frames=receipts), indent=2), encoding="utf8")
    save_gif(images, args.output, args.fps)


FONTS = fonts()

if __name__ == "__main__":
    main()
