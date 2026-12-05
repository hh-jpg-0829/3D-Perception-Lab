"""Compare two archived PointPillars runs on the same ordered KITTI 04 frames."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


PROTOCOL = Path(__file__).resolve().parents[1] / "configs/pointpillars_backend_comparison.json"
COMPONENTS = ("dx_m", "dy_m", "dz_m", "ddx_m", "ddy_m", "ddz_m", "dyaw_rad", "dscore")
ERRORS = ("centre_l2_m", "dimension_linf_m", "directed_yaw_abs_rad", "score_abs")
DETAILS = ("frame", "status", "ref_index", "other_index", "ref_class", "other_class",
           "ref_score", "other_score", "class_equal", "near_floor", "crosses_display_threshold",
           "ref_neighbours", "other_neighbours", "within_tolerance", *COMPONENTS, *ERRORS)
COUNTS = ("ref_boxes", "other_boxes", "matched", "ref_only", "other_only", "class_changes",
          "numeric_outside", "ambiguous_pairs", "display_crossings", "unmatched_near_floor")


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def unpack(objects, protocol):
    if not isinstance(objects, list):
        raise ValueError("Predictions must be a JSON list")
    boxes = np.asarray([o["box_lidar"] for o in objects], dtype=np.float64)
    if not objects:
        boxes = np.empty((0, 7))
    if boxes.shape != (len(objects), 7) or not np.isfinite(boxes).all() or (boxes[:, 3:6] <= 0).any():
        raise ValueError("Expected finite (N,7) LiDAR boxes with positive dimensions")
    scores = np.asarray([o["score"] for o in objects], dtype=np.float64)
    if scores.shape != (len(objects),) or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Invalid confidence")
    if any(o["class"] not in protocol["classes"] for o in objects):
        raise ValueError("Invalid KITTI class")
    return boxes


def pair_geometry(a, b, protocol):
    centres = np.linalg.norm(a[:, None, :3] - b[:, :3], axis=2)
    sizes = np.abs(a[:, None, 3:6] - b[:, 3:6]) / np.maximum(a[:, None, 3:6], b[:, 3:6])
    yaw = np.abs(wrap(2 * (a[:, None, 6] - b[:, 6]))) / np.pi
    gate = protocol["spatial_gate_m"]
    w_size, w_yaw = protocol["dimension_cost_weight"], protocol["axial_yaw_cost_weight"]
    cost = centres / gate + w_size * sizes.max(axis=2) + w_yaw * yaw
    feasible = centres <= gate
    # One impossible match costs more than every feasible match combined.
    bad = (min(len(a), len(b)) + 1) * (1 + w_size + w_yaw)
    rows, cols = linear_sum_assignment(np.where(feasible, cost, bad))
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if feasible[i, j]]
    return pairs, feasible


def compare_frame(stem, reference, other, protocol):
    a, b = unpack(reference, protocol), unpack(other, protocol)
    pairs, allowed = pair_geometry(a, b, protocol)
    details = []
    floor, band = protocol["published_score_floor"], protocol["near_floor_abs"]
    display = protocol["display_score_threshold"]
    tolerances = protocol["acceptance"]
    for i, j in pairs:
        left, right = reference[i], other[j]
        score_difference = right["score"] - left["score"]
        delta = b[j] - a[i]
        delta[6] = wrap(delta[6])
        errors = dict(zip(ERRORS, map(float, (np.linalg.norm(delta[:3]), abs(delta[3:6]).max(),
                                             abs(delta[6]), abs(score_difference)))))
        details.append(dict(frame=stem, status="matched", ref_index=i, other_index=j,
                            ref_class=left["class"], other_class=right["class"],
                            ref_score=left["score"], other_score=right["score"],
                            near_floor=min(abs(left["score"]-floor), abs(right["score"]-floor)) <= band,
                            crosses_display_threshold=(left["score"] >= display) != (right["score"] >= display),
                            class_equal=left["class"] == right["class"], ref_neighbours=int(allowed[i].sum()),
                            other_neighbours=int(allowed[:, j].sum()),
                            within_tolerance=all(errors[k] <= tolerances[k] for k in ERRORS),
                            **dict(zip(COMPONENTS, [*map(float, delta), score_difference])), **errors))
    matched = details.copy()
    for side, objects, taken in (("ref", reference, {i for i, _ in pairs}),
                                 ("other", other, {j for _, j in pairs})):
        for index, obj in enumerate(objects):
            if index not in taken:
                details.append(dict(frame=stem, status=side + "_only", near_floor=abs(obj["score"]-floor) <= band,
                                    **{side+"_index": index, side+"_class": obj["class"], side+"_score": obj["score"]}))
    within = (len(pairs) == len(reference) == len(other)
              and all(d["within_tolerance"] and d["class_equal"] for d in matched))
    # Increasing matched indices retain relative order even if an extra prediction was inserted.
    order_changed = any(x[1] > y[1] for x, y in zip(pairs, pairs[1:]))
    result = dict(frame=stem, status="compared", error="", parity=within,
                  same_order_and_values=reference == other, matched_relative_order_changed=order_changed,
                  ref_boxes=len(reference), other_boxes=len(other), matched=len(pairs),
                  ref_only=len(reference)-len(pairs), other_only=len(other)-len(pairs),
                  class_changes=sum(not d["class_equal"] for d in matched),
                  numeric_outside=sum(not d["within_tolerance"] for d in matched),
                  ambiguous_pairs=sum(d["ref_neighbours"] > 1 or d["other_neighbours"] > 1 for d in matched),
                  display_crossings=sum(d["crosses_display_threshold"] for d in matched),
                  unmatched_near_floor=sum(d["near_floor"] for d in details if d["status"] != "matched"))
    for cls in protocol["classes"]:
        result["ref_" + cls] = sum(o["class"] == cls for o in reference)
        result["other_" + cls] = sum(o["class"] == cls for o in other)
    for key in ERRORS:
        result["max_" + key] = max((d[key] for d in matched), default=None)
    return result, details


def run_index(path, expected_sha):
    summary = json.loads((path / "summary.json").read_bytes())
    if summary["checkpoint_sha256"] != expected_sha:
        raise ValueError(f"Weight fingerprint mismatch: {path}")
    with (path / "frames.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_id = {r["frame"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate frame ID: {path}")
    return by_id


def load_frame(path, frame, index):
    row = index.get(frame)
    if not row or row["status"] != "ok":
        raise ValueError(f"{path.name}/{frame}: {row.get('error') if row else 'missing frame'}")
    raw = (path / (frame + ".json")).read_bytes()
    objects = json.loads(raw)
    if len(objects) != int(row["boxes"]):
        raise ValueError(f"JSON count differs from manifest: {path.name}/{frame}")
    return objects, hashlib.sha256(raw).hexdigest()


def write_rows(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run(reference, other, frame_count, out, protocol_path=PROTOCOL, labels=("windows", "linux")):
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    if frame_count not in protocol["allowed_frames"]:
        raise ValueError("Expected one or 30 consecutive frames starting at zero")
    indices = [run_index(p, protocol["checkpoint_sha256"]) for p in (reference, other)]
    frames, details = [], []
    for i in range(frame_count):
        stem = f"{i:06d}"
        try:
            left, h1 = load_frame(reference, stem, indices[0])
            right, h2 = load_frame(other, stem, indices[1])
            frame, objects = compare_frame(stem, left, right, protocol)
            frame.update(ref_json_sha256=h1, other_json_sha256=h2)
            details.extend(objects)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            frame = dict(frame=stem, status="not_compared", error=str(exc), parity=False)
        frames.append(frame)
    good = [f for f in frames if f["status"] == "compared"]
    matched = [d for d in details if d["status"] == "matched"]
    report = dict(reference=str(reference), other=str(other), reference_label=labels[0], other_label=labels[1],
                  sequence=protocol["sequence"], requested=frame_count, compared=len(good),
                  unscored_frames=[f["frame"] for f in frames if f["status"] != "compared"],
                  out_of_tolerance_or_unscored_frames=[f["frame"] for f in frames if not f["parity"]],
                  parity=all(f["parity"] for f in frames), parity_frames=sum(f["parity"] for f in frames),
                  exact_order_and_value_frames=sum(f["same_order_and_values"] for f in good),
                  order_changed_frames=sum(f["matched_relative_order_changed"] for f in good),
                  counts_on_compared_frames={k: sum(f[k] for f in good) for k in COUNTS},
                  absolute_differences={}, protocol_sha256=hashlib.sha256(protocol_bytes).hexdigest(),
                  checkpoint_sha256=protocol["checkpoint_sha256"])
    for k in ERRORS:
        values = [d[k] for d in matched]
        report["absolute_differences"][k] = (dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                                                  maximum=max(values)) if values else None)
    out.mkdir(parents=True, exist_ok=False)
    keys = dict.fromkeys(key for frame in frames for key in frame)
    write_rows(out / "frames.csv", frames, keys)
    write_rows(out / "boxes.csv", details, DETAILS)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("reference", "other", "out"):
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--frames", choices=(1, 30), type=int, required=True)
    p.add_argument("--protocol", type=Path, default=PROTOCOL)
    p.add_argument("--reference-label", default="windows")
    p.add_argument("--other-label", default="linux")
    args = p.parse_args()
    result = run(args.reference, args.other, args.frames, args.out, args.protocol,
                 (args.reference_label, args.other_label))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["parity"] else 1)
