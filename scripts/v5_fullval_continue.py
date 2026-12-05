"""Continue canonical frozen Clean predictions with 5,919 new full-val forwards.

Run on E87 with the original frozen detector, official dataset and materialization
receipts. The first 100 rows are carried forward, not re-inferred. Strict
repeatability is evaluated independently by v5_fullval_clean.py.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import math
from pathlib import Path
import sys
import uuid

import numpy as np

if __package__:
    from . import v5_fullval_clean as full
else:
    import v5_fullval_clean as full

frozen = full.frozen
MODE = "reused_canonical_frozen_prefix"
STRICT_SOURCE_SHA = "39cb226021d8b02c54850a739e4f0ac14946508b0bd1f1fbaedd3d16f8fe01e7"
OFFICIAL_SPLIT_SHA = "9c6d87239035bbd37818497915c95f6df980f62ffdb7dbcf1e527b997b74dc65"
# Exact bytes in the independently inspected 2026-12-05 E87 evidence archive.
PINNED = {
    "smoke": {"smoke_predictions.json": "4791ed43340f1bcaff1fc0b8a3170e57b3736258d3618625ab79b41e9cae8484",
              "frames.jsonl": "b9cd4e0ab798d5febe36c6f092565911a9fcbab7831c8d6dd57462075bbb7116",
              "summary.json": "74cba59899344a09ab9d1fb8f217f6ab12f31cad4ad888fc1492a76fa3652792",
              "weight_audit.json": "671bf3cf8d5a4534e4affd127e85a830fd0dab0bc253b33c13bda3f58819ce60"},
    "canonical": {"smoke_anchors.csv": "ab3a9d669e4865a7384ab8e288abdc6c881a48ffc701b8b8d980e8abcc4c2a87",
                  "smoke_sweeps.csv": "a5f0c44cddc339a0e06627faea9b33e666a3447493f7300ed7262192575460de"},
    "verified_inputs": {"raw_files.csv": "4343cd801782d06dd01fe37c3f99634cfb398b506e3ff14e6670f52b15156b18"}}


def verify_pins(args):
    for directory, names in PINNED.items():
        for name, expected in names.items():
            if frozen.sha256(getattr(args, directory) / name) != expected:
                raise ValueError(f"Canonical evidence checksum mismatch: {directory}/{name}")
    if (frozen.sha256(Path(frozen.__file__)) != full.SMOKE_RUNNER_SHA
            or frozen.sha256(Path(full.__file__)) != STRICT_SOURCE_SHA):
        raise ValueError("Frozen inference source checksum mismatch")


def scan_names(info):
    return {info["lidar_path"], *(s["lidar_path"] for s in info["sweeps"])}


def prefix_inputs(anchors, frames, boxes, infos, index, seed):
    names = set()
    identities = {}
    for anchor in anchors:
        token, scene = anchor["sample_token"], anchor["scene_name"]
        f, info = frames[token], infos[token]
        if (f["sample_token"] != token or f["scene_name"] != scene or token not in index.scenes[scene]
                or index.get("sample", token)["timestamp"] != int(anchor["sample_timestamp_us"])
                or f["seed"] != frozen.seed_for_token(token, seed)
                or f["reference_lidar_path"] != info["lidar_path"]
                or f["lidar_timestamp_us"] != info["lidar_timestamp_us"]
                or f["measured_lidar_sweeps"] != info["measured_lidar_sweeps"]
                or f["planned_sweeps"] != [frozen.sweep_record(s) for s in info["sweeps"]]
                or f["boxes"] != len(boxes[token])):
            raise ValueError(f"Canonical input or prediction identity mismatch at {token}")
        # Request order may be shuffled. The recorded tokens, paths, times and
        # multiplicities must match the reconstructed official history including padding.
        observed = Counter(full.compact(frozen.sweep_record(s)) for s in f["reader_sweeps"])
        if observed != Counter(full.compact(s) for s in f["planned_sweeps"]):
            raise ValueError(f"Canonical reader history mismatch at {token}")
        identities[token] = row_hash(f, boxes[token])
        names.update(scan_names(info))
    return identities, names


def row_hash(frame, boxes):
    return hashlib.sha256(full.compact({"frame": frame, "predictions": boxes})).hexdigest()


def receipt_entries(names, receipts):
    receipt_rows = {}
    for path in receipts:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                name = r["relative_filename"]
                if name not in names:
                    continue
                if r["status"] != "WRITTEN":
                    raise ValueError(f"Materialization not confirmed for {name}: {r['status']}")
                pair = int(r["bytes"]), r["sha256"].lower()
                if name in receipt_rows and receipt_rows[name] != pair:
                    raise ValueError(f"Conflicting materialization receipts: {name}")
                receipt_rows[name] = pair
    if set(receipt_rows) != names:
        raise ValueError(f"Missing materialization entries: {len(names-set(receipt_rows))}")
    return receipt_rows


def verify_metadata(meta, receipt):
    names = {f"{frozen.VERSION}/{k}.json" for k in full.TABLES}
    entries = receipt_entries(names, [receipt])
    hashes = {}
    for k in full.TABLES:
        path = meta/(k+".json")
        size, digest = entries[f"{frozen.VERSION}/{k}.json"]
        if size <= 0 or path.stat().st_size != size or frozen.sha256(path) != digest:
            raise ValueError(f"Metadata differs from original materialization: {k}")
        hashes[k] = digest
    return hashes


def validate_files(root, names, prefix, audited_sizes, receipts):
    if prefix != set(audited_sizes):
        raise ValueError("Audited smoke LiDAR filename set differs from the canonical input")
    receipt_rows = receipt_entries(names, receipts)
    totals = {"all": 0, "prefix": 0}
    hashes = {k: hashlib.sha256() for k in totals}
    root = root.resolve()
    for name in sorted(names):
        path = (root / name).resolve()
        size, digest = receipt_rows[name]
        if (not path.is_relative_to(root) or size <= 0 or size % 20 or path.stat().st_size != size
                or (name in prefix and size != audited_sizes[name]) or frozen.sha256(path) != digest):
            raise ValueError(f"Raw LiDAR content/size no longer matches receipt: {name}")
        encoded = full.compact([name, size, digest]) + b"\n"
        for group in (("all", "prefix") if name in prefix else ("all",)):
            hashes[group].update(encoded)
            totals[group] += size
    return {k: dict(files=len(names if k == "all" else prefix), bytes=totals[k],
                    paths_sizes_content_sha256=h.hexdigest()) for k, h in hashes.items()}


def select_record(token, i, scene, prefix_ids, frames, boxes, model, data, classes, index, seed):
    if token in prefix_ids:
        f, b, origin = frames[token], boxes[token], MODE
        if row_hash(f, b) != prefix_ids[token]:
            raise ValueError(f"Changed frozen prediction at {token}")
    else:
        f, b = full.predict(model, data, i, classes, index, scene, seed)
        origin = "fresh_inference"
    return dict(frame=f, predictions=b, origin=origin)


def run(args, attempt):
    import torch
    from nuscenes.utils.geometry_utils import transform_matrix
    from nuscenes.utils.splits import val
    from pyquaternion import Quaternion

    verify_pins(args)
    if hashlib.sha256("\n".join(sorted(val)).encode("ascii")).hexdigest() != OFFICIAL_SPLIT_SHA:
        raise ValueError("Official nuScenes val split changed")
    meta = args.metadata or args.dataroot/frozen.VERSION
    meta_receipt = args.receipts/"v1.0-trainval_meta.csv"
    metadata_hashes = verify_metadata(meta, meta_receipt)
    index = full.FullIndex(args.dataroot.resolve(), meta, val)
    tokens = [t for seq in index.scenes.values() for t in seq]
    smoke, frames, boxes = full.smoke_reference(args.smoke, tokens)
    with (args.canonical/"smoke_anchors.csv").open(encoding="utf-8", newline="") as f:
        anchors = list(csv.DictReader(f))
    if [a["sample_token"] for a in anchors] != tokens[:100]:
        raise ValueError("Canonical prefix differs from first 100 complete official val samples")
    def matrix(record, inv):
        return transform_matrix(record["translation"], Quaternion(record["rotation"]), inverse=inv)
    infos = {t: frozen.make_info(index, {"sample_token": t}, matrix) for t in tokens}
    identities, prefix = prefix_inputs(anchors, frames, boxes, infos, index, smoke["base_seed"])
    with (args.verified_inputs/"raw_files.csv").open(encoding="utf-8", newline="") as f:
        sizes = {r["relative_filename"]: int(r["bytes"]) for r in csv.DictReader(f)
                 if r["relative_filename"].endswith(".pcd.bin") and not r["error"]}
    receipts = [args.receipts/f"v1.0-trainval{i:02}_blobs.csv" for i in range(1, 11)]
    all_names = set().union(*(scan_names(i) for i in infos.values()))
    raw_id = validate_files(index.root, all_names, prefix, sizes, receipts)
    lock = dict(mode=MODE, runner_sha256=frozen.sha256(Path(__file__)), strict_helper_sha256=STRICT_SOURCE_SHA,
                smoke_runner_sha256=full.SMOKE_RUNNER_SHA, canonical_evidence_sha256=PINNED,
                raw_inputs=raw_id, receipts_sha256={p.name: frozen.sha256(p) for p in [*receipts, meta_receipt]},
                metadata_sha256=metadata_hashes,
                prefix_row_sha256=identities, official_order_sha256=hashlib.sha256(full.compact(index.scenes)).hexdigest(),
                base_config_sha256=frozen.BASE_CONFIG_SHA256)
    for k in ("effective_config_sha256", "config_sha256", "checkpoint_sha256", "base_seed", "gpu",
              "torch", "cuda_runtime", "pcdet_version", "pcdet_source_manifest_sha256"):
        lock[k] = smoke[k]
    model, data, classes = full.setup(args, index, smoke)
    full.freeze_json(args.output/"lock.json", lock)
    lock_hash = frozen.sha256(args.output/"lock.json")
    shards = args.output/"scenes"
    shards.mkdir(exist_ok=True)
    reserve = int(args.reserve_gib*(1 << 30))
    scene_files, scene_hashes = [], {}
    counts, det, fresh_timings = Counter(), Counter(), defaultdict(list)
    with torch.inference_mode():
        for scene, seq in index.scenes.items():
            attempt.update(scene=scene, sample_token=None)
            path = shards/scene/"frames.jsonl.gz"
            if not path.parent.exists():
                data.infos = [infos[t] for t in seq]
                with full.new_scene(shards, scene, lock_hash) as stream:
                    for i, t in enumerate(seq):
                        attempt["sample_token"] = t
                        record = select_record(t, i, scene, identities, frames, boxes, model, data, classes,
                                               index, smoke["base_seed"])
                        payload = full.compact(record) + b"\n"
                        full.require_space(shards, len(payload)+(1 << 16), reserve)
                        stream.write(payload)
            scene_hashes[scene] = full.scene_receipt(path, seq, lock_hash)
            scene_files.append((path, seq))
            for r in full.read_scene(path, seq, lock_hash):
                frame, pred = r["frame"], r["predictions"]
                t = frame["sample_token"]
                if t in identities:
                    if r["origin"] != MODE or row_hash(frame, pred) != identities[t]:
                        raise ValueError(f"Canonical carried-forward bytes differ: {t}")
                elif r["origin"] != "fresh_inference":
                    raise ValueError(f"Invalid prediction source: {t}")
                else:
                    for key in ("load_to_gpu_ms", "forward_post_ms", "end_to_end_ms"):
                        fresh_timings[key].append(frame[key])
                counts[r["origin"]] += 1
                det.update(b["detection_name"] for b in pred)
            attempt["completed_scenes"] = len(scene_files)
            print(f"{len(scene_files)}/150 {scene} cumulative {dict(counts)}", flush=True)
    if counts != {MODE: 100, "fresh_inference": 5919}:
        raise ValueError(f"Incomplete partition: {counts}")
    verified = full.export_clean(args.output, scene_files, lock_hash, reserve)
    if verified["sample_tokens"] != 6019:
        raise ValueError("Official devkit did not return 6019 tokens")
    summary = dict(status="completed", arm="Clean", scenes=150, planned=6019, completed=6019,
                   fresh_frames=5919, reused_frozen_predictions=100, failed_frames=0, unattempted=0,
                   official_metrics_computed=False, devkit_readback=verified, lock_sha256=lock_hash,
                   smoke_overlap=dict(mode=MODE, frames=100, frozen_predictions_sha256=PINNED["smoke"]["smoke_predictions.json"]),
                   strict_repeatability="separate diagnostic", scene_sha256=scene_hashes,
                   detections_by_class=dict(det), fresh_latency_ms={k: dict(mean=np.mean(v), median=np.median(v),
                   p95=np.percentile(v, 95)) for k, v in fresh_timings.items()})
    for k in ("checkpoint_sha256", "config_sha256", "base_config_sha256", "effective_config_sha256",
              "pcdet_source_manifest_sha256", "runner_sha256"):
        summary[k] = lock[k]
    full.freeze_json(args.output/"summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("dataroot", "tools-dir", "checkpoint", "smoke", "receipts", "output"):
        parser.add_argument("--"+k, required=True, type=Path)
    for k in ("metadata", "canonical", "verified-inputs"):
        parser.add_argument("--"+k, type=Path)
    parser.add_argument("--reserve-gib", type=float, default=2.0)
    args = parser.parse_args()
    args.canonical = args.canonical or args.smoke.parent/"canonical_100"
    args.verified_inputs = args.verified_inputs or args.smoke.parent/"verified_inputs_100"
    if not math.isfinite(args.reserve_gib) or args.reserve_gib < 0:
        parser.error("reserve-gib must be finite and nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output/"continuation_protocol.json"
    if any(args.output.iterdir()) and not marker.is_file():
        raise ValueError("Choose a separate new directory, or resume an existing continuation")
    import fcntl
    with (args.output/"worker.lock").open("ab") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        full.freeze_json(marker, dict(mode=MODE, prefix_count=100, fresh_count=5919))
        folder = args.output/"attempts"
        folder.mkdir(exist_ok=True)
        attempt = dict(status="failed", command=sys.argv, completed_scenes=0)
        try:
            run(args, attempt)
            attempt["status"] = "completed"
        except Exception as exc:
            attempt["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            frozen.write_json(folder/(uuid.uuid4().hex+".json"), attempt)


if __name__ == "__main__":
    main()
