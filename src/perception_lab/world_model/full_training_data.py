"""Manifest-backed raw nuScenes windows using the frozen V2.3-Fix rasterizer."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

import numpy as np
from PIL import Image

from .mini_data import FUTURE, HISTORY
from .full_box_labels import box_index_path, build_box_index, load_boxes
from .mini_geometry import (GRID, IMAGE_HW, RAY_STRIDE, box_footprints, lidar_features,
                            local_points, radar_features, read_radar, resized_intrinsics, rigid)
from .wm21_observation import load_traversal


def read_rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def validate_window(row, target, sensors):
    """Bind each role to its stream, scene, actual timestamp and annotation eligibility."""
    if any(row[k] != target[k] for k in ("scene", "split", "anchor")):
        raise ValueError("Input/target identity mismatch")
    h, t = row["history"], target["targets"]
    if [r["offset"] for r in h] != list(HISTORY) or [r["offset"] for r in t] != [0, *FUTURE]:
        raise ValueError("Incorrect offsets")
    a = sensors[row["anchor"]]
    if h[-1]["lidar"] != row["anchor"] or t[0]["lidar"] != row["anchor"] or not a["is_key_frame"]:
        raise ValueError("Invalid anchor")
    if row["anchor_us"] != a["timestamp"]:
        raise ValueError("Invalid anchor time")
    for item in h:
        for field, channel in (("lidar", "LIDAR_TOP"), ("cam", "CAM_FRONT"), ("radar", "RADAR_FRONT")):
            r = sensors[item[field]]
            if (r["channel"] != channel or r["scene"] != row["scene"] or
                r["timestamp"] != item[field+"_us"] or r["timestamp"] > item["lidar_us"]):
                raise ValueError("Invalid sensor association or future input")
    if not np.all(np.diff([r["lidar_us"] for r in h]) > 0):
        raise ValueError("Nonmonotonic history")
    for item in t:
        r = sensors[item["lidar"]]
        if (r["scene"] != row["scene"] or r["channel"] != "LIDAR_TOP" or
            r["timestamp"] - a["timestamp"] != item["delta_us"] or
            item["annotation_sample"] != (r["sample_token"] if r["is_key_frame"] else None)):
            raise ValueError("Invalid supervision record")
    if not np.all(np.diff([r["delta_us"] for r in t]) > 0):
        raise ValueError("Nonmonotonic targets")


class FullDataset:
    """CPU numpy samples for default PyTorch collation. Labels are read only by truth()."""

    def __init__(self, data_root, manifest_path, split, cache_root, group, seed, kernel=None):
        if group not in ("M1", "M4", "M5", "M7"):
            raise ValueError("Unsupported modality group")
        self.root, directory = Path(data_root), Path(manifest_path)
        audit = json.loads((directory / "audit.json").read_bytes())
        if audit.get("payload_size_verified") is not True:
            raise ValueError("A payload-verified manifest is required")
        self.meta = self.root / audit["dataset"]
        scenes = json.loads((directory / "split.json").read_bytes())[split]
        allowed = set(scenes)
        self.rows = [r for r in read_rows(directory/"inputs.jsonl") if r["split"] == split]
        targets = [r for r in read_rows(directory/"targets.jsonl") if r["split"] == split]
        self.labels = {r["anchor"]: r for r in targets}
        if (not self.rows or len(self.rows) != len(self.labels) or len(targets) != len(self.labels)
                or len({r["anchor"] for r in self.rows}) != len(self.rows)):
            raise ValueError("Empty, duplicate or unpaired manifests")
        self.sensors = {r["token"]: r for r in read_rows(directory/"sensors.jsonl") if r["scene"] in allowed}
        for row in self.rows:
            validate_window(row, self.labels[row["anchor"]], self.sensors)
        needed_poses = {r["ego_pose_token"] for r in self.sensors.values()}
        self.poses = {r["token"]: r for r in self.table("ego_pose") if r["token"] in needed_poses}
        self.calib = {r["token"]: r for r in self.table("calibrated_sensor")}
        self.extrinsics = {k: rigid(r) for k, r in self.calib.items()}
        self.box_index = box_index_path(cache_root, audit, allowed) if cache_root else None
        self.allowed_scenes = allowed
        self.label_connection = None
        self.kernel_path, self._kernel = kernel, None
        self.group, self.split, self.seed = group, split, seed
        import inspect
        from . import mini_geometry, wm21_observation
        signature = hashlib.sha256()
        for blob in (Path(__file__).read_bytes(), inspect.getsource(mini_geometry).encode(),
                     inspect.getsource(wm21_observation).encode()):
            signature.update(blob)
        for table_name in ("sample_data", "ego_pose", "calibrated_sensor"):
            signature.update(audit["metadata_tables"][table_name]["sha256"].encode())
        if kernel is not None:
            with Path(kernel).open("rb") as stream:
                signature.update(hashlib.file_digest(stream, "sha256").digest())
        # One directory per observed sweep. Its views have different ray origins in
        # different anchor frames, so an ego-frame raster cannot be reused across anchors.
        protocol = "views-" + signature.hexdigest()[:32]
        self.cache = Path(cache_root)/protocol if cache_root else None

    def table(self, name):
        return json.loads((self.meta/(name+".json")).read_bytes())

    @property
    def kernel(self):
        if self._kernel is None and self.kernel_path is not None:
            self._kernel = load_traversal(Path(self.kernel_path))
        return self._kernel

    def __len__(self):
        return len(self.rows)

    def transform(self, token, anchor):
        sensor = self.sensors[token]
        target = rigid(self.poses[self.sensors[anchor]["ego_pose_token"]])
        origin = rigid(self.poses[sensor["ego_pose_token"]])
        return np.linalg.solve(target, origin @ self.extrinsics[sensor["calibrated_sensor_token"]])

    def raw_points(self, token):
        sensor = self.sensors[token]
        path = self.root/sensor["filename"]
        if path.stat().st_size != sensor["bytes"] or sensor["bytes"] % 20:
            raise ValueError(f"LiDAR payload changed: {token}")
        return np.fromfile(path, dtype="<f4").reshape(-1, 5)[:, :4]

    def lidar(self, token, anchor, center=None):
        view = "clean" if center is None else "sector-" + float(center).hex().replace("+","p")
        cache = self.cache / token[:2] / token / (anchor+"_"+view+".npy") if self.cache else None
        if cache is not None and cache.exists():
            return np.load(cache, allow_pickle=False).astype(np.float32)
        points = self.raw_points(token)
        feature, _ = lidar_features(points, self.transform(token, anchor), RAY_STRIDE, self.kernel, sector_center=center)
        packed = feature.astype(np.float16)
        if cache is not None:
            cache.parent.mkdir(exist_ok=True, parents=True)
            usage = shutil.disk_usage(cache.parent)
            if usage.used / usage.total < .90:
                with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".part", delete=False) as handle:
                    try:
                        np.save(handle, packed, allow_pickle=False)
                        handle.close()
                        os.replace(handle.name, cache)
                    finally:
                        Path(handle.name).unlink(missing_ok=True)
        return packed.astype(np.float32)

    def observation(self, row, *, damaged=False):
        """Construct inference input without reading annotation tables or target records."""
        anchor = row["anchor"]
        center = self.sector_center(anchor)
        lidar = [self.lidar(h["lidar"], anchor, center if damaged and h["offset"] == 0 else None)
                 for h in row["history"]]
        obs = {"lidar": np.stack(lidar)}
        if self.group in ("M5","M7"):
            features = []
            for h in row["history"]:
                token = h["radar"]
                tf = self.transform(token, anchor)
                points = read_radar(self.root / self.sensors[token]["filename"])
                points[:, :3] = local_points(points[:, :3], tf)
                points[:, 4:6] = points[:, 4:6] @ tf[:2, :2].T
                features.append(radar_features(points).astype(np.float16).astype(np.float32))
            obs["radar"] = np.stack(features)
        if self.group in ("M4","M7"):
            images, intrinsics, transforms = [], [], []
            for h in row["history"]:
                r = self.sensors[h["cam"]]
                with Image.open(self.root / r["filename"]) as im:
                    if im.size != (r["width"], r["height"]):
                        raise ValueError("Camera dimensions disagree with metadata")
                    images.append(np.asarray(im.convert("RGB").resize(IMAGE_HW[::-1], Image.Resampling.BILINEAR)).transpose(2,0,1))
                intrinsics.append(resized_intrinsics(self.calib[r["calibrated_sensor_token"]]["camera_intrinsic"], r["height"], r["width"]))
                transforms.append(self.transform(h["cam"], anchor))
            obs.update(image=np.stack(images), intrinsics=np.stack(intrinsics),
                       anchor_from_camera=np.asarray(transforms,dtype=np.float32), camera_valid=np.ones(len(images),bool))
        return obs

    def sector_center(self, anchor):
        if self.split != "train":
            return 0.
        fraction = int.from_bytes(hashlib.sha256(f"full-sector-v1/{anchor}".encode()).digest()[:8], "big") / 2**64
        return -12. + 24.*fraction

    def prepare_labels(self):
        """Build once in the parent process, before creating data-loading workers."""
        if self.box_index is None:
            raise ValueError("Supervised samples require a cache directory for the split-local labels")
        if not self.box_index.exists():
            build_box_index(self.box_index, self.meta, self.allowed_scenes)

    def boxes(self, sample, anchor):
        if self.label_connection is None:
            self.prepare_labels()
            self.label_connection = sqlite3.connect(self.box_index.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)
        inverse = np.linalg.inv(rigid(self.poses[self.sensors[anchor]["ego_pose_token"]]))
        boxes = []
        for record in load_boxes(self.label_connection, sample):
            tf = inverse @ rigid(dict(translation=record[:3],rotation=record[3:7]))
            boxes.append(dict(center=tf[:3,3], rotation=tf[:3,:3], size=record[7:10], speed=record[10]))
        return boxes

    def truth(self, row, clean_anchor):
        anchor = row["anchor"]
        truth = {k: np.zeros((4,*GRID.shape),bool) for k in ("occ","free","dynamic","static","box_valid")}
        truth["annotated"] = np.zeros(4,bool)
        for i, target in enumerate(self.labels[anchor]["targets"]):
            state = clean_anchor if i == 0 else self.lidar(target["lidar"], anchor)
            truth["occ"][i], truth["free"][i] = state[:2]
            if target["annotation_sample"] is not None:
                truth["annotated"][i] = True
                truth["dynamic"][i], truth["static"][i], truth["box_valid"][i] = box_footprints(self.boxes(target["annotation_sample"], anchor))
        return truth

    def __getitem__(self, index):
        row = self.rows[index]
        obs = self.observation(row)
        center = self.sector_center(row["anchor"])
        damaged = self.lidar(row["anchor"], row["anchor"], center)
        xy = (np.arange(GRID.shape[0])+.5)*GRID.resolution
        angle = np.rad2deg(np.arctan2((xy+GRID.y[0])[None,:], (xy+GRID.x[0])[:,None]))
        sector = (angle >= center-15.) & (angle < center+15.)
        truth = self.truth(row, obs["lidar"][-1])
        stamps = [row["anchor_us"]+t["delta_us"] for t in self.labels[row["anchor"]]["targets"]]
        return obs, damaged, truth, sector, {"scene":row["scene"], "anchor_token":row["anchor"], "timestamps_us":np.asarray(stamps)}
