"""Causal sweep windows and separate keyframe scoring metadata for nuScenes-mini."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
import json

import numpy as np

from .mini_geometry import (GRID, IMAGE_HW, RAY_STRIDE, box_footprints, lidar_features,
                            local_points, radar_features, read_radar, resized_intrinsics, rigid)


HISTORY = (-6, -4, -2, 0)
FUTURE = (2, 6, 10)
CHANNELS = ("LIDAR_TOP", "CAM_FRONT", "RADAR_FRONT")


def read_table(root, name):
    rows = json.loads((root / "v1.0-mini" / f"{name}.json").read_bytes())
    table = {row["token"]: row for row in rows}
    if len(table) != len(rows):
        raise ValueError(f"Duplicate tokens in {name}")
    return table


def ordered_channel(rows):
    """Traverse official prev/next links and verify the entire per-scene chain."""
    table = {r["token"]: r for r in rows}
    if not table:
        return []
    starts = [r for r in rows if r["prev"] not in table]
    if len(starts) != 1:
        raise ValueError("Broken scene channel chain: expected a single start")
    ordered = [starts[0]]
    visited = {ordered[0]["token"]}
    while (token := ordered[-1]["next"]) in table:
        item = table[token]
        if (token in visited or item["prev"] != ordered[-1]["token"]
                or item["timestamp"] <= ordered[-1]["timestamp"]):
            raise ValueError("Nonmonotonic or inconsistent sensor chain")
        ordered.append(item)
        visited.add(token)
    if len(ordered) != len(rows):
        raise ValueError("Disconnected scene channel chain")
    return ordered


@dataclass
class SceneSweeps:
    scene: dict
    lidar: list
    camera: list
    radar: list
    camera_times: list
    radar_times: list

    def past(self, channel, timestamp):
        rows, times = ((self.camera, self.camera_times) if channel == "CAM_FRONT"
                       else (self.radar, self.radar_times))
        index = bisect_right(times, timestamp) - 1
        return rows[index] if index >= 0 else None


class MiniData:
    """Index official JSON metadata once, open annotations only during supervised work.

    Timestamps are sensor timestamps (microseconds). Raw history and target reads
    use disjoint entry points. Scene-name + full sweep index identifies each anchor.
    """

    def __init__(self, root, *, kernel=None, ray_stride=RAY_STRIDE):
        self.root = Path(root)
        if type(ray_stride) is not int or ray_stride < 1:
            raise ValueError("ray_stride must be a positive integer")
        self.kernel, self.ray_stride = kernel, ray_stride
        self.samples = read_table(self.root, "sample")
        self.sweeps = read_table(self.root, "sample_data")
        self.calibrations = read_table(self.root, "calibrated_sensor")
        sensors = read_table(self.root, "sensor")
        self._pose_rows = read_table(self.root, "ego_pose")
        self._pose = lru_cache(maxsize=128)(lambda token: rigid(self._pose_rows[token]))
        self.extrinsics = {k: rigid(r) for k, r in self.calibrations.items()}
        scenes = read_table(self.root, "scene")
        grouped = defaultdict(list)
        for r in self.sweeps.values():
            calib = self.calibrations[r["calibrated_sensor_token"]]
            channel = sensors[calib["sensor_token"]]["channel"]
            if channel in CHANNELS:
                scene = self.samples[r["sample_token"]]["scene_token"]
                grouped[scene, channel].append(r)
        self.scenes = {}
        for token, scene in scenes.items():
            lidar, cam, radar = [ordered_channel(grouped[token, ch]) for ch in CHANNELS]
            if not lidar:
                raise ValueError(f"No LiDAR sweeps for {scene['name']}")
            if scene["name"] in self.scenes:
                raise ValueError("Duplicate scene name")
            self.scenes[scene["name"]] = SceneSweeps(
                scene, lidar, cam, radar, [r["timestamp"] for r in cam], [r["timestamp"] for r in radar])
        self._label_tables = None
        self._read_lidar = lru_cache(maxsize=36)(self._load_lidar)
        self._read_radar = lru_cache(maxsize=36)(self._load_radar)
        self._read_image = lru_cache(maxsize=24)(self._load_image)
        self._cached_lidar_features = lru_cache(maxsize=16)(self._make_lidar_features)

    def verify_files(self):
        """Check the official core metadata tables and every sensor-file reference."""
        for folder in ("v1.0-mini", "samples", "sweeps"):
            if not (self.root / folder).is_dir():
                raise FileNotFoundError(self.root / folder)
        for table in ("attribute", "calibrated_sensor", "category", "ego_pose", "instance", "log", "map",
                      "sample", "sample_annotation", "sample_data", "scene", "sensor", "visibility"):
            path = self.root / "v1.0-mini" / (table + ".json")
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Missing or empty nuScenes metadata: {path}")
        totals = defaultdict(int)
        missing = []
        for name in sorted({r["filename"] for r in self.sweeps.values()}):
            rel = PurePosixPath(name)
            if rel.is_absolute() or not rel.parts or rel.parts[0] not in {"samples", "sweeps"} or ".." in rel.parts:
                raise ValueError(f"Unexpected sensor filename: {name}")
            path = self.root / rel
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                size = 0
            if size == 0 or (rel.name.endswith(".pcd.bin") and size % 20):
                missing.append(name)
            totals[rel.parts[0]] += 1
        if missing:
            raise ValueError(f"{len(missing)} missing, empty or truncated sensor files; first: {missing[:5]}")
        return dict(totals)

    def verify_devkit(self, scene=None):
        """Compare one scene's raw LiDAR, filtered radar and SE(3) with the official SDK."""
        from importlib.metadata import version
        from nuscenes.utils.data_classes import LidarPointCloud, RadarPointCloud
        from nuscenes.utils.geometry_utils import transform_matrix
        from pyquaternion import Quaternion

        scene = sorted(self.scenes)[0] if scene is None else scene
        streams = self.scenes[scene]
        if not streams.radar:
            raise ValueError(f"No radar available for devkit cross-check in {scene}")
        lidar, radar = streams.lidar[0], streams.radar[0]
        lidar_ref = LidarPointCloud.from_file(str(self.root / lidar["filename"])).points.T
        radar_ref = RadarPointCloud.from_file(
            str(self.root / radar["filename"]), invalid_states=[0], dynprop_states=list(range(7)), ambig_states=[3]
        ).points[[0, 1, 2, 5, 8, 9]].T
        np.testing.assert_array_equal(lidar_ref, self._read_lidar(lidar["token"]))
        np.testing.assert_allclose(radar_ref, self._read_radar(radar["token"]), rtol=1e-6, atol=1e-7)
        c = self.calibrations[radar["calibrated_sensor_token"]]
        sdk_tf = transform_matrix(np.asarray(c["translation"]), Quaternion(c["rotation"]))
        np.testing.assert_allclose(sdk_tf, rigid(c), atol=1e-10, rtol=0)
        return dict(devkit_version=version("nuscenes-devkit"), scene=scene,
                    lidar=lidar["token"], lidar_rows=len(lidar_ref), radar=radar["token"], radar_rows=len(radar_ref))

    def timestamp(self, scene, i):
        return self._lidar_record(scene, i)["timestamp"]

    def _lidar_record(self, scene, i):
        rows = self.scenes[scene].lidar
        if not 0 <= i < len(rows):
            raise IndexError(f"Sweep outside scene {scene}: {i}")
        return rows[i]

    def windows(self, scene):
        return list(range(-HISTORY[0], len(self.scenes[scene].lidar)-FUTURE[-1]))

    def recovery_anchors(self, scene):
        return [i for i, row in enumerate(self.scenes[scene].lidar) if row["is_key_frame"]]

    def anchor_from_sensor(self, scene, anchor, row):
        anchor_pose = self._pose(self._lidar_record(scene, anchor)["ego_pose_token"])
        source_pose = self._pose(row["ego_pose_token"])
        return np.linalg.solve(anchor_pose, source_pose @ self.extrinsics[row["calibrated_sensor_token"]])

    def _load_lidar(self, token):
        path = self.root / self.sweeps[token]["filename"]
        if path.stat().st_size % 20:
            raise ValueError(f"LiDAR binary must contain 5 float32 per row: {path}")
        points = np.fromfile(path, dtype="<f4").reshape(-1, 5)[:, :4]
        if not np.isfinite(points).all():
            raise ValueError(f"Nonfinite LiDAR: {path}")
        return points

    def _load_radar(self, token):
        return read_radar(self.root / self.sweeps[token]["filename"])

    def _load_image(self, token):
        from PIL import Image

        record = self.sweeps[token]
        with Image.open(self.root / record["filename"]) as image:
            if image.size != (record["width"], record["height"]):
                raise ValueError("Camera dimensions disagree with calibration metadata")
            rgb = image.convert("RGB").resize(IMAGE_HW[::-1], Image.Resampling.BILINEAR)
            return np.ascontiguousarray(np.asarray(rgb).transpose(2, 0, 1))

    def raw_lidar(self, scene, i, anchor):
        row = self._lidar_record(scene, i)
        points = self._read_lidar(row["token"]).copy()
        points[:, :3] = local_points(points[:, :3], self.anchor_from_sensor(scene, anchor, row))
        return points

    def lidar_origin(self, scene, i, anchor):
        return self.anchor_from_sensor(scene, anchor, self._lidar_record(scene, i))[:3, 3].copy()

    def raw_radar(self, scene, i, anchor):
        row = self.scenes[scene].past("RADAR_FRONT", self.timestamp(scene, i))
        if row is None:
            return np.empty((0, 6), dtype=np.float32)
        tf = self.anchor_from_sensor(scene, anchor, row)
        radar = self._read_radar(row["token"]).copy()
        radar[:, :3] = local_points(radar[:, :3], tf)
        # Sensor vx_comp/vy_comp are vectors. No translation or second ego correction.
        radar[:, 4:6] = radar[:, 4:6] @ tf[:2, :2].T
        return radar

    def _make_lidar_features(self, scene, i, anchor, sector_center):
        row = self._lidar_record(scene, i)
        return lidar_features(self._read_lidar(row["token"]), self.anchor_from_sensor(scene, anchor, row),
                              self.ray_stride, self.kernel, sector_center=sector_center)

    def lidar_frame(self, scene, i, anchor, *, sector_center=None):
        """Five XY feature planes. Caller must treat cached results as read-only."""
        return self._cached_lidar_features(scene, i, anchor, sector_center)[0]

    def free_voxels(self, scene, i, anchor, *, sector_center=None):
        """True 3-D traversal evidence [160,160,3], ordered by Z_EDGES (scoring only)."""
        return self._cached_lidar_features(scene, i, anchor, sector_center)[1]

    def inputs(self, scene, i, *, sector_center=None, allow_partial=False):
        """No future geometry, source row indices of deleted hits, or annotation reads."""
        self._lidar_record(scene, i)
        if i < -HISTORY[0] and not allow_partial:
            raise IndexError("Insufficient history; outside complete inference window")
        lidar = np.zeros((4, 5, *GRID.shape), dtype=np.float32)
        lidar[:, 2] = 1.
        radar = np.zeros_like(lidar)
        image = np.zeros((4, 3, *IMAGE_HW), dtype=np.uint8)
        k = np.repeat(np.eye(3, dtype=np.float32)[None], 4, axis=0)
        tf = np.repeat(np.eye(4, dtype=np.float32)[None], 4, axis=0)
        stamps = np.full((4, 3), -1, dtype=np.int64)
        streams = self.scenes[scene]
        for h, offset in enumerate(HISTORY):
            j = i + offset
            if j < 0:
                continue
            stamp = self.timestamp(scene, j)
            stamps[h, 0] = stamp
            lidar[h] = self.lidar_frame(scene, j, i, sector_center=sector_center if offset == 0 else None)
            r = streams.past("RADAR_FRONT", stamp)
            if r is not None:
                stamps[h, 2] = r["timestamp"]
                radar[h] = radar_features(self.raw_radar(scene, j, i))
            c = streams.past("CAM_FRONT", stamp)
            if c is not None:
                stamps[h, 1] = c["timestamp"]
                image[h] = self._read_image(c["token"])
                calib = self.calibrations[c["calibrated_sensor_token"]]
                k[h] = resized_intrinsics(calib["camera_intrinsic"], c["height"], c["width"])
                tf[h] = self.anchor_from_sensor(scene, i, c)
        return dict(lidar=lidar, radar=radar, image=image, intrinsics=k, anchor_from_camera=tf,
                    camera_valid=stamps[:, 1] >= 0, radar_valid=stamps[:, 2] >= 0,
                    history_valid=stamps[:, 0] >= 0, timestamps=stamps)

    def _annotations(self):
        if self._label_tables is None:
            annotations = read_table(self.root, "sample_annotation")
            instances = read_table(self.root, "instance")
            categories = read_table(self.root, "category")
            by_sample = defaultdict(list)
            for ann in annotations.values():
                by_sample[ann["sample_token"]].append(ann)
            self._label_tables = annotations, instances, categories, by_sample
        return self._label_tables

    def _speed(self, ann, annotations):
        """Planar magnitude of devkit finite-difference box_velocity, invalid -> NaN."""
        prev = annotations.get(ann["prev"])
        nxt = annotations.get(ann["next"])
        left, right = prev or ann, nxt or ann
        gap = (self.samples[right["sample_token"]]["timestamp"] -
               self.samples[left["sample_token"]]["timestamp"]) / 1e6
        if gap <= 0 or gap > (3. if prev is not None and nxt is not None else 1.5):
            return float("nan")
        displacement = np.subtract(right["translation"][:2], left["translation"][:2])
        return float(np.linalg.norm(displacement) / gap)

    def boxes(self, scene, i, anchor):
        row = self._lidar_record(scene, i)
        if not row["is_key_frame"]:
            return []
        annotations, instances, categories, by_sample = self._annotations()
        anchor_pose = self._pose(self._lidar_record(scene, anchor)["ego_pose_token"])
        out = []
        for ann in by_sample[row["sample_token"]]:
            box_tf = np.linalg.solve(anchor_pose, rigid(ann))
            inst = instances[ann["instance_token"]]
            out.append(dict(token=ann["token"], instance_token=ann["instance_token"],
                            center=box_tf[:3, 3], rotation=box_tf[:3, :3], size=np.array(ann["size"]),
                            category=categories[inst["category_token"]]["name"],
                            speed=self._speed(ann, annotations)))
        return out

    def targets(self, scene, i, *, allow_partial=False):
        self._lidar_record(scene, i)
        offsets = (0, *FUTURE)
        n = len(self.scenes[scene].lidar)
        if i + FUTURE[-1] >= n and not allow_partial:
            raise IndexError("Incomplete future supervision window")
        out = {name: np.zeros((4, *GRID.shape), dtype=bool)
               for name in ("occ", "free", "dynamic", "static", "box_valid")}
        out["annotated"] = np.zeros(4, dtype=bool)
        out["target_valid"] = np.zeros(4, dtype=bool)
        for h, offset in enumerate(offsets):
            j = i + offset
            if j >= n:
                continue
            out["target_valid"][h] = True
            out["occ"][h], out["free"][h] = self.lidar_frame(scene, j, i)[:2]
            if self._lidar_record(scene, j)["is_key_frame"]:
                out["annotated"][h] = True
                dynamic, static, valid = box_footprints(self.boxes(scene, j, i))
                out["dynamic"][h], out["static"][h], out["box_valid"][h] = dynamic, static, valid
        return out

    def scene_statistics(self):
        """Score-free split covariates. Counts are annotation observations, not unique objects."""
        stats = []
        for name, scene in sorted(self.scenes.items()):
            keyframes = self.recovery_anchors(name)
            cars, people, other, unknown = 0, 0, 0, 0
            for i in keyframes:
                for b in self.boxes(name, i, i):
                    if not np.isfinite(b["speed"]):
                        unknown += 1
                    elif b["speed"] > .5:
                        if b["category"].startswith("human.pedestrian"):
                            people += 1
                        elif b["category"].startswith("vehicle."):
                            cars += 1
                        else:
                            other += 1
            stats.append(dict(scene=name, log=scene.scene["log_token"], sweeps=len(scene.lidar),
                              keyframes=len(keyframes), windows=len(self.windows(name)),
                              moving_vehicles=cars, moving_pedestrians=people, moving_other=other,
                              unknown_speed=unknown))
        return stats

    @staticmethod
    def freeze_split(stats):
        """Pre-score: prefer clips rich in both moving vehicles and pedestrians for test.

        Compare rank sums to avoid mixing raw class-frequency scales. Report shared
        recording logs separately; the split is scene-held-out, not log-held-out.
        """
        if len(stats) != 10 or len({s["scene"] for s in stats}) != 10:
            raise ValueError("Expected ten unique nuScenes-mini scenes for 6/2/2 split")
        rank = defaultdict(int)
        for key in ("moving_vehicles", "moving_pedestrians"):
            for s in stats:
                rank[s["scene"]] += sum(v[key] > s[key] for v in stats)
        order = sorted(stats, key=lambda s: (rank[s["scene"]], s["scene"]))
        qualified = [s for s in order if s["moving_vehicles"] > 0 and s["moving_pedestrians"] > 0]
        if len(qualified) < 2:
            raise ValueError("Fewer than two scenes with both moving vehicles and pedestrians")
        test = [s["scene"] for s in qualified[:2]]
        rest = [s["scene"] for s in order if s["scene"] not in test]
        val = [rest[0], rest[len(rest)//2]]
        return dict(train=sorted(set(rest)-set(val)), val=sorted(val), test=sorted(test))
