"""Scene-disjoint 2 Hz anchors over the original nuScenes LiDAR sweep chains."""
from collections import Counter
from hashlib import sha256

from .mini_data import FUTURE, HISTORY, SceneSweeps, ordered_channel


def split_trainval(train, val, *, salt="v23-full-scene-split-v1"):
    """Rank only official training scene names, independently of labels and file order."""
    if (len(set(train)) != 700 or len(train) != 700 or len(set(val)) != 150
            or len(val) != 150 or set(train).intersection(val)):
        raise ValueError("Expected disjoint official 700/150 scene lists without duplicates")
    ranked = sorted(train, key=lambda name: sha256(f"{salt}/{name}".encode()).digest())
    return {"train": sorted(ranked[70:]), "dev": sorted(ranked[:70]), "val": sorted(val)}


def index_scene(scene, lidar, camera, radar):
    chains = [ordered_channel(rows) for rows in (lidar, camera, radar)]
    for chain in chains:
        if not chain or chain[0]["prev"] or chain[-1]["next"]:
            raise ValueError(f"Missing or cross-scene sensor chain in {scene['name']}")
    return SceneSweeps(scene, *chains, [r["timestamp"] for r in chains[1]],
                       [r["timestamp"] for r in chains[2]])


def keyframe_windows(stream, split):
    """Return causal inputs and isolated supervision rows. A keyframe target needs box-level validity too."""
    counters = Counter()
    windows = []
    unique_anchors = set()
    for index, anchor in enumerate(stream.lidar):
        if not anchor["is_key_frame"]:
            continue
        sample = anchor["sample_token"]
        if sample in unique_anchors:
            raise ValueError("Duplicate keyframe LiDAR in a sample")
        unique_anchors.add(sample)
        counters["anchors"] += 1
        if index + HISTORY[0] < 0 or index + FUTURE[-1] >= len(stream.lidar):
            counters["incomplete_lidar_window"] += 1
            continue
        history = []
        for offset in HISTORY:
            sweep = stream.lidar[index + offset]
            stamp = sweep["timestamp"]
            camera = stream.past("CAM_FRONT", stamp)
            radar = stream.past("RADAR_FRONT", stamp)
            if camera is None or radar is None:
                break
            history.append({"offset": offset, "lidar": sweep["token"], "lidar_us": stamp,
                            "cam": camera["token"], "cam_us": camera["timestamp"],
                            "radar": radar["token"], "radar_us": radar["timestamp"]})
        if len(history) != len(HISTORY):
            counters["incomplete_causal_modalities"] += 1
            continue
        targets = []
        for offset in (0, *FUTURE):
            row = stream.lidar[index + offset]
            targets.append({"offset": offset, "lidar": row["token"],
                            "delta_us": row["timestamp"] - anchor["timestamp"],
                            "annotation_sample": row["sample_token"] if row["is_key_frame"] else None})
        common = {"anchor": anchor["token"], "scene": stream.scene["name"], "split": split}
        windows.append(({**common, "anchor_us": anchor["timestamp"], "history": history},
                        {**common, "targets": targets}))
        counters["windows"] += 1
    return windows, counters
