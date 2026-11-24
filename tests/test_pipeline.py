from pathlib import Path

import numpy as np

from perception_lab.pointcloud.pipeline import load_pipeline_config, run_pipeline


CONFIG = Path(__file__).resolve().parents[1] / "configs/perception_kitti.yaml"


def test_raw_ids_survive_roi_ground_voxels_and_cluster_filtering():
    config = load_pipeline_config(CONFIG)
    config["dbscan"] = {"eps": 0.5, "min_samples": 2}
    x, y = np.meshgrid(np.arange(-5, 5), np.arange(-4, 4))
    road = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -1.65), np.ones(x.size)))
    objects = np.array([[0.05, 0.05, -0.5, 1], [0.06, 0.06, -0.5, 0.9],
                        [0.26, 0.05, -0.5, 1], [4, 4, 0, 1], [36, 0, 0, 0]])
    raw = np.insert(road, 3, objects, axis=0).astype(np.float32)
    raw.setflags(write=False)
    result = run_pipeline(raw, config)
    np.testing.assert_array_equal(result.roi, raw[result.roi_rows])
    assert 7 not in result.roi_rows
    np.testing.assert_array_equal(result.point_labels[3:7], [0, 0, 0, -1])
    np.testing.assert_array_equal(result.ground_mask, result.point_labels == -2)
    assert result.ground_mask.sum() == len(road)
    assert not result.boxes  # Min point count for an AABB is applied after clustering.
    assert all(value >= 0 for value in result.timings_ms.values())


def test_empty_roi_returns_empty_outputs():
    result = run_pipeline(np.array([[40., 0., 0., 1.]]), load_pipeline_config(CONFIG))
    assert result.roi.shape == result.voxel_points.shape == (0, 4)
    assert result.ground_mask.shape == result.voxel_labels.shape == result.point_labels.shape == (0,)
    assert result.boxes == ()
