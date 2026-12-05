"""Synthetic frame pairing and continuity checks for the road animation."""

import numpy as np
import pytest

from scripts.render_road_demo import read_tracks


def tracks(tmp_path, *, ids=(0, 1, 2), segments=(0, 0, 0), reference_shift=0.0):
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0, 5, 9]
    reference = poses.copy()
    reference[-1, 0, 3] += reference_shift
    file = tmp_path / "synthetic.npz"
    np.savez(file, **{"04_ids": ids, "04_point_to_plane_C_poses": poses,
                      "04_reference": reference, "04_point_to_plane_C_segments": segments})
    return file, poses


def test_requested_prefix_can_stop_before_a_later_track_break(tmp_path):
    path, poses = tracks(tmp_path, segments=(0, 0, 1))
    np.testing.assert_array_equal(read_tracks(path, poses[:2]), poses[:2])


@pytest.mark.parametrize(("settings", "reason"), [
    ({"ids": (0, 2, 3)}, "shifted"),
    ({"segments": (0, -1, 1)}, "gap"),
    ({"reference_shift": .01}, "calibrated"),
])
def test_demo_rejects_missing_restarted_or_mismatched_poses(tmp_path, settings, reason):
    path, poses = tracks(tmp_path, **settings)
    with pytest.raises(ValueError, match=reason):
        read_tracks(path, poses)
