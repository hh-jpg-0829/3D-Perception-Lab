import numpy as np
import pytest

from scripts import v5_pilot_manifest as pilot


def test_closed_sector_and_origin():
    y = np.tan(np.deg2rad(15))
    xyz = np.array([[1, y, 0], [1, -y, 9], [0, 0, 0], [-1, 0, 0], [1, np.nextafter(y, np.inf), 0]])
    np.testing.assert_array_equal(pilot.front_sector(xyz), [True, True, False, False, False])


def test_selection_uses_fraction_all_frames_and_name_tie():
    rows = [dict(scene_name=scene, dynamic_front_returns=value)
            for scene, values in [('z', [1, 1]), ('b', [100, 0]), ('a', [1, 0]), ('c', [0, 0])]
            for value in values]
    result = pilot.select_pilot(rows, 2)
    assert [r['scene_name'] for r in result if r['selected']] == ['z', 'a']
    assert result[1]['fraction'] == .5
    with pytest.raises(ValueError):
        pilot.select_pilot(rows, 5)


def test_camera_projection_rejects_behind_origin_and_outside():
    xyz = np.array([[0, 0, 2], [0, 0, 0], [1, 0, -1], [1, 0, 2]])
    uv, valid = pilot.project_camera(xyz, np.eye(4), [[100, 0, 50], [0, 100, 50], [0, 0, 1]], 100, 100)
    np.testing.assert_array_equal(valid, [True, False, False, False])
    np.testing.assert_allclose(uv[[0, 3]], [[50, 50], [100, 50]])
