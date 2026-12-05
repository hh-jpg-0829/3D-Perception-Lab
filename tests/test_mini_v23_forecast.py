"""Offline V2.3 camera and class-denominator checks."""
import importlib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from perception_lab.world_model.mini_model import CameraBEV


def test_camera_queries_above_ego_ground_and_matches_geometry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    expected_support = importlib.import_module("mini_v23_camera_probe").expected_support
    camera = CameraBEV(width=4).eval()
    np.testing.assert_allclose(camera.levels.numpy(), [0.35, 0.95, 1.65, 2.50], atol=1e-6)
    image = torch.zeros(2, 3, 24, 32)
    k = torch.tensor([[25., 0., 16.], [0., 25., 12.], [0., 0., 1.]]).repeat(2, 1, 1)
    camera_to_ego = torch.tensor([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                                  [0., -1., 0., 1.2], [0., 0., 0., 1.]]).repeat(2, 1, 1)
    valid = torch.tensor([True, False])
    shape = (20, 20)
    with torch.inference_mode():
        features, mass = camera(image, k, camera_to_ego, valid, shape)
    projected = expected_support(k.numpy(), camera_to_ego.numpy(), valid.numpy(), image.shape[-2:],
                                 shape, camera.levels.tolist())
    np.testing.assert_array_equal(mass[:, 0].numpy() > 0, projected)
    assert 0 < projected[0].sum() < np.prod(shape)
    assert not projected[1].any()
    assert not features[1].any()


@pytest.mark.parametrize(("name", "occ_counts", "free_counts", "echo_counts"), [
    ("persistence", (1, 0, 0), (2, 0, 0), (1, 1, 0)),
    ("all_occupied", (1, 2, 0), (0, 0, 2), (1, 3, 0)),
    ("all_empty", (0, 0, 1), (2, 1, 0), (0, 0, 1)),
])
def test_fixed_forecast_baselines_and_masks(monkeypatch, name, occ_counts, free_counts, echo_counts):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    runner = importlib.import_module("mini_train")
    # [1 known occupied, 2 known free, 1 unknown]; persistence predicts a hit in the unknown cell.
    occupied = np.broadcast_to(np.array([[1, 0], [0, 0]], bool), (4, 2, 2))
    free = np.broadcast_to(np.array([[0, 1], [1, 0]], bool), (4, 2, 2))
    truth = dict(occ=occupied, free=free, dynamic=occupied, static=free,
                 box_valid=occupied | free, annotated=np.ones(4, bool))
    hits = np.array([[[[1, 0], [0, 1]]]], dtype=np.float32)
    pred = {k:v[0] for k,v in runner.baseline_prediction(name, hits, 3).items()}
    anchor = runner.Anchor("synthetic", 6, "val", True, True, 0., (10, 12, 16, 20))
    rows = list(runner.statistics(pred, truth, anchor, "future", 0., name, 0))
    for domain, expected in (("known_occ", occ_counts), ("known_free", free_counts), ("whole_echo", echo_counts)):
        matching = [r for r in rows if r["domain"] == domain]
        assert [r["sweep_offset"] for r in matching] == [2, 6, 10]
        assert all((r["tp"], r["fp"], r["fn"]) == expected for r in matching)
