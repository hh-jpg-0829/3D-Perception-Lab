"""Synthetic-only checks for the optional torch interpreter."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


torch = pytest.importorskip("torch", reason="v3 uses its own torch-capable interpreter")
from perception_lab.learning.pointnet import GroundDataset, GroundPointNet, ground_loss


def training_cli():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("pointnet_cli", root / "scripts/train_pointnet_ground.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def test_segmentation_permutation_equivariance_and_no_cross_scan_pooling():
    torch.manual_seed(11)
    model = GroundPointNet().eval()
    features = torch.randn(3, 15, 4)
    perm = torch.randperm(15)
    with torch.no_grad():
        logits = model(features)
        assert logits.shape == (3, 15)
        torch.testing.assert_close(model(features[:, perm]), logits[:, perm])
        torch.testing.assert_close(model(features[:1]), logits[:1])
    with pytest.raises(ValueError):
        model(features[:, :0])


def test_loss_ignores_unknown_without_backpropagating_to_its_logit():
    logits = torch.tensor([[.3, .2, -.2]], requires_grad=True)
    y = torch.tensor([[1., -1., 0.]])
    loss = ground_loss(logits, y)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, [0, 2]],
                                                                    y[:, [0, 2]])
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert logits.grad[0, 1] == 0
    assert logits.grad[0, 0] < 0 < logits.grad[0, 2]
    with pytest.raises(ValueError, match="No labelled"):
        ground_loss(logits, torch.full_like(y, -1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend required")
def test_cuda_matches_cpu_and_completes_backward_with_finite_gradients():
    torch.manual_seed(7)
    cpu_model = GroundPointNet().eval()
    gpu_model = GroundPointNet().cuda().eval()
    gpu_model.load_state_dict(cpu_model.state_dict())
    features = torch.rand(2, 31, 4)
    targets = (features[:, :, 2] < .5).float()
    gpu_logits = gpu_model(features.cuda())
    torch.testing.assert_close(gpu_logits.cpu(), cpu_model(features), rtol=1e-4, atol=1e-5)
    ground_loss(gpu_logits, targets.cuda()).backward()
    assert all(torch.isfinite(p.grad).all() for p in gpu_model.parameters())
    assert any(bool(torch.any(p.grad != 0)) for p in gpu_model.parameters())


def test_dataset_full_frame_evaluator_roundtrips_all_original_rows(tmp_path):
    cli = training_cli()
    settings = {"roi_min": [-1, -1, -1], "roi_max": [1, 1, 1], "threshold": .5,
                "ground_definition": "expanded", "seed": 12}
    base = tmp_path / "sequences/04"
    (base / "velodyne").mkdir(parents=True)
    (base / "labels").mkdir()
    scan = np.array([[0, 0, 0, .2], [2, 0, 0, .5], [.5, 0, 0, .1], [0, 1, 0, .5]], "<f4")
    scan.tofile(base / "velodyne/000000.bin")
    np.array([40, 72, 0, 10], "<u4").tofile(base / "labels/000000.label")
    model = GroundPointNet()
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    data = GroundDataset(tmp_path, [("04", 0)], settings)
    rows, summary = cli.evaluate(model, data, settings, torch.device("cpu"), "validation", tmp_path)
    assert rows[0]["roi_points"] == 3
    assert summary["counts"] == {"tp": 1, "fp": 1, "fn": 0, "tn": 0, "ignored": 1}
    with np.load(tmp_path / "04_000000.npz") as saved:
        np.testing.assert_array_equal(saved["raw_rows"], [0, 2, 3])
        bits = np.unpackbits(saved["predicted_ground_little_bits"], bitorder="little", count=3)
        np.testing.assert_array_equal(bits, [1, 1, 1])


def test_train_select_test_order_and_checkpoint_replay(tmp_path, monkeypatch):
    cli = training_cli()
    config = json.loads((cli.ROOT / "configs/v3_pointnet_ground.json").read_text(encoding="utf8"))
    config.update({"splits": {"train": {"04": [0, 0]}, "buffer": {"04": [1, 1]},
                              "validation": {"04": [2, 2]}, "test": {"07": [7, 7]}},
                   "batch_size": 1, "sample_points": 16, "epochs": 2})
    config["overfit"]["sample_points"] = 16
    config["overfit"]["steps"] = 64
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf8")
    for sequence, frame in [("04", 0), ("04", 2), ("07", 7)]:
        base = tmp_path / "sequences" / sequence
        for sub in ("velodyne", "labels"):
            (base / sub).mkdir(parents=True, exist_ok=True)
        points = np.zeros((32, 4), "<f4")
        points[:, 2] = [-2, 1] * 16
        points.tofile(base / "velodyne" / f"{frame:06}.bin")
        np.array([40, 10] * 16, "<u4").tofile(base / "labels" / f"{frame:06}.label")
    args = SimpleNamespace(config=path, output_dir=tmp_path / "experiment", device="cpu", threads=1,
                           data_root=tmp_path, checkpoint=None, preflight_only=False,
                           evaluation_split="validation")
    selected_path = args.output_dir / "selection.json"
    original = GroundDataset.__getitem__
    test_reads = []

    def record_key(dataset, index):
        if dataset.frames[index][0] == "07":
            assert selected_path.exists()
            test_reads.append(dataset.frames[index])
        return original(dataset, index)

    monkeypatch.setattr(GroundDataset, "__getitem__", record_key)
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            cli.train(args)
            metrics = json.loads((args.output_dir / "validation.json").read_text())
            args.checkpoint = args.output_dir / "best.pt"
            args.output_dir = tmp_path / "replay"
            cli.train(args)
    finally:
        torch.set_num_threads(threads)
    assert test_reads == [("07", 7)]
    assert json.loads((args.output_dir / "validation.json").read_text())["counts"] == metrics["counts"]
    assert not (args.output_dir / "test.json").exists()
