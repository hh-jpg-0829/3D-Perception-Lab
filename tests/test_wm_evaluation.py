import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from wm_evaluate import preflight, restoration, simple_prediction, summarize
from wm_freeze import SCORING_SOURCES, canonical_sha256, digest, source_manifest
from wm_train import ROOT, build_model, load_split, select_thresholds


def sample():
    history = np.zeros((1, 4, 4, 4), dtype=bool)
    history[0, -1, 2, 2] = True
    history[0, :2, 1, 1] = True
    future = np.zeros((1, 1, 4, 4), dtype=bool)
    future[0, 0, 2, 2:] = True
    return dict(history=history, future=future, dynamic=future.copy(), horizons=np.array([1]),
                frame=np.array([12]), sequence=np.array(["01"]))


def test_simple_baselines_and_dynamic_recall():
    test = sample()
    prod = simple_prediction("persistence", test["history"], 1, 2)
    fused = simple_prediction("fusion", test["history"], 1, 2)
    assert fused[0, 0, 1, 1] and not fused[0, 0, 2, 2]
    rows, frames = summarize("persistence", 0, prod, test)
    assert rows[0]["iou"] == 0.5
    assert rows[0]["precision"] == 1.0
    assert rows[0]["dynamic_recall"] == 0.5
    assert rows[0]["new_dynamic_recall"] == 0.0
    assert frames[0]["frame"] == 12


def test_threshold_selection_keeps_earlier_ties():
    truth = np.array([[[[True, False]], [[True, True]]]])
    pred = np.array([[[[.8, .45]], [[.7, .4]]]])
    thresholds, scores = select_thresholds(pred, truth, [.3, .5, .6])
    assert thresholds == [.5,.3]
    assert scores == [1., 1.]


def test_cached_split_rejects_dynamic_points_outside_target(tmp_path):
    test = sample()
    test["dynamic"][0,0,0,0] = True
    p = tmp_path/"split.npz"
    np.savez(p,**test)
    with pytest.raises(ValueError,match="Invalid BEV split"):
        load_split(p)


def test_sector_restoration_corrupted_control_has_no_filled_cells():
    test = sample()
    preds = {"perfect": test["future"]}
    rows, frames = restoration(test,preds,dict(x=(0.,4.),y=(-2.,2.),resolution=1.))
    controls = [r for r in rows if r["model"] == "corrupted"]
    perfect = [r for r in rows if r["model"] == "perfect"]
    assert all(r["tp"] == r["fp"] == 0 for r in controls)
    assert any(r["fn"] > 0 for r in controls)
    assert all(r["fp"] == r["fn"] == 0 for r in perfect)
    assert len(frames) == 6


@pytest.fixture
def scoring_fixture(tmp_path):
    root, fit = tmp_path/"repo", tmp_path/"fit"
    for name in SCORING_SOURCES:
        destination = root/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, destination)
    model = build_model("cnn", 2, 1)
    directory = fit/"cnn_7"
    directory.mkdir(parents=True)
    torch.save(model.state_dict(), directory/"weights.pt")
    cfg = {"models": ["cnn"], "seeds": [7], "threshold_grid": [.5]}
    plan = dict(scoring_sources=source_manifest(root, SCORING_SOURCES), smoke=False,
                config=cfg, config_sha256=canonical_sha256(cfg), history=2, horizons=[1])
    item = dict(model="cnn", seed=7, thresholds=[.5],
                parameters=sum(p.numel() for p in model.parameters()),
                checkpoint_sha256=digest(directory/"weights.pt"))
    (directory/"checkpoint.json").write_text(json.dumps(item))
    (fit/"plan.json").write_text(json.dumps(plan))
    freeze = dict(**plan, checkpoints=[item], checkpoints_sha256=canonical_sha256([item]),
                  training_plan_sha256=digest(fit/"plan.json"))
    (fit/"frozen.json").write_text(json.dumps(freeze))
    return root, fit


def test_freeze_accepts_registered_model_and_source(scoring_fixture):
    root, fit = scoring_fixture
    receipt, models = preflight(fit, root)
    assert receipt["horizons"] == [1] and not models["cnn", 7].training


def test_cli_detects_modified_helper_before_opening_targets(scoring_fixture, tmp_path):
    root, fit = scoring_fixture
    with (root/"scripts/wm_train.py").open("a", encoding="utf8") as stream:
        stream.write("\n# A new revision of the inference helper.\n")
    output = tmp_path/"scored"
    result = subprocess.run(
        [sys.executable, "-B", str(root/"scripts/wm_evaluate.py"), "--training", str(fit),
         "--data", str(tmp_path/"missing_targets"), "--output", str(output), "--device", "cpu"],
        capture_output=True, text=True, errors="replace", check=False,
    )
    assert result.returncode != 0
    assert "Scoring source changed after preregistration: scripts/wm_train.py" in result.stderr
    assert not output.exists()


def test_reject_modified_threshold_and_legacy_freeze(scoring_fixture):
    root, fit = scoring_fixture
    path = fit/"frozen.json"
    freeze = json.loads(path.read_bytes())
    freeze["checkpoints"][0]["thresholds"] = [.9]
    path.write_text(json.dumps(freeze))
    with pytest.raises(ValueError, match="settings differ"):
        preflight(fit, root)
    freeze.pop("scoring_sources")
    path.write_text(json.dumps(freeze))
    with pytest.raises(ValueError, match="archived"):
        preflight(fit, root)


def test_weights_must_match_declared_architecture_before_scoring(scoring_fixture):
    root, fit = scoring_fixture
    # An internally consistent receipt still cannot pair a two-frame model with a
    # three-frame history. Check loading of the actual state, not just its checksum.
    plan_path, frozen_path = fit/"plan.json", fit/"frozen.json"
    plan = json.loads(plan_path.read_bytes())
    plan["history"] = 3
    plan_path.write_text(json.dumps(plan))
    frozen = json.loads(frozen_path.read_bytes())
    frozen.update(history=3, training_plan_sha256=digest(plan_path))
    frozen_path.write_text(json.dumps(frozen))
    with pytest.raises(RuntimeError, match="size mismatch"):
        preflight(fit, root)
