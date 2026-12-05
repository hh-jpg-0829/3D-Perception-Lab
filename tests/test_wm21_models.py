"""Offline contracts for the V2.1 model ablations and supervision masks."""

import importlib
from pathlib import Path

import numpy as np
import pytest


torch = pytest.importorskip("torch")
from perception_lab.world_model.models import build_model
from perception_lab.world_model.wm21_models import input_kind, make_forecaster


@pytest.fixture(scope="module", autouse=True)
def small_threads():
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prior)


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("wm21_train_variants")


@pytest.mark.parametrize("variant,heads", [
    ("cnn_dyn025", ["occupancy", "dynamic"]), ("convgru_dyn100", ["occupancy", "dynamic"]),
    ("binary_cnn_masked", ["occupancy"]), ("tri_cnn", ["occupancy"]),
    ("tri_cnn_obs", ["occupancy", "observable"]), ("space2", ["occupancy"]), ("space4", ["occupancy"]),
    ("temporal_dyn025", ["occupancy", "dynamic"]), ("space4_dyn025", ["occupancy", "dynamic"]),
])
def test_gradient_shape_channels(variant, heads):
    model = make_forecaster(variant)
    c = 3 if input_kind(variant) == "tristate" else 1
    inputs = torch.rand(2, 4, c, 19, 21)
    out = model(inputs)
    assert list(out) == heads
    assert all(o.shape == (2, 3, 19, 21) for o in out.values())
    sum(o.mean() for o in out.values()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError, match="Expected"):
        model(inputs.flatten(1, 2))


@pytest.mark.parametrize("variant,base", [("cnn_dyn025","cnn"), ("convgru_dyn100","convgru"),
                                         ("temporal_dyn025","transformer")])
def test_auxiliary_head_preserves_initial_occupancy_function(variant, base):
    torch.manual_seed(11)
    legacy = build_model(base, 4, 3)
    torch.manual_seed(11)
    candidate = make_forecaster(variant)
    x = torch.rand(2, 4, 16, 16)
    with torch.inference_mode():
        torch.testing.assert_close(candidate(x.unsqueeze(2))["occupancy"], legacy(x), rtol=0, atol=0)


def test_observable_loss_ignores_unknown_occupancy_logits(trainer):
    truth = torch.tensor([[[[True, False, False]]]])
    free = torch.tensor([[[[False, True, False]]]])
    logits = torch.tensor([[[[-0.5, 0.3, 10.0]]]], requires_grad=True)
    pieces = trainer.loss_parts({"occupancy":logits},truth,torch.zeros_like(truth),free,
                               {"positive_weight":2.0},"tri_cnn")
    pieces["total"].backward()
    assert logits.grad[0,0,0,2].item() == 0
    assert logits.grad[0,0,0,0].item() < 0 < logits.grad[0,0,0,1].item()


def test_horizon_thresholds_and_unachievable_precision(trainer):
    y = np.zeros((1,3,1,4), dtype=bool)
    y[:,:,:,0] = True
    p = np.repeat(np.array([[[[0.1, 0.2, 0.3, 0.4]]]]),3,axis=1)
    p[0,0,0,0] = 0.9
    _, fixed, rows = trainer.calibrate_dynamic(p,y,[0.1,0.7],0.5)
    assert fixed == [0.7,None,None]
    assert len(rows) == 6


def test_input_pack_does_not_consume_future_targets(trainer):
    occ = torch.rand(2,4,12,12) > .5
    free = (torch.rand(2,4,12,12) > .5) & ~occ
    pack = {"history":occ,"history_free":free}
    x = trainer.inputs(pack,slice(None),"tri_cnn")
    pack["future"], pack["dynamic"] = torch.rand(2,3,12,12)>.5,torch.rand(2,3,12,12)>.5
    assert torch.equal(x,trainer.inputs(pack,slice(None),"tri_cnn"))
    assert (x.sum(2)==1).all()
