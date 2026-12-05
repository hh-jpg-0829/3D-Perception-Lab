"""Synthetic-only behavior checks for the optional PyTorch models."""

import pytest

torch = pytest.importorskip("torch", reason="LiDAR-WM-Lite uses the dedicated torch interpreter")
from perception_lab.world_model.models import build_model


@pytest.fixture(scope="module", autouse=True)
def small_cpu_thread_pool():
    # Tiny convolution inputs are slower when distributed over many threads.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("name", ["cnn", "convgru", "transformer"])
def test_shape_backward_and_parameters(name):
    model = build_model(name, history=4, horizons=3)
    generator = torch.Generator().manual_seed(9)
    inputs = (torch.rand(2, 4, 31, 28, generator=generator) > 0.8).float()
    targets = (torch.rand(2, 3, 31, 28, generator=generator) > 0.7).float()
    outputs = model(inputs)
    assert outputs.shape == targets.shape
    loss = torch.nn.functional.binary_cross_entropy_with_logits(outputs, targets)
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert model.input_skip.weight.grad.abs().max() > 0
    assert model.encoder[0].weight.grad.abs().max() > 0


def test_attention_prefix_cannot_depend_on_later_tokens():
    generator = torch.Generator().manual_seed(1234)
    model = build_model("transformer", history=4, horizons=3).eval()
    original = torch.randn(6, 4, 32, generator=generator)
    edited = original.clone()
    edited[:, 2:] = torch.randn(6, 2, 32, generator=generator) * 5.0
    with torch.inference_mode():
        a, b = model.temporal_tokens(original), model.temporal_tokens(edited)
    torch.testing.assert_close(a[:, :2], b[:, :2], rtol=0, atol=1e-6)
    assert (a[:, -1] - b[:, -1]).abs().max() > 0.1


@pytest.mark.parametrize("name", ["cnn", "convgru", "transformer"])
def test_logits_have_no_cross_sample_dependency(name):
    model = build_model(name, history=4, horizons=3).eval()
    generator = torch.Generator().manual_seed(4)
    pair = torch.randn(2, 4, 16, 24, generator=generator)
    with torch.inference_mode():
        joint, single = model(pair), model(pair[:1])
    torch.testing.assert_close(joint[:1], single, rtol=1e-5, atol=1e-6)


def test_invalid_model_parameters_and_missing_history():
    with pytest.raises(ValueError, match="unknown occupancy"):
        build_model("unknown", history=4, horizons=3)
    with pytest.raises(ValueError, match="positive integers"):
        build_model("transformer", history=0, horizons=3)
    model = build_model("cnn", history=4, horizons=3)
    with pytest.raises(ValueError, match="shape"):
        model(torch.zeros(2, 3, 10, 12))
