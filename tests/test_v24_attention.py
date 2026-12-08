"""Offline causal, missing-sensor, support and gradient checks of token attention."""
import pytest

torch=pytest.importorskip("torch")
from perception_lab.world_model.v24_attention import FactorizedPatchPreflight


def fixture():
    torch.manual_seed(12)
    m=FactorizedPatchPreflight(stem_hw=8,stem_channels=4,patch=4,width=16,
                              spatial=1,temporal=1,dropout=0.).eval()
    x=torch.randn(1,4,3,4,8,8)
    mask=torch.ones(1,4,3,8,8,dtype=torch.bool)
    t=torch.tensor([[-.16,-.10,-.04,0.]])
    return m,x,mask,t


def test_temporal_causality_and_gradients():
    model,x,mask,t=fixture()
    x.requires_grad_(True)
    actual=model(x,mask,t)
    copy=x.detach().clone()
    copy[:,2:]+=torch.randn_like(copy[:,2:])*50
    altered=model(copy,mask,t)
    torch.testing.assert_close(altered[:,:2],actual[:,:2],rtol=0,atol=0)
    actual[:,:2].square().mean().backward()
    assert torch.count_nonzero(x.grad[:,2:])==0 and x.grad[:,:2].abs().sum()>0


def test_missing_modalities_leave_zero_support_and_finite_values():
    model,x,mask,t=fixture()
    mask[:,:,1:]=False
    actual=model(x,mask,t)
    x[:,:,1:]=float("nan")
    torch.testing.assert_close(model(x,mask,t),actual)
    mask[:]=False
    empty=model(x,mask,t)
    assert torch.equal(empty,torch.zeros_like(empty))
    empty.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("invalid",[[.1,.2,.3,.4],[-.2,-.1,-.1,0.],[-.3,-.2,-.1,-.05]])
def test_future_duplicate_or_unanchored_timestamps_are_rejected(invalid):
    model,x,mask,_=fixture()
    with pytest.raises(ValueError,match="timestamps"):
        model(x,mask,torch.tensor([invalid]))
