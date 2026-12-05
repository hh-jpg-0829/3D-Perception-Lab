"""Synthetic contracts for the paired mini models, metric denominators, and score exports."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from perception_lab.world_model.mini_model import GROUPS, MiniWorldModel, model_loss


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def inputs(size=32):
    lidar = torch.zeros(1,4,5,size,size)
    lidar[:,:,2]=1
    lidar[:,:,0,size//2,size//2]=1
    lidar[:,:,2,size//2,size//2]=0
    r = torch.zeros_like(lidar)
    r[:,:,0,size//2,size//2]=1
    r[:,:,2,size//2,size//2]=.4
    pose = torch.tensor([[0.,0.,1.,0.],[-1.,0.,0.,0.],[0.,-1.,0.,1.3],[0.,0.,0.,1.]])
    k = torch.tensor([[24.,0.,16.],[0.,24.,12.],[0.,0.,1.]])
    return {"lidar":lidar,"radar":r,"image":torch.randint(0,256,(1,4,3,24,32),dtype=torch.uint8),
            "intrinsics":k.repeat(1,4,1,1),"anchor_from_camera":pose.repeat(1,4,1,1),
            "camera_valid":torch.ones(1,4,dtype=torch.bool)}


@pytest.mark.parametrize("group",GROUPS)
def test_heads_gradients_and_allowed_inputs(group):
    torch.manual_seed(11)
    model=MiniWorldModel(group,width=4)
    x=inputs()
    if group in ("M1","M5"):
        for k in ("image","intrinsics","anchor_from_camera","camera_valid"):
            x.pop(k)
    if group in ("M1","M4"):
        x.pop("radar")
    for task,horizons in (("future",3),("posterior",1)):
        y=model(x,task=task)
        assert y["occ"].shape==(1,horizons,32,32)
        assert all(t.isfinite().all() for t in y.values())
        assert torch.count_nonzero(y["camera_gate"])>0 if group in ("M4","M7") else not y["camera_gate"].any()
        assert torch.count_nonzero(y["radar_gate"])>0 if group in ("M5","M7") else not y["radar_gate"].any()
        sum(v.mean() for v in y.values()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_frozen_interventions_equal_removing_velocity_or_disabling_camera():
    model=MiniWorldModel("M7",width=4).eval()
    x=inputs()
    zero=dict(x,radar=x["radar"].clone())
    zero["radar"][:,:,2:]=0
    dark=dict(x,camera_valid=torch.zeros_like(x["camera_valid"]))
    with torch.inference_mode():
        for mode,altered in [("radar_zero",zero),("camera_off",dark)]:
            expected=model(altered,task="posterior")
            actual=model(x,task="posterior",intervention=mode)
            for key in expected:
                torch.testing.assert_close(expected[key],actual[key],rtol=0,atol=0)


def test_unknown_and_unannotated_excluded_from_losses():
    target=torch.zeros(1,4,2,2,dtype=torch.bool)
    target[:,:,0,0]=True
    gt={"occ":target,"free":torch.zeros_like(target),"dynamic":target,"box_valid":target,
        "annotated":torch.zeros(1,4,dtype=torch.bool)}
    out={k:torch.zeros(1,3,2,2,requires_grad=True) for k in ("dynamic","occ","uncertainty")}
    model_loss(out,gt,task="future").backward()
    assert out["occ"].grad[0,0,0,0]<0
    assert out["occ"].grad[0,0,1,1]==0
    assert not out["dynamic"].grad.any()


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    return importlib.import_module("mini_train")


class GeneratedData:
    def __init__(self):
        self.scenes={name:SimpleNamespace(lidar=[None]*30) for name in ("training","validation","test")}
        self.fixture={k:v[0].numpy() for k,v in inputs(160).items()}

    def windows(self,_):
        return [6]

    def recovery_anchors(self,_):
        return [0,6]

    def timestamp(self,_,i):
        return 1_000_000+i*50_000

    def inputs(self,*_,allow_partial=False):
        return self.fixture

    def lidar_frame(self,*_,sector_center):
        damaged=self.fixture["lidar"][-1].copy()
        damaged[0]=0
        damaged[2]=1
        return damaged

    def targets(self,*_,allow_partial=False):
        occ=self.fixture["lidar"][:,0].astype(bool)
        return {"occ":occ,"free":~occ,"dynamic":occ,"static":np.zeros_like(occ),
                "annotated":np.ones(4,bool),"box_valid":np.ones_like(occ)}


def test_separate_cache_training_scoring_and_export(tmp_path,runner):
    fake=GeneratedData()
    cache=tmp_path/"cache"
    (tmp_path/"metrics").mkdir()
    samples=runner.prepare(fake,{"train":["training"],"val":["validation"],"test":["test"]},cache,17)
    train=[a for a in samples if a.split=="train"]
    val=[a for a in samples if a.split=="val"]
    test=[a for a in samples if a.split=="test"]
    assert len(test)==2 and {a.complete for a in test}=={False,True}
    cpu=torch.device("cpu")
    state=runner.train_one("M7",21,{"epochs":1,"learning_rate":.001,"batch_size":1},train,val,
                           cache,tmp_path,cpu)
    net=MiniWorldModel("M7")
    net.load_state_dict(torch.load(state,weights_only=True))
    runner.evaluate(net,"M7",21,test,cache,tmp_path,cpu,1,final=True)
    for a in test:
        fname=tmp_path/"predictions"/"M7"/"seed_21"/"test"/f"{a.i:06d}.npz"
        with np.load(fname) as f:
            assert f["posterior_occ"].shape==(160,160) and np.isfinite(f["posterior_uncertainty"]).all()
        (cache/"test"/f"{a.i:06d}"/"targets.npz").write_bytes(b"labels withheld")
        (cache/"test"/f"{a.i:06d}"/"clean_anchor.npz").write_bytes(b"hidden measurement withheld")
        blind=runner.obs_at(cache,a,"M7","posterior")
        assert blind["lidar"][-1,0].sum()==0
        with torch.inference_mode():
            got=net(runner.stack([blind],cpu),task="posterior")["occ"].sigmoid()[0,0]
        with np.load(fname) as f:
            np.testing.assert_array_equal(f["posterior_occ"],got.numpy().astype("float16"))
