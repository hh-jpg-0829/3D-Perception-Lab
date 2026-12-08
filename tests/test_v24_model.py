import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest
torch=pytest.importorskip("torch")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from train_v24_full import verify_cnn
import train_v23_full as cnn_training
import train_v24_full as v24_training
from perception_lab.world_model.v24_model import FullTransformer, splat_motion_mass


def features():
    torch.manual_seed(29)
    lidar=torch.randn(1,4,5,160,160)
    lidar[:,:,0]=torch.rand(1,4,160,160)>.9
    radar=torch.randn_like(lidar)
    radar[:,:,0]=torch.rand_like(radar[:,:,0])>.99
    intrinsic=torch.eye(3).repeat(1,4,1,1)
    intrinsic[:,:,0,0]=15
    intrinsic[:,:,1,1]=15
    intrinsic[:,:,0,2]=24
    intrinsic[:,:,1,2]=16
    pose=torch.eye(4).repeat(1,4,1,1)
    pose[:,:,:3,:3]=torch.tensor([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    valid=torch.rand(1,4,1,160,160)>.95
    valid[:,-1]=False
    phys=torch.rand(1,4,5,160,160)*valid
    warp=torch.rand(1,4,3,160,160)*valid
    return dict(lidar=lidar,radar=radar,image=torch.randint(0,255,(1,4,3,32,48),dtype=torch.uint8),
                intrinsics=intrinsic,anchor_from_camera=pose,camera_valid=torch.ones(1,4,dtype=torch.bool),
                seconds_from_anchor=torch.tensor([[-.29,-.18,-.095,0.]]),motion_valid=valid,
                motion_prior=phys,warped_history=warp)


@pytest.mark.parametrize("group",("T1","T2","T3"))
def test_real_shapes_losses_and_gradients(group):
    obs=features()
    m=FullTransformer(group)
    hist=m(obs,task="future")
    post=m(obs,task="posterior")
    assert hist["occ"].shape==(1,3,160,160) and post["occ"].shape==(1,1,160,160)
    loss=sum(pred[key].square().mean() for pred in (post,hist) for key in ("occ","dynamic","uncertainty"))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_t3_without_prior_is_parameter_matched_t2():
    obs=features()
    torch.manual_seed(7)
    a=FullTransformer("T2").eval()
    torch.manual_seed(7)
    b=FullTransformer("T3").eval()
    with torch.inference_mode():
        base=a(obs,task="future")["occ"]
        torch.testing.assert_close(b(obs,task="future",intervention="prior_off")["occ"],base,rtol=0,atol=0)
        assert not torch.equal(base,b(obs,task="future")["occ"])
        for k in ("motion_prior","warped_history","motion_valid"):
            obs[k].zero_()
        torch.testing.assert_close(b(obs,task="future")["occ"],base,rtol=0,atol=0)


def test_removed_attention_keeps_history_available():
    obs=features()
    m=FullTransformer("T1",temporal=False,spatial=False).eval()
    with torch.inference_mode():
        a=m(obs,task="posterior")["occ"]
        obs["lidar"][:,:3].zero_()
        assert not torch.equal(m(obs,task="posterior")["occ"],a)


def test_motion_displacement_units_and_direction_with_fractional_gradient():
    velocity=torch.zeros(1,2,6,8,requires_grad=True)
    with torch.no_grad():
        velocity[0,:,2,4]=torch.tensor([1.5,-1.])
    age=torch.full((1,1,6,8),.25)
    valid=torch.zeros_like(age,dtype=torch.bool)
    valid[0,0,2,4]=True
    mass=splat_motion_mass(velocity,age,torch.ones_like(age),valid)
    assert mass[0,0,3,3]==.5 and mass[0,0,4,3]==.5 and mass.sum()==1
    mass[0,0,4,3].backward()
    assert velocity.grad[0,0,2,4]==1
    assert torch.count_nonzero(splat_motion_mass(velocity,age,age,~torch.ones_like(valid)))==0


def test_explicit_residual_starts_at_physics_and_stays_on_measured_support():
    model=FullTransformer("T3")
    obs=features()
    measured,residual,predicted=model.predict_planar_motion(obs)
    assert not torch.count_nonzero(residual)
    torch.testing.assert_close(predicted,measured,rtol=0,atol=0)
    with torch.no_grad():
        model.flow_residual.bias.fill_(1.)
    _,residual,predicted=model.predict_planar_motion(obs)
    valid=obs["motion_valid"].flatten(0,1).expand_as(residual)
    assert torch.all(residual[valid]>0) and torch.all(residual[valid]<2)
    assert not torch.count_nonzero(predicted[~valid])


def test_unfinished_cnn_blocks_transformer(tmp_path):
    (tmp_path/"queue_status.json").write_text(json.dumps(dict(state="running",groups=["M1"])))
    with pytest.raises(ValueError,match="four Full CNN"):
        verify_cnn(tmp_path,{},tmp_path/"absent",tmp_path/"absent")


def test_smoke_formal_checkpoint_and_idempotent_resume(tmp_path,monkeypatch):
    """Exercise the actual train_one entry, without touching a public dataset."""
    monkeypatch.setattr(cnn_training,"disk_guard",lambda *_:None)
    monkeypatch.setattr(v24_training,"disk_guard",lambda *_:None)
    obs=features()
    sample={k:v[0] for k,v in obs.items() if k in ("lidar","seconds_from_anchor")}
    occ=sample["lidar"][-1,0].bool().expand(4,-1,-1)
    gt=dict(occ=occ,free=~occ,annotated=torch.ones(4,dtype=torch.bool),
            dynamic=torch.zeros_like(occ),box_valid=torch.ones_like(occ))
    rows=[(sample,sample["lidar"][-1],gt,torch.ones_like(occ[0]),{"frame":0})]
    args=Namespace(seed=20261204,epochs=1,batch_size=1,workers=0,checkpoint_steps=1,
                   learning_rate=.001,cache_root=tmp_path)
    identity=dict(manifest={"x":"synthetic"},sources={},kernel="unit",gate="unit",torch_version=str(torch.__version__))
    for mode in ("smoke","train","train"):
        cfg=dict(mode=mode,group="T1",device="cpu",data_root="synthetic",manifest="synthetic",
                 learning_rate=.001,seed=args.seed,batch_size=1,spatial=False,temporal=True)
        args.run_dir=tmp_path/(mode+"_T1")
        v24_training.train_one(args,mode,"T1",rows,rows,torch.device("cpu"),{**identity,"config":cfg})
        done=json.loads((args.run_dir/"queue_complete.json").read_bytes())
        assert done["protocol_sha256"]==cnn_training.sha(args.run_dir/"protocol.json")
        assert set(done["outputs"])=={"best.pt","latest.pt","epochs.json"}
