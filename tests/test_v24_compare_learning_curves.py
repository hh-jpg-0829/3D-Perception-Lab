"""Synthetic authenticated training histories; no dataset payloads or GPU."""
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from scripts.v24_compare_learning_curves import compare, digest, MEMBERS, SHARED, parameter_counts, read_history


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


def record(epoch, h):
    occ_tp = [h, h+1, h+2, h+3]
    occ_fn = [10-t for t in occ_tp]
    free_tp = [6]*4
    free_fn = [2]*4
    iou = [t/12 for t in occ_tp]
    return dict(epoch=epoch,global_step=epoch*2,train_loss=1/epoch,learning_rate=.001,
                development=dict(windows=2,offsets=[0,2,6,10],counts=dict(occ=[occ_tp,free_fn,occ_fn],
                free=[free_tp,occ_fn,free_fn]),known_occ_iou=iou,selection_score=sum(iou)/4,loss=1/epoch))


def synthetic_pair(root):
    torch=pytest.importorskip("torch")
    manifest=root/"manifest"
    manifest.mkdir()
    for filename in MEMBERS:
        save(manifest/filename,{})
    save(manifest/"audit.json",dict(dataset="v1.0-trainval",payload_size_verified=True,
                                    windows_by_split={s:{"windows":n} for s,n in (("train",4),("dev",2),("val",3))}))
    hashes={n:digest(manifest/n) for n in MEMBERS}
    from perception_lab.world_model.mini_model import MiniWorldModel
    from perception_lab.world_model.v24_model import FullTransformer
    rel=Path(__file__).resolve().parents[1]
    shared=dict()
    for n in (*SHARED,"v24_model.py","v24_attention.py","mini_train.py","v23_full_bev_eval.py"):
        prefix="scripts/" if n in ("train_v23_full.py","mini_train.py","v23_full_bev_eval.py") else "src/perception_lab/world_model/"
        file=rel/(prefix+n)
        shared[prefix+n]=digest(file)
    paths=dict(manifest=manifest,release=rel,output=root/"result")
    m1_proof={}
    for group,best in (("M1",1),("T1",2)):
        d=root/("train_"+group)
        paths[group.lower()]=d
        d.mkdir()
        cfg=dict(seed=2,group=group,mode="train",epochs=3,batch_size=2,workers=1,learning_rate=.001,device="cuda")
        protocol=dict(config=cfg,torch_version="synthetic",kernel="k",gate="g",effective_batch=2,
                      gradient_accumulation=1,manifest=hashes,sources={Path(s).name:h for s,h in shared.items()})
        if group=="T1":
            cfg.update(spatial=True,temporal=True)
            protocol.update(cnn_proof={"M1":m1_proof},sources=shared)
        save(d/"protocol.json",protocol)
        history=[record(e,x) for e,x in enumerate((4,4,2) if group=="M1" else (2,4,4),1)]
        save(d/"epochs.json",history)
        model = MiniWorldModel("M1") if group=="M1" else FullTransformer("T1")
        final = model.state_dict()
        torch.save(final,d/"best.pt")
        torch.save(dict(model=final,best_score=history[best-1]["development"]["selection_score"],epoch=3,global_step=6,
                        cursor=0,run_id=d.name,completed=True,identity=protocol,history=history),d/"latest.pt")
        receipt=dict(outputs={n:digest(d/n) for n in ("best.pt","latest.pt","epochs.json")})
        if group=="T1":
            receipt["protocol_sha256"]=digest(d/"protocol.json")
        save(d/"queue_complete.json",receipt)
        if group=="M1":
            m1_proof=dict(protocol=digest(d/"protocol.json"),completed=digest(d/"queue_complete.json"))
    return paths


def test_best_epoch_uses_first_four_offset_max_and_samples_once(tmp_path):
    paths=synthetic_pair(tmp_path)
    summary=compare(**paths)
    assert {k:p["best_epoch"] for k,p in summary["proof"].items()}=={"M1":1,"T1":2}
    assert summary["best_sha256"]["M1"]==digest(paths["m1"]/"best.pt")
    assert summary["official_val_evaluated"] is False
    assert 0 < summary["proof"]["M1"]["trainable_parameters"] < summary["proof"]["T1"]["total_parameters"]
    with (paths["output"]/"curves.csv").open(newline="",encoding="utf8") as f:
        data=list(csv.DictReader(f))
    assert len(data)==6 and data[-1]["dev_occ_iou_10"]==str(7/12)
    assert ET.parse(paths["output"]/"curves.svg").getroot().tag.endswith("svg")
    with pytest.raises(FileExistsError):
        compare(**paths)


def test_corrupt_checkpoints_never_create_report(tmp_path):
    paths=synthetic_pair(tmp_path)
    with (paths["m1"]/"best.pt").open("ab") as f: f.write(b"tamper")
    with pytest.raises(ValueError,match="completion hashes"):
        compare(**paths)
    assert not paths["output"].exists()


def test_parameter_counts_exclude_buffers_and_frozen_weights():
    torch=pytest.importorskip("torch")
    model=torch.nn.Linear(3,2)
    model.bias.requires_grad_(False)
    model.register_buffer("calibration",torch.zeros(7))
    assert parameter_counts(model,model.state_dict()) == dict(trainable_parameters=6,total_parameters=8,buffer_elements=7)
    changed=dict(model.state_dict(),weight=torch.zeros(3,2))
    with pytest.raises(ValueError,match="state_dict signature"):
        parameter_counts(model,changed)


@pytest.mark.parametrize("change",["offset","selection","counts","step"])
def test_rejects_inconsistent_logged_metric(change):
    rec=record(1,2)
    if change=="offset": rec["development"]["offsets"]=[0,1,2,3]
    elif change=="selection": rec["development"]["selection_score"]+=.01
    elif change=="counts": rec["development"]["counts"]["occ"][0][0]+=2
    else: rec["global_step"]+=1
    with pytest.raises(ValueError):
        read_history("M1",dict(epochs=1,batch_size=2),[rec],dict(train=4,dev=2))
