import json
from pathlib import Path
import sys

import pytest

torch=pytest.importorskip("torch")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from v23_full_batch_eval import METHODS, find_runs, jobs
from v23_full_bev_eval import sensor_control


@pytest.mark.parametrize("group", ["M7", "T3"])
def test_rejects_checkpoint_trained_with_different_source(group):
    from train_v23_full import training_source_hashes
    from train_v24_full import model_sources
    from v23_full_freeze_candidates import check_training_sources

    identity = (model_sources if group == "T3" else training_source_hashes)()
    check_training_sources(group, identity)
    identity[next(iter(identity))] = "changed"
    with pytest.raises(ValueError, match="Training implementation differs"):
        check_training_sources(group, identity)


def test_history_control_preserves_anchor_and_input():
    x=torch.ones(1,4,5,2,2)
    obs={"lidar":x,"motion_prior":torch.ones_like(x),"camera_valid":torch.ones(1,4,dtype=torch.bool)}
    masked=sensor_control(obs,"history_off")
    assert torch.equal(masked["lidar"][:,-1],x[:,-1])
    assert not masked["lidar"][:,:3,0].any() and masked["lidar"][:,:3,2].all()
    assert not masked["motion_prior"].any() and x.all()
    assert not masked["camera_valid"][:,:3].any() and masked["camera_valid"][:,-1].all()
    quality=sensor_control(obs,"quality_off")
    assert not quality["lidar"][:,:,1:3].any() and quality["lidar"][:,:,3:].all()


def test_final_roster_requires_all_primary_seed_and_excludes_architecture_ablations(tmp_path):
    for group in METHODS:
        d=tmp_path/group
        d.mkdir()
        (d/"queue_complete.json").write_text("{}")
        (d/"protocol.json").write_text(json.dumps({"config":{"mode":"train","group":group,"seed":7}}))
    r=find_runs([tmp_path])
    plans=list(jobs(r,7))
    assert len(plans)==len(set(plans)) and ("T3",7,"velocity_shuffle") in plans
    assert ("persistence",0,"clean") in plans
    (tmp_path/"T2"/"protocol.json").write_text(json.dumps({"config":{"mode":"train","group":"T2","seed":7,"spatial":False}}))
    with pytest.raises(ValueError,match="Missing"):
        find_runs([tmp_path])
