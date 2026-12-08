"""Offline checks for safe Full CNN training, checkpoint replay and supervision metrics."""
from argparse import Namespace
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_v23_full as training
import run_v23_full_queue as queue


class SyntheticWindows:
    def __len__(self):
        return 4

    def __getitem__(self, index):
        occ = torch.zeros(4, 12, 12, dtype=torch.bool)
        occ[:, 2:8, index+1:index+6] = True
        lidar = torch.zeros(4, 5, 12, 12)
        lidar[:, 0] = occ.float()
        truth = dict(occ=occ, free=~occ, dynamic=occ, box_valid=torch.ones_like(occ),
                     annotated=torch.ones(4, dtype=torch.bool))
        return dict(lidar=lidar), lidar[-1].clone(), truth, torch.ones_like(occ[0]), {"id":index}


def test_interrupted_run_resumes_same_weights(tmp_path, monkeypatch):
    data = SyntheticWindows()
    monkeypatch.setattr(training,"disk_guard",lambda *paths:None)
    args = Namespace(run_dir=tmp_path / "reference",cache_root=tmp_path,learning_rate=.001,seed=7,
                     epochs=2,batch_size=2,checkpoint_steps=1,workers=0,resume=False)
    device = torch.device("cpu")
    identity = {"manifest":"synthetic"}

    def seeded_model():
        torch.manual_seed(71)
        return training.MiniWorldModel("M1",width=4)

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        args.run_dir.mkdir()
        training.run_training(seeded_model(),data,data,args,device,identity)
        expected = torch.load(args.run_dir/"latest.pt",weights_only=True)
        args.run_dir = tmp_path / "interrupt_resume"
        args.run_dir.mkdir()
        checkpoints = []

        def interrupt(*_):
            if checkpoints:
                raise RuntimeError("Simulated disk pressure")
            checkpoints.append(True)

        with monkeypatch.context() as m:
            m.setattr(training,"disk_guard",interrupt)
            with pytest.raises(RuntimeError,match="disk pressure"):
                training.run_training(seeded_model(),data,data,args,device,identity)
        partial = torch.load(args.run_dir/"latest.pt",weights_only=True)
        assert (partial["epoch"],partial["cursor"],partial["global_step"]) == (0,2,1)
        args.resume = True
        training.run_training(seeded_model(),data,data,args,device,identity)
        result = torch.load(args.run_dir/"latest.pt",weights_only=True)
        assert result["completed"] and result["global_step"] == 4
        for key in expected["model"]:
            assert torch.equal(expected["model"][key],result["model"][key])
        assert expected["history"][-1]["development"] == result["history"][-1]["development"]
        with pytest.raises(ValueError,match="differs"):
            training.run_training(seeded_model(),data,data,args,device,{"manifest":"other"})
    finally:
        torch.set_num_threads(threads)


def test_gate_rejects_mini_unverified_or_modified_manifest(tmp_path):
    for name in training.MEMBERS:
        (tmp_path/name).write_text("{}")
    gate = tmp_path/"gate.json"

    def sign(version, verified):
        (tmp_path/"audit.json").write_text(json.dumps(dict(dataset=version,payload_size_verified=verified)))
        hashes = {k:training.sha(tmp_path/k) for k in training.MEMBERS}
        gate.write_text(json.dumps(dict(passed=True,dataset_version="v1.0-trainval",
                                        manifest_sha256=hashes["inputs.jsonl"],files_sha256=hashes,
                                        sources_sha256=training.source_hashes())))

    for version, verified in [("v1.0-mini",True),("v1.0-trainval",False)]:
        sign(version,verified)
        with pytest.raises(ValueError,match="Full trainval"):
            training.legacy_gate_identity(tmp_path,gate)
    sign("v1.0-trainval",True)
    assert training.legacy_gate_identity(tmp_path,gate)["targets.jsonl"] == training.sha(tmp_path/"targets.jsonl")
    record=json.loads(gate.read_bytes())
    record["sources_sha256"]["scripts/gate_v23_full.py"]="modified"
    gate.write_text(json.dumps(record))
    with pytest.raises(ValueError,match="source fingerprint"):
        training.legacy_gate_identity(tmp_path,gate)
    sign("v1.0-trainval",True)
    (tmp_path/"targets.jsonl").write_text('{"changed":true}')
    with pytest.raises(ValueError,match="fingerprints"):
        training.legacy_gate_identity(tmp_path,gate)


def test_validation_refuses_constant_occupied(tmp_path):
    class Occupied(torch.nn.Module):
        def forward(self, obs, *, task):
            b, _, _, h, w = obs["lidar"].shape
            x = torch.ones(b,3 if task=="future" else 1,h,w)
            return dict(occ=x,dynamic=x,uncertainty=x)

    batches = training.loader(SyntheticWindows(),[0,1,2],2,0,3)
    with pytest.raises(RuntimeError,match="All-occupied"):
        training.validation(Occupied(),batches,torch.device("cpu"))


def test_failed_atomic_write_keeps_prior_checkpoint(tmp_path):
    target = tmp_path/"latest.pt"
    target.write_bytes(b"old complete state")

    def fail(stream):
        stream.write(b"partial")
        raise OSError("simulated")

    with pytest.raises(OSError):
        training.atomic_write(target,fail)
    assert target.read_bytes() == b"old complete state"
    assert list(tmp_path.iterdir()) == [target]


def test_queue_selects_common_batch_with_actual_memory_and_group_tradeoffs():
    def record(batch,speed,peak):
        return dict(batch=batch,windows_per_second=speed,peak_reserved_bytes=peak,
                    gpu_total_bytes=100,status="ok")
    profiles={g:[record(4,10,10),record(8,18,20),record(16,30,60)] for g in queue.GROUPS}
    profiles["M7"]=[record(4,14,10),record(8,15,20),record(16,60,93)]
    assert queue.common_batch(profiles)==8
    workers={0:[record(4,4,10)],2:[dict(batch=4,status="insufficient_shared_memory")]}
    assert queue.best_worker(workers)==0
    with pytest.raises(RuntimeError,match="No feasible"):
        queue.common_batch({**profiles,"M7":[dict(batch=4,status="oom")]})


def test_formal_gate_requires_completed_matching_smoke(tmp_path):
    protocol=dict(config=dict(mode="smoke",group="M1",device="cpu",data_root="synthetic",
                              manifest="manifest",learning_rate=.001),
                  manifest="digest",sources={},kernel="digest",gate="digest",torch_version="test")
    training.write_json(tmp_path/"protocol.json",protocol)
    checkpoint=dict(identity=protocol,completed=False,epoch=1,global_step=2,history=[{}])
    torch.save(checkpoint,tmp_path/"latest.pt")
    with pytest.raises(ValueError,match="Incomplete"):
        training.verified_smoke(tmp_path,protocol)
    checkpoint["completed"]=True
    torch.save(checkpoint,tmp_path/"latest.pt")
    training.verified_smoke(tmp_path,protocol)
    with pytest.raises(ValueError,match="fingerprint"):
        training.verified_smoke(tmp_path,{**protocol,"kernel":"different"})


def test_optional_workers_require_io_wait_and_measured_memory():
    gb=1024**3
    row=dict(status="ok",batch=4,timed_steps=5,windows_per_second=20,dataloader_wait_s=.45)
    args=({2:[row]}, {0:10*gb,2:11*gb}, {"working_bytes":6*gb,"limit_bytes":120*gb},gb)
    assert queue.next_worker_trial(2,4,*args)["try_workers"]
    assert not queue.next_worker_trial(2,4,*args[:-1],0)["try_workers"]
    row["dataloader_wait_s"]=.1
    assert not queue.next_worker_trial(2,4,*args)["try_workers"]


def test_gate_writer_and_reader_sign_same_code(tmp_path,monkeypatch):
    import gate_v23_full as writing

    for name in training.MEMBERS:
        (tmp_path/name).write_text("{}")
    (tmp_path/"audit.json").write_text(json.dumps(dict(dataset="v1.0-trainval",payload_size_verified=True)))
    native=tmp_path/"synthetic_kernel"
    native.write_bytes(b"fixture")
    output=tmp_path/"gate_output.json"
    monkeypatch.setattr(sys,"argv",["gate","--root",str(tmp_path),"--manifest",str(tmp_path),
                                   "--cache",str(tmp_path),"--kernel",str(native),"--output",str(output)])
    monkeypatch.setattr(writing,"load_traversal",lambda _:None)
    monkeypatch.setattr(writing,"synthetic_shadow",lambda _:dict(fixture=True))
    monkeypatch.setattr(writing,"FullDataset",lambda *args,**kw:range(20))
    monkeypatch.setattr(writing,"audit_split",lambda ds:dict(first_frames=[dict(free=.2) for _ in ds]))
    monkeypatch.setattr(writing,"dev_controls",lambda ds:
                        {f"all_occupied/{h}/occ":dict(iou=.3) for h in (0,*writing.FUTURE)})
    writing.main()
    result=json.loads(output.read_bytes())
    assert result["sources_sha256"]==training.source_hashes()
    assert set(result["sources_sha256"]) >= {"scripts/gate_v23_full.py","src/perception_lab/world_model/full_training_data.py"}
    assert training.legacy_gate_identity(tmp_path,output)==result["files_sha256"]
