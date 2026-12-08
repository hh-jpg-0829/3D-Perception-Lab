"""Offline contract checks for the after-queue M1/T1 latency comparison."""
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v24_compare_inference_latency as bench


def test_scene_sampling_order_and_validation():
    rows = [{"split":"val","scene":s,"anchor":f"{s}-{i}"} for s in ("a","b") for i in range(5)]
    selected = bench.scene_sample(rows, ["a","b"])
    assert bench.scene_sample(reversed(rows), ["b","a"]) == selected
    assert [r["scene"] for r in selected] == ["a","b"]
    with pytest.raises(ValueError, match="scenes differ"):
        bench.scene_sample(rows, ["a","b","c"])
    with pytest.raises(ValueError, match="repeated"):
        bench.scene_sample(rows + rows[:1], ["a","b"])
    with pytest.raises(ValueError, match="split"):
        bench.scene_sample([dict(rows[0], split="dev")], ["a"])


def test_phase_matching_rejects_input_changes_and_missing_windows():
    selected = [{"scene":"a","anchor":"a-0"}, {"scene":"b","anchor":"b-0"}]
    rows = [dict(**r, method=model, phase=i, lidar_sha256=r["anchor"])
            for i,model in enumerate(bench.ORDER) for r in selected]
    bench.check_paired(rows, selected)
    with pytest.raises(ValueError, match="trial size"):
        bench.check_paired(rows[:-1], selected)
    with pytest.raises(ValueError, match="LiDAR input differs"):
        bench.check_paired(rows[:-1] + [dict(rows[-1],lidar_sha256="altered")], selected)
    with pytest.raises(ValueError, match="Unpaired"):
        bench.check_paired(rows[:-1] + [rows[-2]], selected)


def test_formal_exit_and_summary_receipts(tmp_path):
    deploy, run = tmp_path/"deploy", tmp_path/"run"
    deploy.mkdir()
    args = SimpleNamespace(run=run, deploy=deploy)
    (deploy/"exit_code").write_text("1")
    with pytest.raises(ValueError, match="finish successfully"):
        bench.check_completion(args)
    (deploy/"exit_code").write_text("0")
    _, freeze, _ = bench.paths(args, "M1")
    evaluation = freeze.parent
    evaluation.mkdir(parents=True)
    bench.write_json(freeze, {"candidates":{m:{str(bench.SEED):m} for m in ("M1","T1")}})
    forecast = {}
    for method in ("M1","T1"):
        key=f"{method}_{bench.SEED}_clean"
        dest=evaluation/key/"attempt_test"
        dest.mkdir(parents=True)
        data=dict(split="val",method=method,intervention="clean",seed=bench.SEED,frames=5698,weight_sha256=method)
        bench.write_json(dest/"summary.json",data)
        bench.write_json(dest.parent/"complete.json",dict(proof=bench.sha(freeze),attempt="attempt_test",
                                  sha256={"summary.json":bench.sha(dest/"summary.json")}))
        forecast[key]=(Path(key)/"attempt_test").as_posix()
    bench.write_json(evaluation/"complete.json",dict(freeze_sha256=bench.sha(freeze), forecast=forecast))
    assert bench.check_completion(args)["candidates"]["M1"][str(bench.SEED)]=="M1"
    (dest/"summary.json").write_text("{}")
    with pytest.raises(ValueError, match="Unverified"):
        bench.check_completion(args)


def test_active_gpu_blocks_before_checking_files_or_spawning(monkeypatch):
    import v24_profile_frozen_step as guard
    sample=dict(gpu_capacity_mib=96000,gpu_used_mib=128,effective_ram_available_bytes=40*2**30,
                disk_fraction=.22,shm_available_bytes=2**30,oom_kill=0)
    monkeypatch.setattr(guard, "snapshot", lambda _: sample)
    monkeypatch.setattr(guard.subprocess, "check_output", lambda *a, **k: "7789\n")
    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **k: pytest.fail("unexpected GPU worker"))
    with pytest.raises(RuntimeError, match="occupied"):
        bench.main(SimpleNamespace(cache=Path("cache")))


def test_cpu_synthetic_future_path_and_lidar_identity():
    torch=pytest.importorskip("torch")
    import mini_train as api
    row={"anchor":"a"}
    array=np.zeros((4,3,8,8),np.float32)
    model_calls=[]
    def model(obs, *, task, intervention):
        assert task=="future" and intervention=="clean"
        model_calls.append(obs["lidar"].shape)
        return {"occ":obs["lidar"][:,0]}
    class View:
        def observation(self, given):
            assert given == row
            return {"lidar":array}
    with torch.inference_mode():
        result=bench.measure_one(View(),row,model,torch.device("cpu"),api)
    assert model_calls==[(1,4,3,8,8)]*2
    assert all(result[k]>0 for k in ("input_prepare_ms","input_to_cpu_prediction_ms","device_ready_forward_ms"))
    assert result["lidar_sha256"]==bench.hashlib.sha256(array.tobytes()).hexdigest()
