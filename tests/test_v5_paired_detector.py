"""Offline tests. All point arrays, radar records, boxes and review receipts are synthetic."""
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v5_paired_detector as detector


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def test_bitwise_clean_checks_signed_zero_shape_and_dtype():
    a = np.zeros((2, 5), dtype="<f4")
    assert len(detector.assert_clean(a, a.copy())) == 64
    other = a.copy()
    other[1, 2] = -0.
    with pytest.raises(ValueError, match="row 1, feature 2"):
        detector.assert_clean(a, other)
    for invalid in (a.T, a.astype("f8")):
        with pytest.raises(ValueError, match="shape/dtype"):
            detector.assert_clean(a, invalid)


def test_admission_requires_exact_clean_artifacts(tmp_path):
    keys = dict(checkpoint_sha256=detector.frozen.PILLAR_WEIGHT_SHA256, config_sha256=detector.frozen.PILLAR_CONFIG_SHA256,
                base_config_sha256=detector.frozen.BASE_CONFIG_SHA256)
    lock = write(tmp_path/"lock.json", keys)
    summary = write(tmp_path/"summary.json", dict(**keys, status="completed", arm="Clean", completed=6019, planned=6019,
                      failed_frames=0, unattempted=0, scenes=150, smoke_overlap={"frames":100},
                      lock_sha256=detector.frozen.sha256(lock), devkit_readback={"status":"passed","sha256":"json"}))
    score = dict(**keys, status="scored", admit_next_stage=True, samples=6019, scenes=150,
                 inference_summary_sha256=detector.frozen.sha256(summary), predictions_sha256="json")
    p = write(tmp_path/"score.json", score)
    args = SimpleNamespace(clean_dir=tmp_path, clean_score=p)
    assert detector.clean_gate(args)[0]["completed"] == 6019
    for changed in (dict(admit_next_stage=False), dict(predictions_sha256="other"), dict(inference_summary_sha256="other")):
        write(p, score | changed)
        with pytest.raises(ValueError, match="gate"):
            detector.clean_gate(args)


def test_entire_pilot_sequences_and_independent_review_binding(tmp_path):
    scenes = {f"scene-{i:04}":[f"t{i}a",f"t{i}b"] for i in range(31)}
    names = list(scenes)[:30]
    tokens = sum((scenes[n] for n in names), [])
    m = dict(scenes=names, clean_score_sha256="G", sample_tokens=tokens, pilot_frames=60)
    assert len(detector.choose_scenes(scenes, m, "G", "pilot")) == 30
    assert len(detector.choose_scenes(scenes, m, "G", "full")) == 31
    with pytest.raises(ValueError, match="all frames"):
        detector.choose_scenes(scenes, m | {"sample_tokens":tokens[:-1]}, "G", "pilot")
    s = dict(status="completed", scope="pilot", arms=list(detector.PILOT), planned=60, completed=60,
             clean_byte_matches=60, failed_frames=0, total_scenes=30, pilot_manifest_sha256="M", clean_score_sha256="G")
    file = write(tmp_path/"summary.json", s)
    receipt = dict(decision="PASS", reviewer="independent script", pilot_summary_sha256=detector.frozen.sha256(file),
                   pilot_manifest_sha256="M", nn_control_reviewed=True)
    approval = write(tmp_path/"approval.json", receipt)
    assert detector.check_approval(tmp_path, approval, "M","G",60) == detector.frozen.sha256(approval)
    write(approval, receipt | {"nn_control_reviewed":False})
    with pytest.raises(ValueError, match="control"):
        detector.check_approval(tmp_path, approval, "M","G",60)


def test_raw_reader_preserves_invalid_radar_rows_and_exact_length_payload(tmp_path):
    fields = detector.raw.RADAR_FIELDS
    size = ["4" if k in detector.raw.RADAR_FLOATS else ("2" if k=="id" else "1") for k in fields]
    kinds = ["F" if k in detector.raw.RADAR_FLOATS else "I" for k in fields]
    dtype = np.dtype([(n,"<"+k.lower()+s) for n,k,s in zip(fields,kinds,size)])
    rows = np.zeros(3, dtype=dtype)
    rows["id"] = [30,5,103]
    rows["invalid_state"] = [2,0,6]
    rows["vx_comp"] = [-1,3,11]
    header = "\n".join(["# fixture","VERSION 0.7","FIELDS "+" ".join(fields),"SIZE "+" ".join(size),
                        "TYPE "+" ".join(kinds),"COUNT "+" ".join(["1"]*18),"WIDTH 3","HEIGHT 1",
                        "POINTS 3","DATA binary",""]).encode()
    path = tmp_path/"short.pcd"
    path.write_bytes(header+rows.tobytes())
    p = detector.read_radar(path)
    assert p.shape == (3,18) and p[:,4].tolist() == [30,5,103]
    assert p[:,8].tolist() == [-1,3,11] and p[:,14].tolist() == [2,0,6]


def fake_box(token):
    return dict(sample_token=token, translation=[0.,0.,1.],size=[2.,4.,2.],rotation=[1.,0.,0.,0.],
                velocity=[1.,0.], detection_name="car",detection_score=.5,attribute_name="vehicle.moving")


def synthetic_frame(token, arms):
    counts = {a:(10 if a=="Clean" else 5 if a=="Dropout" else 7) for a in arms}
    audit = dict(sample_token=token, official_stack_sha256="stack", official_stack_shape=[10,5],
                 paired=dict(counts=counts,input_sha256={"Clean":"stack"},appended_per_compensation_arm=2),
                 arms={a:{"boxes":1} for a in arms})
    return {a:[fake_box(token)] for a in arms}, audit, {"source":np.array([[6,2],[6,3]])}


def test_scene_resume_export_readback_and_tamper(tmp_path):
    pytest.importorskip("nuscenes")
    root = tmp_path/"scenes"
    root.mkdir()
    path, seq, arms = root/"scene-0001", ["alpha","beta"], detector.PILOT
    def generate():
        yield from (synthetic_frame(t,arms) for t in seq)
    digest = detector.write_scene(path,seq,arms,"l",generate,0)
    assert detector.write_scene(path,seq,arms,"l",lambda: pytest.fail("should resume"),0) == digest
    with gzip.open(path/"frames.jsonl.gz","rt") as f:
        assert [json.loads(line)["sample_token"] for line in f] == seq
    for arm in ("Clean",detector.paired.GATED):
        r = detector.export_arm(tmp_path,arm,{path.name:seq},"l",0,destination=tmp_path/"temporary-output")
        assert r["meta"]["use_radar"] == (arm != "Clean")
        assert r["sample_tokens"] == 2 and r["boxes"] == 2 and r["status"] == "passed"
    (path/"lineage"/"beta.npz").write_bytes(b"damage")
    with pytest.raises(ValueError, match="receipt"):
        detector.verify_scene(path,arms,seq,"l")


def test_partial_shard_never_publishes(tmp_path):
    path = tmp_path/"scene-0001"
    def short():
        yield synthetic_frame("t",detector.MAIN)
    with pytest.raises(ValueError):
        detector.write_scene(path,["t","missing"],detector.MAIN,"lock",short,0)
    assert not path.exists()


def test_deterministic_gate_needs_all100_and_exact_bytes_plus_layers():
    hashes = {"smoke_predictions.json":"ab"}
    r = dict(all_compared_pass=True, token_order_ok=True, original_frame_gate_failed=0,
             input_log_hash_mismatches=0, reference_frames=100, candidate_frames=100,common_frames=100,
             reference_file_hashes=hashes, candidate_file_hashes=hashes)
    layers = dict(passed=True, same_process=False, frames=3, frames_with_all_stage_bytes_equal=3,
                  complete_predictions_byte_identical=True)
    detector.check_repro_reports(r, layers)
    with pytest.raises(ValueError, match="100-frame"):
        detector.check_repro_reports(r | {"candidate_file_hashes":{"smoke_predictions.json":"bb"}}, layers)
    with pytest.raises(ValueError, match="three-frame"):
        detector.check_repro_reports(r, layers | {"same_process":True})


def test_paired_frame_uses_full_official_pipeline_reset_rng_and_reruns_clean(monkeypatch):
    # Synthetic single-scan scene with nine repeated history slots. The input
    # never goes near CUDA; the stubs record the native reader/preparation path.
    token = "abc"
    s = dict(sample_data_token="key", lidar_path="key.bin", time_lag=0., transform_matrix=None)
    info = dict(token=token, sweeps=[s]*9, lidar_timestamp_us=100)
    scan = detector.paired.LidarScan("key","scene",100,np.array([[5,0,0,8,42],[0,4,1,9,11]],np.float32),
                                     np.eye(4), np.eye(4))
    calls = []
    class Dataset:
        infos = [info]
        def get_lidar_with_sweeps(self, idx, max_sweeps):
            assert idx==0 and max_sweeps==10
            np.random.choice(9,9,replace=False)
            self.reader_sweeps = [dict(detector.frozen.sweep_record(s),points_after_ego_filter=2)]*9
            arr = np.tile(scan.points,(10,1))
            arr[:,4] = 0.
            return arr
        def __getitem__(self,i):
            points = self.get_lidar_with_sweeps(i,max_sweeps=10)
            calls.append(np.random.random())
            return {"points":points,"metadata":{"token":token}}
        def collate_batch(self,rows):
            return rows[0]
        def generate_prediction_dicts(self,batch,results,names):
            return results
    class SensorStub:
        def build(self,_info,slots,seed):
            return detector.paired.build_paired_inputs([scan],[],reader_tokens=slots,seed=seed)
    stub = SimpleNamespace(manual_seed=lambda _:None,get_rng_state=lambda:None,set_rng_state=lambda _:None,
                           cuda=SimpleNamespace(get_rng_state=lambda:None,set_rng_state=lambda _:None,synchronize=lambda:None))
    monkeypatch.setitem(sys.modules,"torch",stub)
    monkeypatch.setitem(sys.modules,"pcdet.models",SimpleNamespace(load_data_to_gpu=lambda _:None))
    monkeypatch.setitem(sys.modules,"pcdet.datasets.nuscenes.nuscenes_utils",
                        SimpleNamespace(transform_det_annos_to_nusc_annos=lambda ann,idx:ann))
    d = Dataset()
    actual = d.get_lidar_with_sweeps(0,10)
    archived = {"frame":dict(sample_token=token,seed=detector.frozen.seed_for_token(token,13),
                            stack_shape=list(actual.shape),reader_sweeps=d.reader_sweeps,
                            planned_sweeps=[detector.frozen.sweep_record(s)]*9,lidar_timestamp_us=100),
                "predictions":[fake_box(token)]}
    model = lambda _:({"results":{token:[]}}, None)
    out, audit, lineage = detector.paired_frame(d,0,archived,SensorStub(),13,model,[],None,detector.PILOT)
    assert len(calls)==6 and len(set(calls))==1
    assert out["Clean"]!=archived["predictions"] and all(out[a]==[] for a in detector.PILOT)
    assert audit["prediction_origin"]=="fresh_deterministic_per_arm" and audit["stock_clean_boxes"]==1
    assert len(lineage["source"])==0 and audit["paired"]["padded_slots"]==9
    with pytest.raises(ValueError, match="independent GPU repeat"):
        detector.paired_frame(d,0,archived,SensorStub(),13,model,[],None,detector.PILOT,
                              reference_boxes=[fake_box(token)])
