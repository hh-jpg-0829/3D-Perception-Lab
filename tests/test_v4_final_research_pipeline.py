"""Synthetic checks for confidence, provenance and repluggable full-pipeline stages."""
from pathlib import Path

import numpy as np
import pytest

from perception_lab.robustness.v4_confidence import RangeConsistency, SourceKind, trace_research_frame
from perception_lab.robustness.v4_recovery import PastScan, RecoveryResult
from perception_lab.robustness.v4_research import LocalEstimate


def ray_scan():
    angles = np.deg2rad([-.30,-.20,-.10,0,.10,.20,.30,80.0])
    ranges = np.array([10,10,10,18,10,10,10,3])
    return np.column_stack([np.cos(angles)*ranges,np.sin(angles)*ranges,np.zeros(8),np.ones(8)]).astype(np.float32)


def test_consistency_separates_radial_outlier_and_abstains_without_neighbors():
    scan = ray_scan()
    past = (PastScan(scan, np.eye(4), .1),)
    answer = trace_research_frame(scan, history=past)
    g = answer.assessment
    assert g.supported.tolist() == [True] * 7 + [False]
    assert np.isnan(g.range_residual_m[-1]) and g.echo_confidence[-1] == .5
    assert g.range_residual_m[3] == pytest.approx(8.0, abs=2e-6)
    assert g.anomaly_probability[3] > .99
    assert np.min(g.echo_confidence[[0,1,2,4,5,6]]) > .999
    np.testing.assert_array_equal(g.echo_confidence + g.anomaly_probability, np.ones(8))
    assert np.all(np.isfinite(answer.evidence.output_sigma_m)) and np.min(answer.evidence.output_sigma_m) >= 0
    assert answer.evidence.output_sigma_m[-1] >= 0


def test_generated_and_injected_rows_have_distinct_source_codes_even_with_same_sentinel():
    scan = ray_scan()
    src = np.array([4,2,1,7,8,9,10,-1], np.int64)
    seen = []
    def learned_standin(observed, assessment, *, history):
        assert not assessment.echo_confidence.flags.writeable
        seen.append(observed.copy())
        result = RecoveryResult(np.concatenate([observed[[7,3,1]], [[5,5,5,.1]]]).astype(np.float32),
                                np.array([7,3,1,-1],np.int64))
        return LocalEstimate(result, np.array([.1,.2,.3,.5]))
    a = trace_research_frame(scan,source_index=src,changed_indices=[3],local_recovery=learned_standin)
    np.testing.assert_array_equal(a.original_index,[-1,7,2,-1])
    np.testing.assert_array_equal(a.source_kind,[SourceKind.SIMULATED_INJECTION, SourceKind.SIMULATED_REWRITE,
                                                SourceKind.OBSERVATION, SourceKind.RECOVERY_GENERATED])
    np.testing.assert_array_equal(a.recovery_candidates,a.downstream_points[3:4])
    src[3] = 700
    b = trace_research_frame(scan,source_index=src,local_recovery=learned_standin)
    np.testing.assert_array_equal(a.downstream_points,b.downstream_points)
    np.testing.assert_array_equal(a.assessment.echo_confidence,b.assessment.echo_confidence)
    np.testing.assert_array_equal(seen[0], seen[1])


def test_duplicate_directions_and_origin_have_defined_scores_and_empty_supported():
    data = np.tile(np.array([[1,0,0,1]],np.float32),(12,1))
    data[0,:3] = 0
    evidence = trace_research_frame(data)
    np.testing.assert_array_equal(evidence.assessment.supported, [False] + [True] * 11)
    np.testing.assert_equal(evidence.assessment.echo_confidence[1:],1.0)
    empty = trace_research_frame(data[:0])
    assert empty.recovery_candidates.shape == (0,4) and empty.original_index.size == 0


@pytest.mark.parametrize("source,changed", [
    ([3,3],[]), ([-2,1],[]), ([0,-1],[1]), ([0,1],[1,1]), ([0,1],[2]), ([0,1],[-1]),
    ([0,1],[.5]), ([0,1],[[0]]),
])
def test_reject_false_point_identity(source,changed):
    with pytest.raises(ValueError):
        trace_research_frame(ray_scan()[:2],source_index=np.array(source,np.int64),changed_indices=changed)


def test_moved_observation_must_be_declared_as_a_generated_candidate():
    def move(points, assessment, *, history):
        return LocalEstimate(RecoveryResult(points.copy()+1, np.arange(len(points),dtype=np.int64)),
                             np.ones(len(points)))
    with pytest.raises(ValueError,match="coordinates"):
        trace_research_frame(ray_scan(),local_recovery=move)


def test_public_legacy_entry_rejects_relabelled_intensity_and_protects_estimator_inputs():
    from perception_lab.robustness.v4_research import run_research_recovery
    scan = ray_scan()
    initial = scan.copy()
    pose = np.eye(4)
    def geometry(observed, *, history):
        for arr in (observed, observed.base, history[0].points, history[0].current_from_past):
            with pytest.raises(ValueError):
                arr.setflags(write=True)
        return RangeConsistency()(observed,history=history)
    def invalid_estimator(observed, assessment, *, history):
        with pytest.raises(ValueError):
            assessment.echo_confidence.base.setflags(write=True)
        out = observed.copy()
        out[0,3] *= .5
        return LocalEstimate(RecoveryResult(out,np.arange(len(out),dtype=np.int64)),np.zeros(len(out)))
    with pytest.raises(ValueError, match="intensity"):
        run_research_recovery(scan, geometry=geometry, local_recovery=invalid_estimator,
                              history=(PastScan(scan,pose,.1),))
    np.testing.assert_array_equal(scan,initial)
    np.testing.assert_array_equal(pose,np.eye(4))


@pytest.mark.parametrize("params", [
    dict(angle_deg=np.inf),dict(neighbors=True),dict(min_neighbors=9),dict(angle_deg=0),dict(abs_scale_m=0),
])
def test_invalid_heuristic_params(params):
    with pytest.raises(ValueError):
        RangeConsistency(**params)


def test_independent_stage_resume_rejects_modified_outputs(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_v4_full_pipeline import linux_path, stage
    drive = "Q"
    assert linux_path(f"{drive}:/example folder/run") == f"/mnt/{drive.lower()}/example folder/run"
    calls = []
    def test_job(path):
        calls.append(path)
        path.mkdir()
        (path/"result.csv").write_bytes(b"one\n")
        return ["result.csv"]
    out = stage(tmp_path,"trial",test_job)
    assert stage(tmp_path,"trial",test_job) == out and len(calls) == 1
    (out/"result.csv").write_bytes(b"two\n")
    with pytest.raises(ValueError,match="changed"):
        stage(tmp_path,"trial",test_job)


@pytest.mark.parametrize("damage",["modify","remove","extra"])
def test_resume_verifies_every_intermediate_point_file(tmp_path,monkeypatch,damage):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_v4_full_pipeline import stage
    def write_stage(path):
        (path/"clean").mkdir(parents=True)
        np.savez(path/"clean"/"observation.npz", points=ray_scan())
        (path/"summary.csv").write_bytes(b"ok")
        return ["summary.csv"]
    path = stage(tmp_path,"pairs",write_stage)
    pair = path/"clean"/"observation.npz"
    if damage == "modify":
        pair.write_bytes(b"corrupt synthetic fixture")
    elif damage == "remove":
        pair.unlink()
    else:
        (path/"clean"/"unknown.npz").write_bytes(b"extra synthetic fixture")
    with pytest.raises(ValueError,match="changed"):
        stage(tmp_path,"pairs",write_stage)


@pytest.mark.parametrize("key",["geometry_protocol","recovery_config"])
def test_nested_json_change_invalidates_plan_with_unchanged_top_level(tmp_path,monkeypatch,key):
    import json
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_v4_full_pipeline import DEFAULT, input_plan
    cfg = json.loads(DEFAULT.read_bytes())
    nested = tmp_path / "nested.json"
    nested.write_bytes(b"{}")
    cfg[key] = str(nested)
    top = tmp_path / "top.json"
    top.write_text(json.dumps(cfg), encoding="utf8")
    before = input_plan(top,"cpu-smoke")
    nested.write_bytes(b'{"different":true}')
    after = input_plan(top,"cpu-smoke")
    assert before["config_sha256"] == after["config_sha256"]
    assert before["dependencies_sha256"] != after["dependencies_sha256"]
