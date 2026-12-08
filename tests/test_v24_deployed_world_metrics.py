import csv
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v24_deployed_world_metrics import checked_reference, file_hash, paired_counts


def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_known_occupancy_uses_paired_grid_counts(tmp_path):
    a = dict(scene="scene-a", anchor="a", task="future", sweep_offset=2, domain="known_occ",
             method="T1", seed=4, evaluated_cells=20, elapsed_seconds=".1", tp=3, fp=1, fn=1)
    left = table(tmp_path / "left", [a])
    right = table(tmp_path / "right", [dict(a, tp=2, fp=1, fn=2)])
    result = paired_counts(left, right, "bev", "T1", 4)
    assert result["metrics"][0]["delta_pp"] == pytest.approx(-20.)
    with pytest.raises(ValueError, match="labelled support"):
        paired_counts(left, table(right, [dict(a, fn=2)]), "bev", "T1", 4)


def test_surface_fscore_uses_both_directions_and_all_anchors(tmp_path):
    a = dict(scene="s", anchor="a", method="T3_seed_4", budget=512, domain="dynamic", n_out=4,
             n_ref=2, hit_out=2, hit_ref=2, candidates=8, candidate_sha256="pool", reference_sha256="truth")
    empty = dict(a, anchor="missing", n_out=0, n_ref=2, hit_out=0, hit_ref=0)
    left = table(tmp_path / "left", [a, empty])
    right = table(tmp_path / "right", [empty, dict(a, hit_out=4)])
    result = paired_counts(left, right, "geometry", "T3", 4)
    assert result["frames"] == 2
    assert result["metrics"][0]["reference"] == .5
    assert result["metrics"][0]["deployed"] == pytest.approx(2/3)
    for field in ("reference_sha256", "candidate_sha256", "n_ref"):
        with pytest.raises(ValueError, match="support differs"):
            paired_counts(left, table(right, [empty, dict(a, **{field:3})]), "geometry", "T3", 4)
    with pytest.raises(ValueError, match="rosters"):
        paired_counts(left, table(right,[a]), "geometry", "T3", 4)
    with pytest.raises(ValueError, match="Duplicate"):
        paired_counts(left, table(right,[a,a]), "geometry", "T3", 4)


def test_reject_cross_attempt_and_changed_reference(tmp_path):
    group = "T1_4_clean"
    run = tmp_path / group / "attempt_10"
    run.mkdir(parents=True)
    files = {}
    for name in ("summary.json","frames.csv"):
        (run/name).write_text("test", encoding="utf8")
        files[name] = file_hash(run/name)
    ref = {"freeze_sha256":"freeze","forecast":{group:group+"/attempt_10"}}
    (tmp_path/"complete.json").write_text(json.dumps(ref), encoding="utf8")
    (run.parent/"complete.json").write_text(json.dumps(dict(attempt=run.name, proof="freeze", sha256=files)))
    assert checked_reference(tmp_path, "freeze","bev","T1",4) == run
    with pytest.raises(ValueError, match="bound to this freeze"):
        checked_reference(tmp_path, "other","bev","T1",4)
    (run/"frames.csv").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        checked_reference(tmp_path, "freeze","bev","T1",4)
