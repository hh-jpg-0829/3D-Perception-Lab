"""Run R1 baselines and the separate R3 heuristic, with per-row provenance and CPU timings."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from run_v4_benchmark import DEFAULT, ROOT, fingerprint, save_csv, save_json, table
from perception_lab.pointcloud.kitti import load_kitti_bin
from perception_lab.robustness.v4_confidence import RangeRecovery, SourceKind, trace_research_frame
from perception_lab.robustness.v4_recovery import RecoveryConfig, geometry_metrics, lineage_metrics, recover_scan


def recovery(benchmark, output, config_path):
    config = json.loads(config_path.read_bytes())
    rec_config = RecoveryConfig(**json.loads((ROOT / config["recovery_config"]).read_bytes()))
    receipt = json.loads((benchmark / "receipt.json").read_bytes())
    manifest = benchmark / "manifest.csv"
    if fingerprint(manifest) != receipt["manifest_sha256"]:
        raise ValueError("R0 manifest fingerprint differs")
    protocol = receipt["protocol"]
    output.mkdir(parents=True, exist_ok=False)
    rows, r3_rows = [], []
    for row in table(manifest):
        frame, condition = row["frame"], row["condition"]
        source = Path(row["path"])
        pair_path = benchmark / frame / condition / "observation.npz"
        if fingerprint(source) != row["clean_sha256"] or fingerprint(pair_path) != row["pair_sha256"]:
            raise ValueError(f"R0 inputs changed for {frame}/{condition}")
        clean = load_kitti_bin(source)
        with np.load(pair_path, allow_pickle=False) as data:
            obs, source_index, changed = data["points"], data["source_index"], data["changed_indices"]
            if (not np.array_equal(data["is_generated"], source_index < 0) or
                    not np.array_equal(data["added_indices"], np.flatnonzero(source_index < 0))):
                raise ValueError(f"R0 generated flags or injection indices disagree for {frame}/{condition}")
        folder = output / frame / condition
        folder.mkdir(parents=True)
        for method in protocol["methods"]:
            start = perf_counter()
            estimate = recover_scan(obs, method, config=rec_config)
            elapsed_ms = (perf_counter() - start) * 1000
            metrics = geometry_metrics(clean, estimate.points, tolerance=protocol["metric_tolerance_m"],
                                       bev_cell=protocol["bev_cell_m"])
            kept = estimate.input_index >= 0
            if not np.array_equal(estimate.points[kept], obs[estimate.input_index[kept]]):
                raise ValueError("R1 retained-point lineage mismatch")
            np.savez_compressed(folder / f"{method}.npz", input_index=estimate.input_index,
                                generated_points=estimate.points[~kept])
            rows.append(dict(frame=frame, condition=condition, method=method, milliseconds=elapsed_ms,
                             **metrics, **lineage_metrics(source_index, estimate)))
        start = perf_counter()
        traced = trace_research_frame(obs, source_index=source_index, changed_indices=changed,
                                      local_recovery=RangeRecovery(rec_config))
        elapsed_ms = (perf_counter() - start) * 1000
        geom, evidence = traced.assessment, traced.evidence
        np.savez_compressed(folder / "r3_heuristic.npz", supported=geom.supported,
                            range_residual_m=geom.range_residual_m, echo_confidence=geom.echo_confidence,
                            anomaly_score=geom.anomaly_probability, output_sigma_m=evidence.output_sigma_m,
                            input_index=evidence.result.input_index, source_kind=traced.source_kind,
                            original_index=traced.original_index, generated_points=traced.recovery_candidates)
        sources = {kind.name.lower(): int((traced.source_kind == kind).sum()) for kind in SourceKind}
        r3_rows.append(dict(frame=frame, condition=condition, inputs=len(obs), supported=int(geom.supported.sum()),
                            outputs=len(traced.downstream_points), milliseconds=elapsed_ms, **sources))
    save_csv(output / "geometry.csv", rows)
    save_csv(output / "research.csv", r3_rows)
    save_json(output / "receipt.json", dict(geometry_rows=len(rows), research_rows=len(r3_rows),
              heuristic_calibrated=False, source_kind={i.name:int(i) for i in SourceKind},
              profile=receipt["profile"], r0_manifest_sha256=receipt["manifest_sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args()
    recovery(args.benchmark.resolve(), args.output.resolve(), args.config)
