"""Audit saved R3 identities and the uncalibrated neutral-score operating point."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_v4_benchmark import fingerprint, save_csv, save_json, table
from perception_lab.robustness.v4_confidence import SourceKind


def audit(run, output):
    geometry = run / json.loads((run/"benchmark_complete.json").read_bytes())["directory"]
    recovered = run / json.loads((run/"recovery_complete.json").read_bytes())["directory"]
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in table(geometry/"manifest.csv"):
        folder = Path(row["frame"]) / row["condition"]
        observation = geometry/folder/"observation.npz"
        result = recovered/folder/"r3_heuristic.npz"
        if fingerprint(observation) != row["pair_sha256"]:
            raise ValueError(f"Observation hash mismatch at {folder}")
        with np.load(observation, allow_pickle=False) as obs, np.load(result, allow_pickle=False) as data:
            source = obs["source_index"]
            inp = data["input_index"]
            retained = inp >= 0
            kinds = np.full(len(source), SourceKind.OBSERVATION, np.uint8)
            kinds[source < 0] = SourceKind.SIMULATED_INJECTION
            kinds[obs["changed_indices"]] = SourceKind.SIMULATED_REWRITE
            if (not np.array_equal(source[inp[retained]],data["original_index"][retained]) or
                    not np.array_equal(kinds[inp[retained]],data["source_kind"][retained]) or
                    not np.all(data["original_index"][~retained] == -1) or
                    not np.all(data["source_kind"][~retained] == SourceKind.RECOVERY_GENERATED) or
                    len(data["generated_points"]) != (~retained).sum()):
                raise ValueError(f"R3 output source mismatch at {folder}")
            support = data["supported"]
            score = data["anomaly_score"]
            truth = (kinds == SourceKind.SIMULATED_REWRITE) | (kinds == SourceKind.SIMULATED_INJECTION)
            # Fixed above-neutral operating point, unsupported rows explicitly abstain.
            flagged = support & (score > .5)
            tp, fp = int((truth & flagged).sum()), int((~truth & flagged).sum())
            rows.append(dict(frame=row["frame"], condition=row["condition"], input_points=len(source),
                             supported=int(support.sum()), abstentions=int((~support).sum()),
                             changed_or_injected=int(truth.sum()), positive_abstentions=int((truth & ~support).sum()),
                             flagged=int(flagged.sum()), tp=tp, fp=fp,
                             precision=tp/(tp+fp) if tp+fp else None,
                             recall_all=tp/truth.sum() if truth.any() else None,
                             r3_output_points=len(inp), r3_generated=int((~retained).sum()),
                             r3_sha256=fingerprint(result)))
    save_csv(output / "row_identity_and_scores.csv",rows)
    save_json(output / "receipt.json",dict(rows=len(rows), total_outputs_checked=sum(r["r3_output_points"] for r in rows),
              threshold_rule="supported and anomaly_score > 0.5; abstentions in all-positive recall denominator",
              calibration="none; neutral cutoff, retrospective development-frame diagnostics",
              source=str(run),csv_sha256=fingerprint(output/"row_identity_and_scores.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    audit(args.run.resolve(),args.output.resolve())
