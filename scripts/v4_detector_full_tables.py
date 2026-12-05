"""Checks and presentation tables for the complete cross-talk validation run."""
import argparse
import json
from pathlib import Path

from v4_detector_report import (detector_timings, paired_failures, plot_ap, read_csv, write_csv)


def main(root, old, out):
    run = root/"full_run"
    scores = root/"full_scores"
    done = json.loads((run/"complete.json").read_bytes())
    if done["failed"] or done["new_per_branch"]!=3649 or done["reused_per_branch"]!=120:
        raise ValueError("Expected exactly 3649 new + 120 paired/reused scans per treatment")
    out.mkdir(exist_ok=False,parents=True)
    fresh = read_csv(run/"fresh_frames.csv")
    if len(fresh)!=4*3649:
        raise ValueError("Incomplete timed processing ledger")
    write_csv(out/"fresh_latency.csv",detector_timings(fresh))
    ap = read_csv(scores/"ap_r40.csv")
    prior = {(r["category"],r["metric"],r["difficulty"]):float(r["ap_r40_percent"]) for r in read_csv(old)}
    table = {(r["condition"],r["method"],r["category"],r["metric"],r["difficulty"]):
                float(r["ap_r40_percent"]) for r in ap}
    deltas = []
    for row in ap:
        cls, metric, difficulty = row["category"], row["metric"], row["difficulty"]
        clean = table["clean","no_processing",cls,metric,difficulty]
        if abs(clean-prior[cls,metric,difficulty])>1.e-9:
            raise ValueError("Historical clean baseline does not match frozen official score")
        baseline = table["cross_talk","no_processing",cls,metric,difficulty]
        value = float(row["ap_r40_percent"])
        deltas.append(dict(**row, delta_vs_clean_pp=value-clean,delta_vs_unprocessed_cross_talk_pp=value-baseline))
    write_csv(out/"delta_ap.csv",deltas)
    plot_ap(ap,out/"full_cross_talk_ap.png",frame_count=3769)
    changes = paired_failures(read_csv(scores/"gt_outcomes.csv"))
    write_csv(out/"paired_gt_changes.csv",changes)
    costs = {r["method"]:r for r in detector_timings(fresh)}
    report = dict(clean_legacy_AP_fields_equal=18, predicted_distinct_ids=3769,
                  throughput_new_scans_per_second=3649/done["fresh_wall_s"],
                  throughput_new_frame_branches_per_second=14596/done["fresh_wall_s"],
                  concurrent_workers=done["cpu_workers"], total_wall_seconds=done["fresh_wall_s"],
                  paired_gt_changes=len(changes),new_latency_by_method=costs)
    (out/"summary.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "old", "out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    main(args.root,args.old,args.out)
