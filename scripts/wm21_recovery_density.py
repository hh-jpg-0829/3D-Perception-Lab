"""Count historical proposals and measured reference returns per square metre of synthetic wedge."""
import argparse
import csv
import math
from pathlib import Path


def export(source, output):
    with source.open(newline="", encoding="utf8") as handle, output.open("x", newline="", encoding="utf8") as target:
        writer = None
        for row in csv.DictReader(handle):
            width = int(row["width"])
            # For the frozen +/-30 deg maximum angle, the far edge x=40 limits
            # the triangle before the y=+/-24 m boundaries are encountered.
            half_span = 40 * math.tan(math.radians(width / 2))
            if not 0 < half_span <= 24:
                raise ValueError("Wedge was clipped by a side boundary")
            area = 40 * half_span
            record = {key: row[key] for key in ("sequence", "anchor", "target", "method", "width")}
            record.update(area_m2=area, proposals=int(row["supplied"]), withheld=int(row["reference"]),
                          proposal_density_m2=int(row["supplied"])/area,
                          measured_density_m2=int(row["reference"])/area,
                          unmatched_proposals=int(row["fp"]), missed_measurements=int(row["fn"]))
            if writer is None:
                writer=csv.DictWriter(target,list(record))
                writer.writeheader()
            writer.writerow(record)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    export(a.source,a.output)
