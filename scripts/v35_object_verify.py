"""Re-read only the approved Object val files and check the transfer receipts."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for option in ("plan","receipt","data","out"):
        p.add_argument("--"+option,type=Path,required=True)
    args=p.parse_args()

    def load(path):
        with path.open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        by_name={r["member"]:r for r in rows}
        if len(rows)!=15076 or len(rows)!=len(by_name):
            raise ValueError(f"Incomplete member list: {path}")
        return by_name

    planned=load(args.plan/"object_val_manifest.csv")
    received=load(args.receipt/"verified.csv")
    if set(planned)!=set(received):
        raise ValueError("Mismatch between approved and received files")
    total=0
    for name,row in planned.items():
        record=received[name]
        if any(record[k]!=v for k,v in row.items()):
            raise ValueError(f"Unplanned file or metadata mismatch: {name}")
        path=args.data/name
        if path.stat().st_size!=int(row["unpacked_bytes"]):
            raise ValueError(f"Size mismatch: {name}")
        with path.open("rb") as f:
            if file_digest(f,"sha256").hexdigest()!=record["sha256"]:
                raise ValueError(f"Hash mismatch: {name}")
        total+=int(row["unpacked_bytes"])
    ids={r["id"] for r in planned.values()}
    if len(ids)!=3769:
        raise ValueError("Unexpected number of matched Object frames")
    db=sqlite3.connect((args.receipt/"network.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)
    try:
        budget,ack,uncertain,n=db.execute(
            "SELECT SUM(budget), SUM(received), SUM(CASE WHEN received IS NULL THEN budget ELSE 0 END), COUNT(*) FROM http"
        ).fetchone()
        metadata=db.execute("SELECT SUM(budget) FROM http WHERE kind='metadata'").fetchone()[0]
    finally:
        db.close()
    stats=dict(frames=len(ids),files=len(planned),verified_disk_bytes=total,sha_mismatches=0,
               metadata_conservative_bytes=metadata,acknowledged_member_response_bytes=ack-metadata,
               unknown_or_unconfirmed_request_budget=uncertain,ledger_upper_bytes=budget,
               authorized_limit_bytes=11*2**30,ledger_records=n)
    if budget>stats["authorized_limit_bytes"] or ack+uncertain!=budget:
        raise ValueError("Transfer budget invariant failed")
    with args.out.open("x",encoding="utf8") as f:
        json.dump(stats,f,indent=2)
    print(json.dumps(stats))


if __name__=="__main__":
    main()
