"""Acquire only the three pose-selected KITTI windows; validate every original file."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

from audit_v2_subset import audit
from fetch_kitti_subset import ARCHIVES, CHUNK, Ledger, SMALL_SHA256, collect, fetch, members_for


PROJECT = Path(__file__).resolve().parents[1]
LIMIT_BYTES = 3 * 2**30
KINDS = ("poses", "calib", "labels", "scan")
LICENCES = {"KITTI": "CC BY-NC-SA 3.0", "SemanticKITTI": "CC BY-NC-SA 4.0"}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


class LimitedLedger(Ledger):
    def reserve(self, archive, start, size):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            used = self.db.execute("SELECT COALESCE(SUM(size),0) FROM requests").fetchone()[0]
            if used + size > LIMIT_BYTES:
                self.db.rollback()
                raise RuntimeError("v3.3 cumulative payload reservation would exceed 3 GiB")
            rid = self.db.execute("INSERT INTO requests VALUES (?,?,?,'reserved')",
                                  (archive, start, size)).lastrowid
            self.db.commit()
            return rid


def bootstrap_cache(old, new):
    # Copy only verified small archives and the Velodyne central directory into the new ledger.
    archive = ARCHIVES["scan"]
    parts = [Path(f"scan_{archive.etag}") / f"{i}_{min(archive.size, i+CHUNK)}.part"
             for i in range(archive.directory, archive.size, CHUNK)]
    packages = [Path(f"{key}.zip") for key in SMALL_SHA256]
    for relative in [*packages, *parts]:
        src, dst = old/relative, new/relative
        if src.is_file() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            target = dst.with_suffix(dst.suffix+".copying")
            copyfile(src, target)
            target.rename(dst)
    for key, expected in SMALL_SHA256.items():
        p = new/f"{key}.zip"
        if p.exists() and digest(p) != expected:
            raise ValueError(f"Unexpected cached archive fingerprint: {p}")


def validate_manifest(output, cache, scope, official_old):
    records = {}
    for key in KINDS:
        for line in (cache/f"{key}_members.jsonl").read_text().splitlines():
            r = json.loads(line)
            records[r["path"]] = r
    expected = set().union(*(members_for(scope, key) for key in KINDS))
    if set(records) != expected:
        raise ValueError("Retrieval manifest is incomplete or includes an unexpected file")
    with (output/"inventory/members.csv").open(encoding="utf-8-sig") as f:
        checked = {r["path"]: r for r in csv.DictReader(f)}
    with official_old.open(encoding="utf-8-sig") as f:
        old = {r["path"]: r for r in csv.DictReader(f)}
    if set(checked) != set(records) | set(old) or set(records) & set(old):
        raise ValueError("Unexpected overlap or missing file in the five-sequence inventory")
    merged = []
    for path, m in sorted(checked.items()):
        r = records.get(path, old.get(path))
        if m["status"] != "valid" or r["sha256"] != m["sha256"] or int(r["size"]) != int(m["size_bytes"]):
            raise ValueError(f"Independent inventory mismatch: {path}")
        group = "SemanticKITTI" if r["archive"] == "labels" else "KITTI"
        merged.append({**m, "crc32": r["crc32"], "source": group, "licence": LICENCES[group],
                       "source_url": r["url"], "etag": r["etag"],
                       "acquisition": r["status"] if path in records else "prior_verified",
                       "role": "holdout" if path in records else "development"})
    with (output/"five_sequence_manifest.csv").open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=merged[0])
        w.writeheader()
        w.writerows(merged)
    return len(records), len(merged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, default=PROJECT/"configs/v33_data_scope.json")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prior-cache", type=Path, required=True)
    parser.add_argument("--prior-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        parser.error("workers must be between 1 and 24")
    out = args.output
    receipt = json.loads((out/"freeze_receipt.json").read_bytes())
    if digest(args.scope) != receipt["scope_sha256"] or digest(out/"frozen_scope.json") != digest(args.scope):
        raise ValueError("Missing or mismatching prior pose-only window freeze")
    scope = json.loads(args.scope.read_bytes())
    if (set(scope["sequences"]) != {"05","08","09"} or
            any("image_2" in seq or seq["scans"][1]-seq["scans"][0] != 149
                for seq in scope["sequences"].values())):
        raise ValueError("Expected only three new 150-scan windows")
    cache = out/"cache"
    cache.mkdir(exist_ok=True)
    bootstrap_cache(args.prior_cache, cache)
    ledger = LimitedLedger(cache)
    try:
        a = ARCHIVES["scan"]
        with ZipFile(io.BytesIO(collect(a, a.directory, a.size, cache, ledger, args.workers))) as z:
            compressed = sum(z.getinfo("dataset/"+p).compress_size for p in members_for(scope,"scan"))
        print("Expected Velodyne compressed payload:", compressed, flush=True)
        for key in KINDS:
            fetch(ARCHIVES[key], scope, args.data_root, cache, ledger, args.workers)
    finally:
        usage = {s: int(b) for s,b in ledger.db.execute("SELECT state,SUM(size) FROM requests GROUP BY state")}
        ledger.db.close()
        (out/"transfer.json").write_text(json.dumps({"request_bytes_by_state": usage,
            "budget_bytes": LIMIT_BYTES, "reserved_upper_bound_bytes": sum(usage.values())}, indent=2))
    prior_scope = json.loads((PROJECT/"configs/v2_dataset_scope.json").read_bytes())
    prior_scope["sequences"].update(scope["sequences"])
    combined_path = out/"combined_scope.json"
    combined_path.write_text(json.dumps(prior_scope,indent=2))
    summary = audit(args.data_root, combined_path, out/"inventory") if not (out/"inventory").exists() else json.loads(
        (out/"inventory/summary.json").read_bytes())
    new, total = validate_manifest(out, cache, scope, args.prior_manifest)
    result = {"finished_utc": datetime.now(timezone.utc).isoformat(), "new_files": new,
              "total_files": total, "unique_scans": sum(s["valid_scans"] for s in summary["sequences"].values()),
              "new_scans": 450, "new_labels": 450, "new_calib": 3, "official_reference_poses": 3,
              "payload": usage, "frozen_scope_sha256": digest(args.scope),
              "manifest_sha256": digest(out/"five_sequence_manifest.csv"), "inventory": summary["sequences"]}
    (out/"ingestion_receipt.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
