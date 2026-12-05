"""Verify frozen V3.5/V4 evidence and source-to-output identities without rescoring."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, context):
    if not ok:
        raise ValueError(str(context))


def verify_archive(archive, expected):
    with ZipFile(archive) as zipped:
        require(set(zipped.namelist()) == set(expected), archive)
        for name, checksum in expected.items():
            require(hashlib.sha256(zipped.read(name)).hexdigest() == checksum, name)


def check_identities(geometry):
    config = json.loads((geometry / "protocol.json").read_text())["config"]
    groups = Counter()
    manifest = rows(geometry / "input_manifest.csv")
    for frame in manifest:
        clean = np.fromfile(frame["path"], dtype="<f4").reshape(-1, 4)
        stem = f"{frame['sequence']}_{int(frame['frame']):06d}"
        for condition in config["conditions"]:
            folder = geometry / stem / condition
            meta = json.loads((folder / "metadata.json").read_text())
            require(meta["seed"] == int(frame["seed"]) and meta["condition"] == condition, folder)
            with np.load(folder / "observation.npz", allow_pickle=False) as obs:
                points, source = obs["points"], obs["source_index"]
                deleted, added, changed = (obs[key] for key in ("deleted_indices", "added_indices", "changed_indices"))
                require(len(points) == len(source) and np.isfinite(points).all(), folder)
                require((source >= -1).all() and np.array_equal(source == -1, obs["is_generated"]), folder)
                require(np.array_equal(np.flatnonzero(source == -1), added), folder)
                require(np.array_equal(np.sort(np.r_[source[source >= 0], deleted]), np.arange(len(clean))), folder)
                require(np.array_equal(np.unique(changed), np.sort(changed)) and (changed >= 0).all()
                        and (changed < len(source)).all() and (source[changed] >= 0).all(), folder)
                unmodified = source >= 0
                unmodified[changed] = False
                require(np.array_equal(points[unmodified], clean[source[unmodified]]), folder)
                groups["observations"] += 1
            for method in config["methods"]:
                with np.load(folder / f"{method}.npz", allow_pickle=False) as recovered:
                    index, generated = recovered["input_index"], recovered["generated_points"]
                    retained = index[index >= 0]
                    require((index >= -1).all() and (retained < len(points)).all(), (folder, method))
                    require(len(np.unique(retained)) == len(retained), (folder, method))
                    require(generated.shape == (int((index == -1).sum()), 4)
                            and np.isfinite(generated).all(), (folder, method))
                    groups["recovery_ledgers"] += 1
        groups["real_scans"] += 1
        groups["measured_points"] += len(clean)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-run", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path, help="External project root with data/ and outputs/")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out, prior = args.output, args.historical_run
    out.mkdir(parents=True, exist_ok=False)
    counts, sizes = Counter(), Counter()
    seen = set()
    with (out / "verified_sha256.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "path", "bytes", "sha256"])

        def check(group, path, expected):
            require((group, path) not in seen, ("duplicate entry", group, path))
            seen.add((group, path))
            actual = digest(path)
            require(actual == expected, ("SHA-256 mismatch", group, path, expected, actual))
            size = path.stat().st_size
            writer.writerow([group, path.as_posix(), size, actual])
            counts[group] += 1
            sizes[group] += size

        freeze, handoff = prior / "freeze", prior / "handoff"
        receipt = json.loads((handoff / "receipt.json").read_text())
        check("snapshots", freeze / "worktree.zip", receipt["before_sha256"])
        check("snapshots", handoff / "v4_changes.zip", receipt["source_zip_sha256"])
        check("snapshots", handoff / "v4.diff", receipt["diff_sha256"])
        verify_archive(freeze / "worktree.zip", {r["path"]: r["sha256"] for r in rows(freeze / "worktree.csv")})
        verify_archive(handoff / "v4_changes.zip", {r["path"]: r["after"] for r in rows(handoff / "files.csv") if r["after"]})
        for r in rows(freeze / "legacy_evidence.csv"):
            check("v35_evidence", Path(r["path"]), r["sha256"])
        for r in rows(handoff / "artifacts.csv"):
            check("v4_evidence", prior / r["path"], r["sha256"])
        require((counts["v4_evidence"], sizes["v4_evidence"]) ==
                (receipt["evidence"], receipt["evidence_bytes"]), "Frozen evidence count/size changed")
        geometry = prior / "geometry"
        for r in rows(geometry / "input_manifest.csv"):
            require(r["sequence"] in {"04", "07"}, r["sequence"])
            check("odometry_source", Path(r["path"]), r["sha256"])
        history = args.archive / "outputs/v35_20261129"
        verified = history / "object_transfer/verified.csv"
        check("object_manifest", verified, json.loads((prior / "independent_review/object_files_rehashed.json").read_text())["sha256_table"])
        members = rows(verified)
        for r in members:
            member = Path(r["member"])
            require(member == Path("training") / r["kind"] / (r["id"] + member.suffix), member)
            check("object_" + r["kind"], args.archive / "data/kitti_object_val_v35" / member, r["sha256"])
        require(len(members) == 15076 and len({r["id"] for r in members}) == 3769, "Object scope changed")
    identity = check_identities(geometry)
    require(identity["observations"] == 96 and identity["recovery_ledgers"] == 480, identity)
    summary = dict(groups=counts, bytes_by_group=sizes, identities=identity,
                   frozen_source_members=len(rows(freeze / "worktree.csv")),
                   v4_source_delta_members=len(rows(handoff / "files.csv")),
                   verified_table_sha256=digest(out / "verified_sha256.csv"))
    with (out / "receipt.json").open("x", encoding="utf8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
