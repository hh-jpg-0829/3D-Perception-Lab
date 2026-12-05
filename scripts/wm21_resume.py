"""Verify the recorded pause and assemble a new writable release without editing run01."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


FREEZES = {
    "budget": "4052c67ffc6bf25b80a30da64cdb5fb154b30093a59473b07a00cd5757465f5c",
    "dynamic": "c5f6be1b415b8b98309aaa92fd938c9585664a8f471c718363ff7e963a079db8",
    "observation": "a39403c89f6f8b3500a4014a45cf7a5284d656233175d66b8d68b0c5d3aa0052",
    "spacetime": "d0a551b155dd1f1c0cb609fb9b6da42f715790fa17b44f0b9ff7590c9ab8e4ff",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Pause checksum differs: {path}")


def main(old, new):
    if new.exists():
        raise FileExistsError(new)
    receipt_paths, folders, files = [], [], []
    weights = 0
    for stage, pinned in FREEZES.items():
        folder = old/"fit/verified"/stage
        path = folder/"frozen.json"
        check(path,pinned)
        frozen = json.loads(path.read_bytes())
        check(folder/"preregistration.json",frozen["preregistration_sha256"])
        for rel,digest in frozen["checkpoints"].items():
            meta=folder/rel
            check(meta,digest)
            for tag, item in json.loads(meta.read_bytes())["epochs"].items():
                check(meta.parent/(tag+".pt"),item["sha256"])
                weights+=1
        folders.append(folder)
        for split in ("validation","test"):
            if (stage,split)==("spacetime","test"):
                continue
            d=old/"score"/stage/split
            receipt=json.loads((d/"receipt.json").read_bytes())
            if (receipt["stage"],receipt["split"],receipt["freeze"])!=(stage,split,pinned):
                raise ValueError(f"Frozen score differs: {d}")
            receipt_paths.append(d/"receipt.json")
            folders.append(d)
    if weights!=54 or len(receipt_paths)!=7:
        raise ValueError("Unexpected pause checkpoint inventory")
    folders.extend(old/d for d in ("observation","observation_analysis","audit"))
    files.extend(p for p in (old/"fit/verified").iterdir() if p.is_file())
    files.extend(p for p in (old/"tests").iterdir() if p.is_file())
    files.extend(old.glob("score_*.log"))
    new.mkdir()
    for src in folders:
        shutil.copytree(src,new/src.relative_to(old))
    for src in files:
        dest=new/src.relative_to(old)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dest)
    record=dict(prior=str(old),weights_checked=weights,freeze_sha256=FREEZES,
                reused={p.relative_to(old).as_posix():sha(p) for p in receipt_paths},
                new_score="score/spacetime/test",old_partial="preserved in original run only")
    (new/"resume_receipt.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    print(f"Verified {weights} checkpoint files and copied {len(receipt_paths)} finished split scores.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old",required=True,type=Path)
    p.add_argument("--new",required=True,type=Path)
    a=p.parse_args()
    main(a.old,a.new)
