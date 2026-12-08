"""Prepare split-local supervision databases before GPU use, without reading validation scans."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from perception_lab.world_model.full_box_labels import box_index_path, build_box_index


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","manifest","cache","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    frozen=ROOT/"configs/v23_full_scene_split.json"
    splits=json.loads(frozen.read_bytes())
    if splits!=json.loads((args.manifest/"split.json").read_bytes()):
        raise ValueError("Split differs from frozen scene list")
    audit=json.loads((args.manifest/"audit.json").read_bytes())
    if audit["dataset"]!="v1.0-trainval":
        raise ValueError("Expected Full metadata")
    meta=args.root/audit["dataset"]
    for name in ("sample","scene","sample_annotation"):
        if sha(meta/(name+".json"))!=audit["metadata_tables"][name]["sha256"]:
            raise ValueError("Metadata changed: "+name)
    args.cache.mkdir(parents=True,exist_ok=True)
    disk=shutil.disk_usage(args.cache)
    if disk.used / disk.total >= .90:
        raise RuntimeError("Cache writes suspended at 90% disk usage")
    results={}
    for part in ("train","dev"):
        start=perf_counter()
        scenes=set(splits[part])
        path=box_index_path(args.cache,audit,scenes)
        reused=path.exists()
        if not reused:
            build_box_index(path,meta,scenes)
        connection=sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
        try:
            keyframes,box_bytes=connection.execute("SELECT COUNT(*), SUM(length(payload)) FROM boxes").fetchone()
        finally:
            connection.close()
        if keyframes != audit["windows_by_split"][part]["anchors"] or box_bytes % 88:
            raise ValueError(f"Keyframe roster or packed box dimensions differ for {part}")
        results[part]=dict(scenes=len(scenes),samples=keyframes,boxes=box_bytes//88,bytes=path.stat().st_size,
                           sha256=sha(path),seconds=perf_counter()-start,reused=reused)
        print(part,results[part],flush=True)
    with args.output.open("x",encoding="utf8") as out:
        json.dump(results,out,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
