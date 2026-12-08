"""Preregister disjoint scene representatives without opening scores, annotations or scans."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from perception_lab.world_model.full_training_data import FullDataset, read_rows


def freeze_anchors(scenedesign, inputs):
    chosen = {}
    for row in inputs:
        part, scene = row["split"], row["scene"]
        if part not in scenedesign["scenes"] or scene not in scenedesign["scenes"][part]:
            continue
        token = row["anchor"]
        digest = hashlib.sha256(f"free-replication-anchor-v1/{scene}/{token}".encode()).hexdigest()
        key = part,scene
        if key not in chosen or (digest,token) < chosen[key]:
            chosen[key] = digest,token
    return {part: {scene: chosen[part,scene][1] for scene in scenes}
            for part,scenes in scenedesign["scenes"].items()}


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze","measure"))
    for name in ("manifest","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("root","cache","kernel","frozen"):
        parser.add_argument("--"+name,type=Path)
    args=parser.parse_args()
    protocol=ROOT/"configs/v23_full_observability_replication.json"
    inputs=args.manifest/"inputs.jsonl"
    design=json.loads(protocol.read_bytes())
    anchors=freeze_anchors(design,read_rows(inputs))
    identity=dict(design_sha256=hash_file(protocol),inputs_sha256=hash_file(inputs),anchors=anchors)
    if args.mode=="freeze":
        result=identity
    else:
        if not all((args.root,args.cache,args.kernel,args.frozen)):
            parser.error("Measurement needs --root --cache --kernel --frozen")
        if identity != json.loads(args.frozen.read_bytes()):
            raise ValueError("Preregistered inputs and anchors have changed")
        from gate_v23_full import audit_split
        samples={}
        for part,chosen in anchors.items():
            dataset=FullDataset(args.root,args.manifest,part,args.cache,"M1",20261204,kernel=args.kernel)
            lookup={r["anchor"]:r for r in dataset.rows}
            samples[part]=audit_split(dataset,[lookup[token] for token in chosen.values()])
            del dataset
        result=dict(identity=identity,samples=samples,scope="Descriptive independent diagnostic; cannot authorize training")
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
