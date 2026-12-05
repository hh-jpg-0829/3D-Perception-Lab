"""Materialize the code hashes registered by a V4 WSL run before invoking its scorer."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    args=p.parse_args()
    receipt=json.loads((args.run/"freeze.json").read_bytes())
    members=[]
    for name,h in receipt["code"].items():
        path=Path(name)
        relative=path.relative_to(ROOT)
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=h:
            raise ValueError(f"Registered source changed: {name}")
        members.append((relative,h,data))
    folder=args.run/"source"
    folder.mkdir(exist_ok=True)
    for name,h,data in members:
        target=folder/name
        if not target.exists():
            target.parent.mkdir(exist_ok=True,parents=True)
            with target.open("xb") as f:
                f.write(data)
        if hashlib.sha256(target.read_bytes()).hexdigest()!=h:
            raise ValueError(f"Incorrect source replica: {name}")
    print(f"{len(members)} registered source hashes verified")


if __name__=="__main__":
    main()
