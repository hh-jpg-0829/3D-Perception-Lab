"""Archive this round's source and its changes against the pre-round working tree."""
import argparse
import csv
from difflib import unified_diff
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from perception_lab.run_artifacts import git_head


def git(*args):
    return subprocess.check_output(["git","-c","core.quotepath=false",*args],cwd=ROOT)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    shared=("reports/archive/PROJECT_PROGRESS.md","reports/archive/daily/2026-11-29_daily_progress.md")
    paths={ROOT/n for n in shared}
    for pattern in ("scripts/v35*","tests/test_v35*","configs/v35*",
                    "reports/archive/progress/v35*","reports/archive/audits/*v35*"):
        paths.update(f for f in ROOT.glob(pattern) if f.is_file())
    manifest=[]
    with ZipFile(args.out/"source.zip","x",ZIP_DEFLATED) as archive, (args.out/"source.diff").open("x",encoding="utf8",newline="\n") as patch:
        for path in sorted(paths):
            name=path.relative_to(ROOT).as_posix()
            old=(args.before/path.name).read_bytes() if name in shared else b""
            new=path.read_bytes()
            archive.writestr(name,new)
            previous=old.decode("utf-8-sig").splitlines(keepends=True)
            current=new.decode("utf-8-sig").splitlines(keepends=True)
            patch.write(f"diff --git a/{name} b/{name}\n")
            if not old:
                patch.write("new file mode 100644\n")
            for line in unified_diff(previous,current,fromfile="a/"+name if old else "/dev/null",tofile="b/"+name):
                normalized=line.replace("\r\n","\n")
                patch.write(normalized)
                if not normalized.endswith("\n"):
                    patch.write("\n\\ No newline at end of file\n")
            manifest.append(dict(path=name,change="modified" if old else "added",original_sha256=sha256(old).hexdigest() if old else "",
                                 final_sha256=sha256(new).hexdigest(),bytes=len(new)))
    with (args.out/"files.csv").open("x",encoding="utf8",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=manifest[0]);wr.writeheader();wr.writerows(manifest)
    head = git_head(ROOT)
    status = git("status","--short","--branch") if head else b"Git metadata unavailable.\n"
    (args.out/"git_status.txt").write_bytes(status)
    with ZipFile(args.out/"source.zip") as archive:
        for r in manifest:
            if sha256(archive.read(r["path"])).hexdigest()!=r["final_sha256"]:
                raise ValueError("Source archive mismatch")
    summary=dict(head=head,branch=git("branch","--show-current").decode().strip() if head else None,
                 files=len(manifest),zip_sha256=sha256((args.out/"source.zip").read_bytes()).hexdigest(),
                 diff_sha256=sha256((args.out/"source.diff").read_bytes()).hexdigest(),
                 staged=git("diff","--cached","--name-only").decode().splitlines() if head else None)
    (args.out/"versions.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
