"""Bundle the V4 working-tree delta against the verified pre-V4 snapshot."""
import argparse
import csv
from difflib import unified_diff
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from perception_lab.run_artifacts import git_head, source_paths


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git","-c","core.quotepath=false",*args],cwd=ROOT)


def csv_write(target, rows):
    with target.open("x",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--review",type=Path,help="Signed independent review document in the repository")
    p.add_argument("--review-status",choices=("PASS","PASS_WITH_WARNINGS","FAIL","NOT_VERIFIABLE"))
    args=p.parse_args()
    head = git_head(ROOT)
    if bool(args.review)!=bool(args.review_status):
        p.error("--review and --review-status must be supplied together")
    review=None
    if args.review:
        name=args.review.resolve().relative_to(ROOT).as_posix()
        if args.review_status not in args.review.read_text(encoding="utf8"):
            raise ValueError("The supplied independent review does not contain this status")
        review=dict(path=name,status=args.review_status,sha256=digest(args.review))
    freeze=args.run/"freeze"
    receipt=json.loads((freeze/"receipt.json").read_text(encoding="utf8"))
    if digest(freeze/"worktree.zip")!=receipt["snapshot_sha256"]:
        raise ValueError("Invalid pre-V4 baseline")
    try:
        names = source_paths(ROOT, head)
    except FileNotFoundError:
        p.exit(2, "The source archive needs the Git executable to evaluate file exclusions.\n")
    target=args.run/"handoff"
    target.mkdir(exist_ok=False)
    with (freeze/"worktree.csv").open(newline="",encoding="utf8") as f:
        before={r["path"]:r["sha256"] for r in csv.DictReader(f)}
    rows=[]
    with ZipFile(freeze/"worktree.zip") as original, ZipFile(target/"v4_changes.zip","x",ZIP_DEFLATED) as changed, (target/"v4.diff").open("x",encoding="utf8",newline="\n") as patch:
        for name in sorted(names|set(before)):
            path=ROOT/name
            new=path.read_bytes() if path.exists() else b""
            new_sha=hashlib.sha256(new).hexdigest() if path.exists() else ""
            if new_sha==before.get(name):
                continue
            state="modified" if name in before and path.exists() else "added" if path.exists() else "deleted"
            if not (name.startswith(("src/","scripts/","tests/","reports/","docs/","configs/")) or name=="README.md"):
                raise ValueError(f"Unexpected path: {name}")
            old=original.read(name) if name in before else b""
            if path.exists():
                changed.writestr(name,new)
            rows.append(dict(path=name,change=state,before=before.get(name,""),after=new_sha,bytes=len(new)))
            patch.write(f"diff --git a/{name} b/{name}\n")
            if state in ("added","deleted"):
                patch.write("new file mode 100644\n" if state=="added" else "deleted file mode 100644\n")
            old_lines=old.decode("utf-8-sig").splitlines(keepends=True)
            new_lines=new.decode("utf-8-sig").splitlines(keepends=True)
            for line in unified_diff(old_lines,new_lines,
                    fromfile=f"a/{name}" if name in before else "/dev/null",
                    tofile=f"b/{name}" if path.exists() else "/dev/null"):
                patch.write(line.replace("\r\n","\n"))
                if not line.endswith("\n"):
                    patch.write("\n\\ No newline at end of file\n")
    csv_write(target/"files.csv",rows)
    git_check = None
    if head:
        (target/"git_status.txt").write_bytes(git("status","--short","--branch"))
        (target/"staged.txt").write_bytes(git("diff","--cached","--name-only"))
        check=subprocess.run(["git","diff","--check"],cwd=ROOT,capture_output=True)
        (target/"git_diff_check.txt").write_bytes(check.stdout+check.stderr)
        git_check = check.returncode
        if git_check:
            raise ValueError("See git_diff_check.txt for whitespace errors")
    else:
        (target/"git_status.txt").write_text("Unversioned export; index and worktree diff unavailable.\n", encoding="utf8")
    # Retain the freeze utility, including the exact set of inputs it considered.
    helper=ROOT/"outputs/v4_freeze_20261201.py"
    if helper.is_file():
        (target/"pre_v4_freeze.py").write_bytes(helper.read_bytes())
    evidence=[]
    for f in sorted(args.run.rglob("*")):
        rel=f.relative_to(args.run)
        temporary_test_input=len(rel.parts)>1 and rel.parts[0]=="independent_review" and rel.parts[1].startswith("pytest_temp_")
        if f.is_file() and target not in f.parents and not temporary_test_input:
            evidence.append(dict(path=rel.as_posix(),bytes=f.stat().st_size,sha256=digest(f)))
    csv_write(target/"artifacts.csv",evidence)
    with ZipFile(target/"v4_changes.zip") as source:
        for r in rows:
            if r["after"] and hashlib.sha256(source.read(r["path"])).hexdigest()!=r["after"]:
                raise ValueError(r["path"])
    summary=dict(head=head,files=len(rows),evidence=len(evidence),
                 evidence_bytes=sum(r["bytes"] for r in evidence),before_sha256=receipt["snapshot_sha256"],
                 source_zip_sha256=digest(target/"v4_changes.zip"),diff_sha256=digest(target/"v4.diff"),
                 git_diff_check=git_check,source_inventory="checkout" if head else "unversioned_export",
                 independent_review=review,user_acceptance="PENDING",
                 inventory_excludes=["handoff/ (self)", "independent_review/pytest_temp_* (synthetic test scratch inputs)"])
    (target/"receipt.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
