"""Package the final V4 source tree and its exact changes since the previous V4 snapshot."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from difflib import unified_diff
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from v4_final_integrity import digest, require, rows, verify_archive

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from perception_lab.run_artifacts import git_head, source_paths


def git(*args):
    return subprocess.check_output(["git", "-c", "core.quotepath=false", *args], cwd=REPO)


def write_csv(path, fields, values):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)


def previous_tree(prior):
    receipt = json.loads((prior / "handoff/receipt.json").read_text())
    files = {}
    for name, field in (("freeze/worktree.zip", "before_sha256"), ("handoff/v4_changes.zip", "source_zip_sha256")):
        path = prior / name
        require(digest(path) == receipt[field], name)
        with ZipFile(path) as archived:
            files.update({key: archived.read(key) for key in archived.namelist()})
    for row in rows(prior / "handoff/files.csv"):
        if row["change"] == "deleted":
            del files[row["path"]]
    return files


def write_patch(stream, name, old, new):
    stream.write(f"diff --git a/{name} b/{name}\n")
    if old is None:
        stream.write("new file mode 100644\n")
    if new is None:
        stream.write("deleted file mode 100644\n")
    def lines(data):
        return (data or b"").decode("utf8").replace("\r\n", "\n").splitlines(keepends=True)

    for line in unified_diff(lines(old), lines(new), fromfile=f"a/{name}" if old is not None else "/dev/null",
                             tofile=f"b/{name}" if new is not None else "/dev/null"):
        stream.write(line)
        if not line.endswith("\n"):
            stream.write("\n\\ No newline at end of file\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    head = git_head(REPO)
    try:
        names = source_paths(REPO, head)
    except FileNotFoundError:
        parser.exit(2, "The source archive needs the Git executable to evaluate file exclusions and verify patches.\n")
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=False)
    before = previous_tree(args.prior)
    if head is None:
        names.update(name for name in before if (REPO / name).is_file())
    hashes, changes = {}, []
    with ZipFile(target / "source.zip", "x", ZIP_DEFLATED) as snapshot, (target / "source.diff").open("x", encoding="utf8", newline="\n") as patch:
        for name in sorted(set(names) | before.keys()):
            path = REPO / name
            require(not name.startswith(("data/", "outputs/", ".venv/", ".git/")), name)
            after = path.read_bytes() if name in names and path.is_file() else None
            if after is not None:
                snapshot.writestr(name, after)
                hashes[name] = hashlib.sha256(after).hexdigest()
            old = before.get(name)
            if after != old:
                changes.append(dict(path=name, change="added" if old is None else "deleted" if after is None else "modified",
                                    before_sha256=hashlib.sha256(old).hexdigest() if old is not None else "",
                                    after_sha256=hashes.get(name, "")))
                write_patch(patch, name, old, after)
    verify_archive(target / "source.zip", hashes)
    write_csv(target / "source_files.csv", ["path", "sha256"], (dict(path=n, sha256=h) for n, h in hashes.items()))
    write_csv(target / "changed_files.csv", ["path", "change", "before_sha256", "after_sha256"], changes)
    if head:
        (target / "git_status.txt").write_bytes(git("status", "--short", "--branch", "--untracked-files=all"))
        (target / "git_worktree.diff").write_bytes(git("diff", "--binary"))
        (target / "git_staged.diff").write_bytes(git("diff", "--cached", "--binary"))
        git("diff", "--check")
    else:
        (target / "git_status.txt").write_text("Unversioned export; index and worktree diff unavailable.\n", encoding="utf8")
    with tempfile.TemporaryDirectory() as temp:
        workdir = Path(temp)
        for row in changes:
            name = row["path"]
            if name in before:
                dst = workdir / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(before[name])
        subprocess.run(["git", "apply", "--check", "--ignore-space-change", str(target / "source.diff")],
                       cwd=workdir, check=True)
    evidence = []
    for path in sorted(args.run.rglob("*")):
        relative = path.relative_to(args.run)
        if target in path.resolve().parents or not path.is_file():
            continue
        if any(p.startswith(("temp_initial", "temp_final", "temp_targeted", "pytest_tmp", "temp_first", "temp_verified"))
               or p == "__pycache__" for p in relative.parts):
            continue
        evidence.append(dict(path=relative.as_posix(), bytes=path.stat().st_size, sha256=digest(path)))
    write_csv(target / "evidence.csv", ["path", "bytes", "sha256"], evidence)
    result = dict(head=head, source_inventory="checkout" if head else "unversioned_export", previous_files=len(before),
                  source_files=len(hashes), changes=len(changes), source_zip_sha256=digest(target / "source.zip"),
                  diff_sha256=digest(target / "source.diff"), patch_dry_run=True, evidence_files=len(evidence),
                  evidence_bytes=sum(r["bytes"] for r in evidence), evidence_csv_sha256=digest(target / "evidence.csv"),
                  prior_artifacts="integrity/verified_sha256.csv", excluded="the snapshot directory itself, test temp directories and bytecode",
                  user_acceptance="PENDING")
    (target / "receipt.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
