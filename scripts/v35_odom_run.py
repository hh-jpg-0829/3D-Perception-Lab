"""Freeze and run the four unchanged v3.3 trackers on the sequence 01 replication window."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from v33_odometry import KISS_PY, ROOT, plot, read_rows, score, write_table


METHODS = ("I0", "I1", "I4", "I5")
REPLICATION = Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "data/v34_holdout/replication"
OLD = Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "outputs/v33_20261129_124751"
FILES = [*sorted((ROOT / "src/perception_lab").rglob("*.py")),
         *[ROOT / "scripts" / f for f in ("v35_odom_run.py", "v33_odometry.py",
            "v33_odometry_kiss.py", "v33_odometry_diagnose.py", "run_icp_odometry.py")],
         *[ROOT / "configs" / f for f in ("v33_odometry.json", "icp_kitti.yaml", "perception_kitti.yaml")]]


def fingerprints():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES}


def native_kiss_bindings():
    """Fingerprint the installed package in the selected KISS interpreter."""
    site = subprocess.check_output(
        [str(KISS_PY), "-B", "-c", "import sysconfig; print(sysconfig.get_paths()['platlib'])"],
        text=True,
    ).strip()
    package = Path(site) / "kiss_icp"
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(package.rglob("*")) if path.suffix in (".pyd", ".so")}


def run(out):
    out.mkdir(exist_ok=False, parents=True)
    sources = fingerprints()
    freeze = dict(utc=datetime.now(timezone.utc).isoformat(), sequence="01", first=0, last=599,
                  input=str(REPLICATION), methods=METHODS, source_sha256=sources,
                  official_release="kiss-icp==1.3.0", config=json.loads((ROOT/"configs/v33_odometry.json").read_bytes()),
                  evaluation="Unscaled first-frame and SE3 ATE, signed Z, RPE gaps 1/5/10, time from read to map update, all failures. Interrupted full-window ATE missing.",
                  official_binding=native_kiss_bindings())
    if not freeze["official_binding"]:
        raise ValueError("Missing native KISS binding")
    (out/"freeze.json").write_text(json.dumps(freeze, indent=2), encoding="utf8")
    base = ["--data-root", str(REPLICATION), "--sequence", "01", "--first", "0", "--last", "599"]
    env = dict(os.environ, PYTHONPATH=str(ROOT/"src"), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    for method in METHODS:
        if fingerprints() != sources:
            raise RuntimeError("Project sources changed during frozen run")
        if method == "I5":
            cmd=[str(KISS_PY), "-B", "-W", "error", str(ROOT/"scripts/v33_odometry_kiss.py"), *base]
        else:
            cmd=[sys.executable, "-B", "-W", "error", str(ROOT/"scripts/v33_odometry.py"),
                 "--worker", method, *base]
        cmd.extend(["--output-dir", str(out/method)])
        print(datetime.now(timezone.utc).isoformat(), method, "start", flush=True)
        with (out/(method + ".log")).open("x", encoding="utf8") as log:
            log.write(json.dumps(cmd)+"\n")
            log.flush()
            subprocess.run(cmd, cwd=ROOT, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    print("All four unscored tracks generated", flush=True)


def tables(out):
    freeze = json.loads((out/"freeze.json").read_bytes())
    if freeze["source_sha256"] != fingerprints():
        raise RuntimeError("Freeze no longer matches")
    dest = out/"tables"
    dest.mkdir(exist_ok=False)
    for method in METHODS:
        score(REPLICATION, "01", out/method, method)
    plot(out, REPLICATION, "01", list(range(600)), METHODS)
    sources = [("development", OLD/"odometry/development/tables/odometry_by_sequence.csv"),
               ("historical_revealed", OLD/"odometry_final/tables/odometry_by_sequence.csv")]
    rows = [dict(scope=scope, **r) for scope, path in sources for r in read_rows(path) if r["method"] in METHODS]
    rows.extend(dict(scope="external_01", **read_rows(out/m/"metrics.csv")[0]) for m in METHODS)
    write_table(dest/"by_sequence.csv",rows)
    for filename in ("pairs","ate","rpe","frames"):
        merged = []
        for row in rows:
            seq, method, scope = row["sequence"], row["method"], row["scope"]
            folder = (OLD/"odometry/development"/seq/"all" if scope=="development" else
                      OLD/"odometry_final"/seq if scope=="historical_revealed" else out)
            for item in read_rows(folder/method/(filename+".csv")):
                merged.append({**item,"scope":scope,"sequence":seq,"method":method})
        write_table(dest/(filename+"_all.csv"), merged)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run","score"))
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    (run if args.phase=="run" else tables)(args.out)
