"""Seal methods/weights and run the preregistered holdout jobs in isolation."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter


REPO = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)


def fingerprint(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_pairs(items):
    for name, expected in items.items():
        path = REPO / name
        if not path.is_file() or fingerprint(path) != expected:
            raise ValueError(f"Frozen fingerprint mismatch: {name}")


def validate_jobs(spec):
    jobs = spec["jobs"]
    names = [j["name"] for j in jobs]
    if (not jobs or len(set(names)) != len(names)
            or any(not re.fullmatch(r"[A-Za-z0-9_-]{1,90}", n) for n in names)):
        raise ValueError("Duplicate or invalid job identifier")
    if set(j["family"] for j in jobs) != {"ground", "network", "odometry"}:
        raise ValueError("Expected the complete ground, network and odometry job schedule")
    for job in jobs:
        argv = job["argv"]
        if not argv or not all(isinstance(s, str) and s for s in argv):
            raise ValueError(f"Expected an explicit argv list for {job['name']}")
        if not Path(argv[0]).is_absolute() or not Path(argv[0]).is_file():
            raise ValueError(f"Expected a pinned, available absolute interpreter for {job['name']}")


def check_protocol(root):
    record = read(root/"protocol_receipt.json")
    required = {"configs/v33_data_scope.json", "configs/v33_evaluation.json"}
    if set(record["protocol"]) != required:
        raise ValueError("Incomplete initial protocol freeze")
    verify_pairs(record["protocol"])
    scope_digest = record["protocol"]["configs/v33_data_scope.json"]
    if read(root/"data/freeze_receipt.json")["scope_sha256"] != scope_digest:
        raise ValueError("Pose-only freeze differs from preregistered scope")
    data = read(root/"data/ingestion_receipt.json")
    if (data["frozen_scope_sha256"] != scope_digest or data["unique_scans"] != 871 or
            data["manifest_sha256"] != fingerprint(root/"data/five_sequence_manifest.csv")):
        raise ValueError("Incomplete five-drive acquisition evidence")
    verified = read(root/"data/independent_format_readback.json")
    if verified["crc32_sha256_size_match"] != 1782 or verified["aligned_scans"] != 871:
        raise ValueError("Five-sequence independent readback has not passed")
    return record


def seal(root, spec_path):
    record = check_protocol(root)
    spec = read(spec_path)
    validate_jobs(spec)
    for path in (root/"ground_freeze.json", root/"odometry/method_freeze.json"):
        verify_pairs(read(path)["files"])
    net_receipt = root/"network/paired_runs/selection.json"
    net = read(net_receipt)
    verify_pairs(net["source_sha256"])
    verify_pairs({str(net_receipt.parent/e["path"]): e["sha256"] for e in net["checkpoints"]})
    assets = [REPO / p for p in spec["artifacts"]]
    if not assets or not any(p.suffix == ".pt" for p in assets):
        raise ValueError("Provide selection receipts and actual frozen checkpoint files")
    for job in spec["jobs"]:
        assets.append(Path(job["argv"][0]))
    methods = [p for p in (REPO/"src").rglob("*.py")]
    methods += sorted((REPO/"scripts").glob("*.py"))
    methods += sorted(p for p in (REPO/"configs").iterdir() if p.is_file())
    file_hashes = {p.resolve().as_posix(): fingerprint(p) for p in [*methods,*assets]}
    out = root/"independent_eval"
    out.mkdir(exist_ok=False)
    frozen = {"timestamp_utc": now(), "baseline": record["HEAD"],
              "preregistered": record["protocol"], "spec": spec,
              "spec_sha256": fingerprint(spec_path), "artifact_sha256": file_hashes,
              "data_manifest_sha256": fingerprint(root/"data/five_sequence_manifest.csv")}
    save(out/"method_freeze.json", frozen)
    (out/"method_freeze.sha256").write_text(fingerprint(out/"method_freeze.json")+"\n")


def execute(root, name, retry):
    check_protocol(root)
    out = root/"independent_eval"
    freeze = out/"method_freeze.json"
    if fingerprint(freeze) != (out/"method_freeze.sha256").read_text().strip():
        raise ValueError("Modified evaluation job freeze")
    method = read(freeze)
    verify_pairs(method["artifact_sha256"])
    selected = [j for j in method["spec"]["jobs"] if not name or j["name"] == name]
    if not selected:
        raise ValueError(f"Unknown job: {name}")
    for job in selected:
        directory = out/job["name"]
        directory.mkdir(exist_ok=True)
        prior = sorted(directory.glob("attempt_*/result.json"))
        if prior and read(prior[-1])["returncode"] == 0:
            print(f"{job['name']} previously finished; retained", flush=True)
            continue
        past = list(directory.glob("attempt_*"))
        if past and not retry:
            raise ValueError(f"Retained failed/incomplete attempt for {job['name']}. Use --retry explicitly.")
        attempt = directory/f"attempt_{len(past)+1:03}"
        attempt.mkdir()
        env = os.environ.copy()
        env.update(PYTHONPATH=str(REPO/"src"), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONUNBUFFERED="1", MPLCONFIGDIR=str(root/"mpl"))
        env.update(job.get("env", {}))
        argv = list(job["argv"])
        flags = [flag for flag in ("--output", "--output-dir", "--out") if flag in argv]
        if len(flags) != 1:
            raise ValueError(f"Expected an explicit new output directory for {job['name']}")
        index = argv.index(flags[0])+1
        original = Path(argv[index])
        if not original.resolve().is_relative_to(root):
            raise ValueError(f"Expected output under the run root: {original}")
        if past:
            argv[index] = str(original.with_name(f"{original.name}.retry_{len(past)+1:03}"))
        info = {"job": job["name"], "family": job["family"], "argv": argv,
                "cwd": str(REPO), "start_utc": now(), "freeze_sha256": fingerprint(freeze),
                "threads": {k: env[k] for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS")},
                "retry": bool(past)}
        save(attempt/"started.json", info)
        start = perf_counter()
        with (attempt/"stdout_stderr.log").open("xb") as log:
            proc = subprocess.run(argv, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        info.update(returncode=proc.returncode, wall_seconds=perf_counter()-start, end_utc=now(),
                    stdout_sha256=fingerprint(attempt/"stdout_stderr.log"))
        save(attempt/"result.json", info)
        print(json.dumps(info, ensure_ascii=False), flush=True)
    failed = [job["name"] for job in selected if
              read(sorted((out/job["name"]).glob("attempt_*/result.json"))[-1])["returncode"]]
    if failed:
        raise SystemExit(f"Logged unsuccessful jobs: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    mode = parser.add_subparsers(dest="mode", required=True)
    s = mode.add_parser("seal")
    s.add_argument("--spec", type=Path, required=True)
    e = mode.add_parser("execute")
    e.add_argument("--job", help="Run one predeclared job")
    e.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    if args.mode == "seal":
        seal(args.run_root.resolve(), args.spec)
    else:
        execute(args.run_root.resolve(), args.job, args.retry)
