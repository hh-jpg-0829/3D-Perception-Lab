"""Register all planned B/C/D arms before scoring and run stages sequentially."""

import argparse
from pathlib import Path
import subprocess
import sys

from wm21_train_budget import CONFIG, read_json, source_receipt
from wm21_train_variants import EXTRA
from wm_train import ROOT, digest, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v1-run", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    args = p.parse_args()
    fit = args.run / "fit/verified"
    cfg = read_json(CONFIG)
    attention = "configs/wm21_attention_ablation.json"
    stages = ("dynamic", "observation", "spacetime")
    arms = {stage: list(cfg[stage + "_models"]) for stage in stages}
    arms["spacetime"] += read_json(ROOT / attention)["additional_variants"]
    hashes = source_receipt((*EXTRA, attention, "scripts/wm21_train_series.py"))
    if not (fit / "budget/frozen.json").is_file():
        raise ValueError("The registered same-trajectory budget run must finish first")
    save_json(fit / "ablation_design.json", dict(candidates=arms, seeds=cfg["seeds"], sources=hashes,
              training=cfg, attention=read_json(ROOT / attention), split=cfg["split"],
              budget_freeze_sha256=digest(fit / "budget/frozen.json"), argv=sys.argv))
    for stage in stages:
        for rel, checksum in hashes.items():
            if digest(ROOT / rel) != checksum:
                raise ValueError(f"Preregistered source changed before {stage}: {rel}")
        cmd = [sys.executable, "-B", "-u", str(ROOT / "scripts/wm21_train_variants.py"),
               "--stage", stage, "--v1-run", str(args.v1_run), "--output", str(fit / stage)]
        if stage == "observation":
            cmd += ["--observation", str(args.run / "observation")]
        with (fit / (stage + ".log")).open("x", encoding="utf8") as log:
            print(f"Starting {stage}", flush=True)
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"Finished {stage}", flush=True)


if __name__ == "__main__":
    main()
