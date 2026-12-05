"""Freeze a review manifest, source snapshots, text diff and compact offline reading packet."""
import argparse
import csv
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED,ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from perception_lab.run_artifacts import git_head


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main(run,v1,out):
    out.mkdir(parents=True,exist_ok=False)
    paths=set()
    for mask in ("scripts/wm21*.py","scripts/wm_freeze.py","scripts/wm_train.py","scripts/wm_evaluate.py",
                 "scripts/wm_prepare.py","scripts/wm_v2_distribution.py","configs/wm21*.json",
                 "src/perception_lab/world_model/*.*","tests/test_wm*.py","reports/archive/audits/lidar_wm_v21*.py",
                 "reports/archive/audits/wm21*.py","reports/archive/audits/*wm*v21*.md","reports/archive/audits/*wm21*.md",
                 "reports/archive/progress/lidar_wm_v2_1*/**/*.md","reports/archive/progress/lidar_wm_v2_1_final_report.md",
                 "reports/archive/progress/lidar_wm_v21*.md","reports/archive/daily/2026-12-04_daily_progress.md",
                 "reports/archive/PROJECT_PROGRESS.md","configs/lidar_wm*.json","scripts/wm_v2_distribution.py",
                 "src/perception_lab/__init__.py","src/perception_lab/geometry/*.py",
                 "src/perception_lab/evaluation/__init__.py","src/perception_lab/fusion/__init__.py"):
        paths.update(p for p in ROOT.glob(mask) if p.is_file())
    for rel in ("src/perception_lab/geometry/homogeneous.py","src/perception_lab/fusion/projection.py",
                "src/perception_lab/evaluation/odometry.py","src/perception_lab/world_model/__init__.py"):
        paths.add(ROOT/rel)
    old=v1/"handoff/source"
    with (out/"wm_source.diff").open("x",encoding="utf8",newline="") as diff:
        for src in sorted(paths):
            rel=src.relative_to(ROOT)
            dst=out/"source"/rel
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(src.read_bytes())
            if src.suffix not in (".py",".json",".cpp"):
                continue
            before=old/rel
            a=before.read_text(encoding="utf-8-sig").splitlines(keepends=True) if before.is_file() else []
            b=src.read_text(encoding="utf-8-sig").splitlines(keepends=True)
            diff.writelines(difflib.unified_diff(a,b,fromfile="v1/"+rel.as_posix() if before.is_file() else "/dev/null",
                                                 tofile="v21/"+rel.as_posix()))
    head=git_head(ROOT)
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip() if head else None
    status=subprocess.check_output(["git","status","--short","--branch","-uall"],cwd=ROOT) if head else b"Git metadata unavailable.\n"
    (out/"git_status.txt").write_bytes(status)
    (out/"source_version.json").write_text(json.dumps(dict(branch=branch,head=head,
            files=len(paths),baseline=str(old),source_scope="WM sources; repository has prior uncommitted work"),indent=2),encoding="utf8")
    inventory=[]
    for p in sorted(run.rglob("*")):
        if not p.is_file():
            continue
        rel=p.relative_to(run)
        # Temporary pytest data and superseded pre-registration run are retained locally.
        if (any(x.startswith("tmp_") or x=="__pycache__" for x in rel.parts)
                or rel.parts[:2]==("fit","budget") or rel.parts[0].startswith("handoff_incomplete")):
            continue
        inventory.append((rel.as_posix(),p.stat().st_size,sha(p)))
    with (out/"sha256.csv").open("x",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(("path","bytes","sha256"))
        w.writerows(inventory)
    with ZipFile(out/"chat_review.zip","x",compression=ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr("README.md", """# LiDAR-WM-Lite V2.1 审核入口

先读 `handoff/source/reports/archive/progress/lidar_wm_v2_1_final_report.md`，全部量化表在
`handoff/source/reports/archive/progress/lidar_wm_v2_1/metrics.md`。用 `tables/per_seed.csv` 和
`tables/three_seed.csv` 检查各方法、三个种子与各预测步长。训练轨迹在 `fit/verified/`。
请分别评价动态误报、三态两种分母、深度消融、遮挡与扇区补点的取舍，并标注证据范围。

`review/final/` 包含全量掩码复算及抽样前向核对的收据；`review/geometry/` 是
从原始扫描独立检查候选点、距离与身份的结果。便携包省略了大体积预测包、原始扫描和权重。
从原件重新验算时依照复现手册，在本机 F 盘运行。`handoff/sha256.csv` 是本地全量清单。
01 是开发诊断序列。独立数值核对、外部评审和用户验收各自记录。
""")
        for name,_,_ in inventory:
            p=run/name
            if (name.startswith(("handoff/source/","tables/","timing/","figures/","observation_analysis/","audit/","review/final/","review/geometry/"))
                    or p.name in ("receipt.json","frozen.json","epochs.csv","checkpoint.json","dynamic_calibration_07.csv",
                                  "preregistration.json","depth_decision.json","ablation_design.json","geometry.csv",
                                  "wm_source.diff","source_version.json","observability_and_moving.png","resume_receipt.json",
                                  "ablation_depth_decision.json","range_coverage.csv","density.csv",
                                  "curves_rebuild_check.json","review_final_stdout.log")
                    or (name.startswith("tests/") and p.suffix==".log")
                    or ("curves/" in name and p.suffix in (".png",".csv"))):
                if p.suffix not in (".npz",".pt",".dll"):
                    z.write(p,name)
        z.write(out/"sha256.csv","handoff/sha256.csv")
    print(json.dumps(dict(files=len(inventory),bytes=sum(n for _,n,_ in inventory),
                          zip_bytes=(out/"chat_review.zip").stat().st_size,zip_sha256=sha(out/"chat_review.zip"))))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for p in ("run","v1","output"):
        cli.add_argument("--"+p,required=True,type=Path)
    a=cli.parse_args()
    main(a.run,a.v1,a.output)
