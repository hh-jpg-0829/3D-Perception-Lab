"""Run CPU geometry or a complete KITTI → frozen PointPillars → corrected R40 pipeline."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shlex
import subprocess
import sys

from run_v4_benchmark import DEFAULT, PROFILES, ROOT, benchmark, save_json, table
from run_v4_recovery import recovery


def linux_path(path):
    text = str(path)
    drive = PureWindowsPath(text)
    if drive.is_absolute() and len(drive.drive) == 2 and drive.drive[1] == ":":
        return "/mnt/" + drive.drive[0].lower() + "/" + "/".join(drive.parts[1:])
    return Path(path).as_posix()


def linux_command(config, name, arguments):
    source = config["openpcdet"]
    cuda = config["cuda_home"]
    root = linux_path(ROOT)
    env = ["env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1",
           "NUMBA_NUM_THREADS=2", "NUMBA_FORCE_CUDA_CC=12.0", f"CUDA_HOME={cuda}",
           f"LD_LIBRARY_PATH={cuda}/lib64:/usr/lib/wsl/lib:{cuda}/nvvm/lib64",
           f"PYTHONPATH={source}:{root}/src"]
    prefix = ["wsl.exe", "-d", config["wsl_distribution"], "--"] if os.name == "nt" else []
    return prefix + env + [config["linux_python"], "-Bu", f"{root}/scripts/{name}", *arguments]


def checked_run(command, outfile):
    with outfile.open("x", encoding="utf8") as stream:
        stream.write(shlex.join(command) + "\n")
        stream.flush()
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def next_output(root, name):
    path = root / name
    index = 1
    while path.exists() or (root / (path.name + ".log")).exists():
        index += 1
        path = root / f"{name}_attempt_{index}"
    return path


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree_hashes(path):
    return {p.relative_to(path).as_posix(): file_hash(p) for p in sorted(path.rglob("*")) if p.is_file()}


def input_plan(config_path, profile):
    config = json.loads(config_path.read_bytes())
    dependencies = [config["geometry_protocol"],config["recovery_config"],"configs/v4_conditions.json",
                    "scripts/run_v4_benchmark.py","scripts/run_v4_recovery.py","scripts/run_v4_full_pipeline.py",
                    "scripts/v4_geometry_benchmark.py", "src/perception_lab/pointcloud/kitti.py",
                    "src/perception_lab/pointcloud/processing.py","src/perception_lab/geometry/homogeneous.py",
                    *[f"src/perception_lab/robustness/{n}.py" for n in
                      ("v4_research","v4_recovery","v4_pairs","v4_confidence")]]
    if profile != "cpu-smoke":
        dependencies += ["configs/v4_detector.json","scripts/v4_detector.py","scripts/v4_detector_score.py",
                         "scripts/v4_detector_report.py","scripts/v35_detect_run.py","scripts/v35_ap_score.py",
                         "scripts/run_v4_detection_eval.py","src/perception_lab/evaluation/rotated_iou.py",
                         config["checkpoint"]]
    return dict(profile=profile, config=config, config_sha256=file_hash(config_path),
                protocol=2, dependencies_sha256={str(n):file_hash(ROOT / n) for n in dependencies})


def stage(root, name, operation):
    marker = root / f"{name}_complete.json"
    if marker.exists():
        data = json.loads(marker.read_bytes())
        path = root / data["directory"]
        if (path.parent != root or not path.is_dir() or tree_hashes(path) != data.get("files_sha256")
                or any(data["files_sha256"].get(f) != h for f,h in data["receipts"].items())):
            raise ValueError(f"Completed {name} stage was changed")
        return path
    path = next_output(root, name)
    receipts = operation(path)
    files = tree_hashes(path)
    save_json(marker, dict(directory=path.name, receipts={f:files[f] for f in receipts}, files_sha256=files))
    return path


def render(output, profile, pairs, geo, run, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from v4_detector_report import plot_ap

    output.mkdir(parents=True)
    metrics = table(geo / "geometry.csv")
    r3 = table(geo / "research.csv")
    conditions = list(dict.fromkeys(row["condition"] for row in metrics))
    methods = list(dict.fromkeys(row["method"] for row in metrics))
    fig, ax = plt.subplots(figsize=(9,4.5), layout="constrained")
    for method in methods:
        values = []
        for cond in conditions:
            group = [float(row["f_score"]) for row in metrics if row["method"] == method and row["condition"] == cond]
            values.append(sum(group)/len(group))
        ax.plot(conditions, values, marker="o", label=method)
    ax.tick_params(axis="x", labelrotation=25)
    ax.set_ylabel("Mean F-score at 0.20 m")
    ax.set_title(f"{profile} | paired measured-point geometry")
    ax.legend(fontsize=8)
    fig.savefig(output/"geometry.png", dpi=120)
    plt.close(fig)
    report = [f"# V4 流水线运行报告 · {profile}", "",
              f"几何评分 {len(metrics)} 组。逐行记录见 [geometry.csv](../{geo.name}/geometry.csv)。",
              f"启发式可信度试运行 {len(r3)} 组。[逐点输出索引](../{geo.name}/research.csv)。",
              f"[配对输入与哈希](../{pairs.name}/manifest.csv) · [几何图](geometry.png)"]
    if run:
        info = json.loads((run / "complete.json").read_bytes())
        receipt = json.loads((scores / "receipt.json").read_bytes())
        if receipt["frames"] != info["frames"] or receipt["ap_cells"] != 18 * info["branches"]:
            raise ValueError("Corrected AP coverage does not agree with inference")
        plot_ap(table(scores / "ap_r40.csv"), output / "moderate_ap.png", frame_count=info["frames"])
        report.extend(["", f"真实 KITTI Object {info['frames']} 帧 × {info['branches']} 个分支，"
                       f"推理失败 {info['failures']}，干净输出逐字段与冻结文件一致 {info['clean_exact']} 帧。"
                       f"修复后的评分输出 {receipt['ap_cells']} 个 AP_R40 单元。",
                       f"[AP 表](../{scores.name}/ap_r40.csv) · [分组指标](../{scores.name}/strata.csv) · "
                       f"[AP 图](moderate_ap.png) · [逐帧耗时](../{run.name}/frames.csv)",
                       "小样本 AP 用来检验评分链，正式性能见完整历史验证划分。"])
    else:
        report.extend(["", "CPU 烟雾使用合成场景，运行配对、恢复、身份追踪、启发式打分及几何评价。"
                       "PointPillars 与检测 AP 在 KITTI 模式单独实测。"])
    for figure in output.glob("*.png"):
        with Image.open(figure) as im:
            im.verify()
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf8")


def run_pipeline(out, config_path, profile, resume=False):
    plan = input_plan(config_path,profile)
    config = plan["config"]
    if resume and out.exists():
        if json.loads((out / "plan.json").read_bytes()) != plan:
            raise ValueError("Refusing to resume with different configuration")
    else:
        out.mkdir(parents=True, exist_ok=False)
        save_json(out / "plan.json", plan)
    def make_pairs(path):
        benchmark(path, config_path, profile)
        return ["manifest.csv", "receipt.json"]
    pairs = stage(out,"benchmark",make_pairs)
    if resume:
        # R0 stores real source references separately from paired observations.
        raw = {(row["path"],row["clean_sha256"]) for row in table(pairs/"manifest.csv")}
        if any(file_hash(Path(path)) != digest for path,digest in raw):
            raise ValueError("Raw geometry input differs from its captured identity")
    def make_recovery(path):
        recovery(pairs, path, config_path)
        return ["geometry.csv", "research.csv", "receipt.json"]
    geo = stage(out, "recovery", make_recovery)
    detected = scored = None
    if profile != "cpu-smoke":
        count = config["smoke_object_frames"] if profile == "kitti-smoke" else 3769
        def detect(path):
            args = ["--sample-count",str(count),"--out",linux_path(path),"--source",config["openpcdet"],
                    "--training",linux_path(config["object_training"]),"--checkpoint",linux_path(config["checkpoint"]),
                    "--clean-reference",linux_path(config["clean_reference"])]
            checked_run(linux_command(config,"v4_detector.py",args), out / (path.name + ".log"))
            info = json.loads((path/"complete.json").read_bytes())
            if (info["frames"],info["branches"],info["clean_exact"],info["failures"]) != (count,17,count,0):
                raise ValueError("Incomplete inference or clean parity mismatch; AP withheld")
            return ["complete.json","manifest.csv","freeze.json","frames.csv",*[p.name for p in sorted(path.glob("*.pkl"))]]
        detected = stage(out,"inference",detect)
        if resume:
            training = Path(config["object_training"])
            for row in table(detected/"manifest.csv"):
                for kind,ext in (("velodyne","bin"),("image_2","png"),("label_2","txt"),("calib","txt")):
                    file = training/kind/(row["frame"]+"."+ext)
                    if file_hash(file) != row[kind+"_sha256"]:
                        raise ValueError(f"Raw detection input changed: {file}")
        def score(path):
            args = ["--run",linux_path(detected),"--out",linux_path(path),
                    "--training",linux_path(config["object_training"]),
                    "--source",config["openpcdet"]+"/pcdet/datasets/kitti/kitti_object_eval_python",
                    "--wheels",linux_path(config["scoring_wheels"])]
            checked_run(linux_command(config,"run_v4_detection_eval.py",args), out / (path.name + ".log"))
            return ["receipt.json","ap_r40.csv","operating_points.csv","strata.csv"]
        scored = stage(out,"scores",score)
    def report(path):
        render(path, profile, pairs, geo, detected, scored)
        return [p.name for p in sorted(path.iterdir())]
    summary = stage(out,"report",report)
    print(summary / "report.md",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="cpu-smoke")
    parser.add_argument("--config",type=Path,default=DEFAULT)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--resume",action="store_true",help="Reuse verified complete stages of the same run.")
    args = parser.parse_args()
    run_pipeline(args.output.resolve(), args.config.resolve(), args.profile, args.resume)
