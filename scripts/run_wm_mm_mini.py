"""One-command local mini sprint: unpack, audit, smoke, freeze, train, score, publish."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from mini_archive import prepare


REPO = Path(__file__).resolve().parents[1]
DATA = Path("F:/3D-Perception-Lab/data/nuscenes_mini")
OUTPUTS = Path("F:/3D-Perception-Lab/outputs")
CONFIG = REPO/"configs/wm_mm_mini.json"
FIGURES = ("mm_wm_alignment_check.png", "mm_wm_bev_compare.png", "mm_wm_3d_recovery_cases.png")
sys.path.insert(0, str(REPO/"src"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def v23_config(config):
    cfg = json.loads(config.read_bytes())
    if not cfg.get("split") or not cfg.get("metadata_sha256"):
        raise ValueError("V2.3-Fix requires the original frozen mini scene split")
    cfg["experiment_version"] = "v2.3-fix"
    cfg["grid"]["z"] = [0.30, 3.50]
    cfg["observation"] = dict(z_edges=[0.30, 1.0, 1.80, 3.50], ray_stride=8,
                              minimum_sensor_range_m=1.5, free_rule="any_lower_two")
    cfg["camera_levels_m"] = [0.35, 0.95, 1.65, 2.50]
    cfg["recovery"].update(z=[-0.50, 3.50], max_points=[512, 1024], points_per_bev_cell=2)
    return cfg


def freeze(data, root, run, config):
    from mini_recovery_eval import save_csv
    stats = data.scene_statistics()
    chosen = data.freeze_split(stats)
    cfg = v23_config(config)
    data_hashes = {t:digest(root/"v1.0-mini"/f"{t}.json")
                   for t in ("scene","sample","sample_data","sample_annotation","calibrated_sensor","ego_pose")}
    if cfg["split"] != chosen or cfg.get("metadata_sha256") != data_hashes:
        raise ValueError("Previously frozen scene split or metadata differs; preserved prior config")
    config_copy = run/"config.json"
    if config_copy.exists():
        if json.loads(config_copy.read_bytes()) != cfg:
            raise ValueError("Preflight configuration differs from experiment configuration")
    else:
        write_json(config_copy, cfg)
    stats_by_name = {s["scene"]:s for s in stats}
    logs = {k:{stats_by_name[n]["log"] for n in names} for k,names in chosen.items()}
    shared = {f"{a}_{b}":sorted(logs[a]&logs[b]) for a,b in (("train","val"),("train","test"),("val","test"))}
    write_json(run/"split_audit.json", {"scene_split":chosen,"shared_recording_logs":shared})
    save_csv(run/"scene_inventory.csv", stats)
    return cfg


def run_command(command, logfile, *, extra_env=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(REPO/"src"),str(REPO/"scripts"),env.get("PYTHONPATH","")))
    env["PYTHONUTF8"] = "1"
    env.update(extra_env or {})
    with logfile.open("x", encoding="utf8") as log:
        process = subprocess.Popen(command, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf8", errors="replace")
        for row in process.stdout:
            log.write(row)
            log.flush()
        code = process.wait()
        if code:
            raise RuntimeError(f"Command exited {code}. See {logfile}")


def strict_tests(run, name):
    tick = datetime.now().strftime("%H%M%S_%f")
    temp = REPO/"outputs"/(run.name+"_"+name+"_"+tick)
    temp.mkdir(parents=True)
    log = run/(name+"_"+tick+".log")
    run_command([sys.executable,"-B","-W","error","-m","pytest","-q","-rs","-p","no:cacheprovider",
                 "--basetemp",str(temp/"pytest")], log,
                extra_env={"TEMP":str(temp), "TMP":str(temp), "TMPDIR":str(temp)})
    return log


def preflight(run, root, kernel):
    cfgpath = run/"config.json"
    for script, name, key in (("mini_v23_gate.py","observation_gate","gate_passed"),
                              ("mini_v23_camera_probe.py","camera_gate","passed")):
        receipt = run/(name+".json")
        if not receipt.exists():
            run_command([sys.executable,"-B",str(REPO/"scripts"/script),"--config",str(cfgpath),
                         "--data-root",str(root),"--kernel",str(kernel),"--output",str(receipt)],run/(name+".log"))
        data = json.loads(receipt.read_bytes())
        if data.get(key) is not True or data.get("config_sha256") != digest(cfgpath):
            raise ValueError(f"Missing or mismatched geometry/camera pre-training gate: {receipt}")
    log = strict_tests(run, "pretrain_pytest")
    write_json(run/"pretraining_checks.json",{
        "passed":True,"config_sha256":digest(cfgpath),"pytest_log":log.name,"pytest_sha256":digest(log),
        "observation_gate_sha256":digest(run/"observation_gate.json"),"camera_gate_sha256":digest(run/"camera_gate.json")})


def causal_replay(data, factory, scene, anchor):
    """Read the same real prefix twice; replace all future payloads in the second view."""
    import numpy as np
    import torch
    from perception_lab.world_model.mini_model import MiniWorldModel, FEATURE_KEYS

    altered = factory()
    cutoff = data.timestamp(scene,anchor)
    for key in ("_read_image","_read_lidar","_read_radar"):
        reader = getattr(altered, key)
        def changed(token, read=reader):
            if altered.sweeps[token]["timestamp"] > cutoff:
                raise AssertionError("Prediction requested a replaced future payload")
            return read(token)
        setattr(altered, key, changed)
    for sample_row in altered.sweeps.values():
        if sample_row["timestamp"] > cutoff:
            altered.sweeps[sample_row["token"]] = {**sample_row,"filename":"WITHHELD_FUTURE_FILE"}
    def deny_annotations():
        raise AssertionError("Labels requested by inference")
    altered._annotations = deny_annotations
    torch.manual_seed(1207)
    model = MiniWorldModel("M7").cpu().eval()
    for task, center in (("future",None),("posterior",0.0)):
        a = data.inputs(scene, anchor, sector_center=center)
        b = altered.inputs(scene, anchor, sector_center=center)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        def tensor(x):
            return {key:torch.from_numpy(x[key]).unsqueeze(0) for key in FEATURE_KEYS}
        with torch.no_grad():
            x, y = model(tensor(a),task=task), model(tensor(b),task=task)
        if not all(torch.equal(x[k], y[k]) for k in x):
            raise ValueError(f"Future replacement changed {task} prediction")
    return {"scene":scene,"anchor":anchor,"cutoff_us":cutoff,"observations_bitwise_equal":True,
            "cpu_M7_predictions_bitwise_equal":True,"weights":"untrained smoke only"}


def marked(text, body):
    start, stop = "<!-- WM_MINI_RESULTS_BEGIN -->", "<!-- WM_MINI_RESULTS_END -->"
    if text.count(start)!=1 or text.count(stop)!=1:
        raise ValueError("Missing or duplicate result boundaries; documents preserved")
    a,b = text.split(start)
    _,c = b.split(stop)
    return a+start+"\n\n"+body.strip()+"\n\n"+stop+c


def publish(run, cfg, *, replay=False):
    """Only expose real numbers once ALL trained groups, seeds, interventions and geometry exist."""
    import numpy as np
    from PIL import Image
    from mini_recovery_eval import save_csv
    rows = []
    for group in ("persistence",*cfg["groups"],"M7_radar_zero","M7_camera_off"):
        for seed in cfg["seeds"]:
            file = run/"metrics"/f"{group}_{seed}_summary.json"
            # Persistence can be evaluated once since it has no learned weights.
            if group=="persistence" and not file.exists() and seed != cfg["seeds"][0]:
                continue
            if group=="persistence" and not file.exists():
                found = sorted((run/"metrics").glob("persistence_*_summary.json"))
                if len(found)==1:
                    file = found[0]
            result = json.loads(file.read_bytes())
            for row in result["rows"]:
                rows.append(dict(method=group,seed=result["seed"],**row))
    aggregate = run/"paired_bev.csv"
    if replay:
        inventory = json.loads((run/"inventory.json").read_bytes())
        receipt = json.loads((run/"publication_receipt.json").read_bytes())
        completed = json.loads((run/"completed.json").read_bytes())
        if (inventory.get("official_mini_scene_names_verified") is not True
                or Path(completed["output"]).resolve() != run or receipt["scene_split"] != cfg["split"]):
            raise ValueError("Expected a completed, previously published official mini run")
        with aggregate.open(encoding="utf8", newline="") as file:
            archived = list(csv.DictReader(file))
        expected = [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows]
        if archived != expected:
            raise ValueError("Archived BEV CSV differs from the original per-seed summaries")
        if any(digest(run/"figures"/n) != receipt["figures"][n] for n in FIGURES):
            raise ValueError("Figure differs from the original publication receipt")
    else:
        save_csv(aggregate, rows)

    def miou(method, domain):
        scores = [r for r in rows if r["method"] == method and r["task"] == "future" and
                  r["sweep_offset"] == 10 and r["scene"] == "ALL" and r["domain"] == domain]
        seeds = [0] if method == "persistence" else cfg["seeds"]
        if sorted(r["seed"] for r in scores) != sorted(seeds) or any(r["iou"] is None for r in scores):
            raise ValueError(f"Missing or duplicate {method} score for {domain}")
        return float(np.mean([r["iou"] for r in scores]))

    m1, m7 = miou("M1", "known_occ"), miou("M7", "known_occ")
    echo = {g: miou(g, "whole_echo") for g in ("persistence", "M1", "M7")}
    with (run/"recovery/summary.csv").open(encoding="utf8") as f:
        geometry=list(csv.DictReader(f))
    def fmeasure(method):
        values=[float(r["fscore"]) for r in geometry if r["scene"]=="ALL" and r["method"]==method and
                r["policy"]=="equal_points" and r["budget"]==str(cfg["recovery"]["case_budget"]) and
                r["domain"]=="all" and float(r["tolerance"])==.30 and r["fscore"]]
        if not values:
            raise ValueError("No scorable recovery results")
        return float(np.mean(values))
    fs,fm = fmeasure("static"),fmeasure("M7")
    figs = run/"figures"
    for name in FIGURES:
        with Image.open(figs/name) as im:
            im.verify()
    packet = REPO/"docs/resume_20261207"
    filenames = [REPO/"README.md", *(next(packet.glob(n+"_*")) for n in ("01","02","03"))]
    evidence = (f"nuScenes v1.0-mini 十场景原型，按完整场景 6/2/2 划分，采用含平面速度的传统毫米波雷达。"
                f"两个留出场景约 +0.5 s 的全图实测回波栅格 IoU，当前帧延续 {100*echo['persistence']:.2f}%，"
                f"M1 {100*echo['M1']:.2f}%、M7 {100*echo['M7']:.2f}%（学习模型取两种子均值）。"
                f"全图按回波命中计分，空闲与未观测格均记作无回波。"
                f"前向 30° 模拟缺损、固定最多 {cfg['recovery']['case_budget']} 点，0.30 m 三维 F 为静态传播 "
                f"{100*fs:.2f}%、M7 {100*fm:.2f}%。")
    ref=f"实验编号 `{run.name}`。逐种子指标、原始 CSV 路径及内容指纹见[本轮实验证据](wm_mm_mini_evidence.json)。"
    imgs="\n\n".join(f"![{name[:-4]}](docs/figures/{name})" for name in FIGURES)
    bodies=[evidence+"\n\n"+imgs,evidence,evidence+"\n\n"+ref,
            evidence+" 两个测试场景按场景特征预选，连续扫相关，场景级推断和新域泛化仍待验证。"]
    updates=[marked(p.read_text(encoding="utf8"),body) for p,body in zip(filenames,bodies)]
    (REPO/"docs/figures").mkdir(parents=True,exist_ok=True)
    for name in FIGURES:
        shutil.copy2(figs/name, REPO/"docs/figures"/name)
    write_json(packet/"wm_mm_mini_evidence.json", {
        "run":str(run), "dataset":cfg["dataset"], "split":cfg["split"], "seeds":cfg["seeds"],
        "score_source":{str(p.resolve()):digest(p) for p in
                        (run/"paired_bev.csv",run/"recovery/summary.csv",run/"recovery/frames.csv")},
        "m1_future_iou":m1,"m7_future_iou":m7,"m1_m7_future_iou_domain":"known_occ",
        "future_whole_echo_iou":echo,"static_f":fs,"m7_f":fm,
        "future_offset_sweeps":10,"recovery_budget":cfg["recovery"]["case_budget"],"tolerance_m":.30})
    for path, new in zip(filenames, updates):
        path.write_text(new,encoding="utf8")
    if not replay:
        write_json(run/"publication_receipt.json", {"scene_split":cfg["split"],
                   "figures":{n:digest(figs/n) for n in FIGURES},"evidence":evidence})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=DATA)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--output-root",type=Path,default=OUTPUTS)
    parser.add_argument("--run-dir",type=Path,help="New V2.3-Fix directory, optionally containing current preflight receipts")
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--kernel",type=Path,help="Existing compiled wm21_trace kernel")
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--republish",type=Path,metavar="COMPLETED_RUN",
                        help="Refresh project documents from the existing read-only experiment")
    args=parser.parse_args()
    if args.republish is not None:
        run = args.republish.resolve()
        cfg = json.loads((run/"config.json").read_bytes())
        if cfg.get("experiment_version") == "v2.3-fix":
            from mini_v23_publish import publish_verified
            publish_verified(run)
        else:
            publish(run, cfg, replay=True)
        return
    root=args.data_root.resolve()
    archives=[a for a in (args.archive,root.parent/"v1.0-mini.tgz",Path.home()/"Downloads/v1.0-mini.tgz") if a]
    try:
        inventory=prepare(root,archives)
    except FileNotFoundError as exc:
        parser.exit(2, f"DATA NOT READY: {exc}\n")
    from nuscenes.utils.splits import mini_train, mini_val
    scenes = json.loads((root/"v1.0-mini/scene.json").read_bytes())
    if {s["name"] for s in scenes} != set(mini_train + mini_val):
        raise ValueError("Scene identities differ from the official mini release; real run will not start")
    inventory["official_mini_scene_names_verified"] = True
    if args.prepare_only:
        print(json.dumps(inventory))
        return
    import torch
    from wm21_observation import build_native
    from perception_lab.world_model.wm21_observation import load_traversal
    from perception_lab.world_model.mini_data import MiniData
    from mini_recovery_eval import alignment_figure, score_run
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the selected interpreter")
    run=(args.run_dir or args.output_root/("wm_mm_mini_v23fix_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    run.mkdir(parents=True,exist_ok=args.run_dir is not None)
    if any((run/p).exists() for p in ("inventory.json","fit","completed.json","train_eval.log")):
        raise FileExistsError(f"Use a fresh run directory; existing run preserved: {run}")
    scratch=run/"scratch"
    scratch.mkdir(exist_ok=True)
    for name in ("TEMP","TMP","TMPDIR","MPLCONFIGDIR","TORCH_HOME","CUDA_CACHE_PATH","TORCHINDUCTOR_CACHE_DIR"):
        local = scratch if name in ("TEMP","TMP","TMPDIR") else scratch/name
        local.mkdir(exist_ok=True)
        os.environ[name] = str(local)
    cfg=v23_config(args.config)
    if (run/"config.json").exists():
        if json.loads((run/"config.json").read_bytes())!=cfg:
            raise ValueError("Existing preflight configuration differs from frozen V2.3-Fix configuration")
    else:
        write_json(run/"config.json",cfg)
    kernel=(args.kernel or build_native(run/"native")).resolve()
    preflight(run,root,kernel)
    (run/"figures").mkdir()
    write_json(run/"inventory.json",inventory)
    native=load_traversal(kernel)
    factory=lambda: MiniData(root,kernel=native)
    data=factory()
    write_json(run/"devkit_parity.json",data.verify_devkit())
    cfg=freeze(data,root,run,args.config)
    first=cfg["split"]["train"][0]
    anchors=data.windows(first)[:20]
    if len(anchors)!=20:
        raise ValueError("Insufficient sweeps for 20-window smoke")
    write_json(run/"causality_smoke.json",causal_replay(data,factory,first,anchors[10]))
    write_json(run/"alignment_smoke.json",alignment_figure(data,first,anchors,run/"figures"/FIGURES[0]))
    command=[sys.executable,"-B",str(REPO/"scripts/mini_train.py"),"--config",str(run/"config.json"),
             "--data-root",str(root),"--kernel",str(kernel),"--device","cuda"]
    started=perf_counter()
    run_command([*command,"--output",str(run/"smoke"),"--smoke"],run/"smoke.log")
    run_command([*command,"--output",str(run)],run/"train_eval.log")
    score_run(data, run, cfg)
    from mini_v23_results import verify_results
    from mini_v23_publish import publish_verified
    verify_results(run)
    tests = strict_tests(run, "final_pytest")
    sources = [Path(__file__),*sorted((REPO/"scripts").glob("mini_*.py")),
               *sorted((REPO/"src/perception_lab/world_model").glob("mini_*.py"))]
    for source in sources:
        destination = run/"source_snapshot"/source.relative_to(REPO)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    write_json(run/"completed.json",{"seconds_after_alignment":perf_counter()-started,"output":str(run),
               "final_pytest_log":tests.name,"final_pytest_sha256":digest(tests),
               "sources":{p.name:digest(p) for p in sources}})
    publish_verified(run)
    print(run)


if __name__=="__main__":
    main()
