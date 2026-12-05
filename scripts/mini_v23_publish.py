"""Publish the verified mini rerun, leaving all numerical run archives immutable."""
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
REPORT = Path("reports/progress/nuscenes_mini_v23fix.md")
PACKET = ROOT/"docs/resume_20261207"
EVIDENCE = "wm_mm_mini_v23fix_evidence.json"
FIGURES = {"mm_wm_alignment_check.png":"LiDAR 和前雷达对齐",
           "mm_wm_bev_compare.png":"固定窗口的预测、受损后验与参考",
           "mm_wm_3d_recovery_cases.png":"固定预算的三维补点案例"}
TITLE = "nuScenes-mini 多模态世界模型（V2.3-Fix）"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def section(text, title, end, body):
    """Replace the single existing result section, preserving authored neighbours."""
    old = "<!-- WM_MINI_RESULTS_BEGIN -->"
    start = old if old in text else title
    if text.count(start) != 1:
        raise ValueError(f"No unique publication section: {title}")
    pos = text.index(start)
    stop = text.index(end,pos)
    if start == old and text.count("<!-- WM_MINI_RESULTS_END -->",pos,stop) != 1:
        raise ValueError("Incomplete legacy publication section")
    return text[:pos]+title+"\n\n"+body.strip()+"\n"+text[stop:]


def validate_readme(text):
    links = re.findall(r"\]\(([^)\n]+)\)",text)
    paths = []
    for link in links:
        if link.startswith(("https://","http://","#")):
            continue
        name = link.partition("#")[0]
        target = (ROOT/name).resolve()
        if Path(name).is_absolute() or not target.is_relative_to(ROOT) or not target.exists():
            raise ValueError(f"README link does not resolve in repository: {link}")
        paths.append(name)
    if (ROOT/".git").exists():
        check = subprocess.run(["git","check-ignore","-z","--stdin"], cwd=ROOT,
                               input=b"\0".join(p.encode() for p in paths)+b"\0",capture_output=True)
        if check.returncode not in (0,1) or check.stdout:
            raise ValueError(f"Invalid or ignored README targets: {check.stdout!r} {check.stderr!r}")


def publish_verified(run):
    run = Path(run).resolve()
    completed = load(run/"completed.json")
    cfg = load(run/"config.json")
    results = load(run/"verified_metrics.json")
    if (cfg.get("experiment_version")!="v2.3-fix" or completed["output"]!=str(run)
            or results["config_sha256"]!=digest(run/"config.json")):
        raise ValueError("Expected a completed, verified V2.3-Fix run")
    testlog = run/completed["final_pytest_log"]
    if digest(testlog)!=completed["final_pytest_sha256"]:
        raise ValueError("Final pytest log digest mismatch")
    final_test = testlog.read_text(encoding="utf8").strip().splitlines()[-1]
    gate = load(run/"observation_gate.json")
    camera = load(run/"camera_gate.json")
    if not (gate["gate_passed"] and camera["passed"]):
        raise ValueError("Publication requires both original pre-training gates")
    from PIL import Image
    for name in FIGURES:
        with Image.open(run/"figures"/name) as img:
            img.verify()

    def forecast(method, horizon, domain):
        return 100*results["forecast"][method][str(horizon)][domain]["iou"]

    def geo(method, domain="all", budget="512"):
        return 100*results["recovery"][method][budget][domain]["0.30"]["fscore"]

    with (run/"recovery/summary.csv").open(encoding="utf8",newline="") as file:
        by_scene = {r["scene"]:int(r["n_ref"]) for r in csv.DictReader(file)
                    if r["method"]=="normal" and r["policy"]=="equal_points" and r["budget"]=="512"
                    and r["domain"]=="dynamic_boxes" and float(r["tolerance"])==.30 and r["scene"]!="ALL"}
    dominant = max(by_scene,key=by_scene.get)
    fraction = 100*by_scene[dominant]/sum(by_scene.values())
    shares = {k: 100*v["rules"]["any_lower_two"]["anchor"]["free_fraction"] for k,v in gate["partitions"].items()}
    pred = {k:forecast(k,10,"whole_echo") for k in ("M1","M4","M5","M7","persistence","all_occupied","all_empty")}
    dstatic,dnormal,dshuffle = (geo(m,"dynamic_boxes") for m in ("static","normal","shuffle"))
    raw,diverse = geo("M7_raw_rank"),geo("M7_diverse")
    nums = f"静态 {dstatic:.2f}%、雷达速度补偿 {dnormal:.2f}%、速度置乱 {dshuffle:.2f}%"
    bound = f"动态参考点的 {fraction:.2f}% 来自 {dominant}。"
    reporturl = REPORT.as_posix()
    repo_report = ROOT/REPORT
    camera_folds = camera["summary"]
    forecast_rows = []
    for method in ("persistence","all_occupied","all_empty",*cfg["groups"],"M7_radar_zero","M7_camera_off"):
        values = [" / ".join(f"{forecast(method,h,domain):.2f}" for domain in
                             ("known_occ","known_free","whole_echo")) for h in (2,6,10)]
        forecast_rows.append("| "+" | ".join((method,*values))+" |")
    recovery_rows = []
    methods = ("static","normal","zero","shuffle","M7_raw_rank","M7_diverse",
               "M7_camera_off_raw_rank","M7_camera_off_diverse",
               "M7_radar_zero_raw_rank","M7_radar_zero_diverse")
    for m in methods:
        vals = [f"{geo(m,'all',b):.2f} / {geo(m,'dynamic_boxes',b):.2f}" for b in ("512","1024")]
        recovery_rows.append("| "+" | ".join((m,*vals))+" |")
    p10 = results["forecast"]
    def selection(method):
        item = results["recovery"][method]["512"]["all"]["0.30"]
        frames = results["counts"]["recovery_keyframes"]
        return (f"P {100*item['precision']:.2f}%、R {100*item['recall']:.2f}%、"
                f"CD {item['chamfer_m']:.3f} m、平均每帧覆盖 {item['distinct_bev_cells']/frames:.1f} 格")
    receive = "；".join(f"{scene} 为 {count:,} 点" for scene,count in sorted(by_scene.items()))
    ranges = []
    for fold,part in gate["partitions"].items():
        row = part["rules"]["any_lower_two"]
        a = row["anchor"]
        vals = [100*a[name+"_fraction"] for name in ("occupied","free","unknown")]
        vals += [100*row["anchor_free_by_distance"][key]["free_fraction"] for key in ("0-10m","10-20m","20-40m")]
        ranges.append("| "+fold+" | "+" | ".join(f"{x:.2f}" for x in vals)+" |")
    rep = [
        "# nuScenes-mini V2.3-Fix 定点修复与真实对照", "",
        f"运行 `{run.name}`。官方 mini 十场景，原 6/2/2 完整场景划分，四种模态组合各两个种子、各十轮，"
        "在本机 RTX 5070 Ti Laptop 上训练。两个留出场景在上一轮已揭盲，本轮作为固定回归集。"
        "留出 1094、训练 1100 与验证 1077 分属不同场景但共享采集日志。", "",
        "## 训练前门控", "",
        "BEV 障碍物高度 [0.30,3.50) m，边界 0.30/1.00/1.80/3.50 m；剔除距发射原点小于 1.5 m 的近程回波。"
        "保留向地面返回的射线穿越证据。下方两层任一层有射线穿越、整柱无命中时标为 free。"
        "这是通行高度带内的可观测证据，遮挡物后的合成区域保持 unknown。", "",
        "| 首 20 窗 | Occupied % | Free % | Unknown % | 0–10 m Free % | 10–20 m | 20–40 m |",
        "|---|---:|---:|---:|---:|---:|---:|", *ranges, "",
        f"同为每 8 个端点取一条射线，两层都穿越时的训练/验证空闲占比分别为 "
        f"{100*gate['partitions']['train']['rules']['both_lower_two']['anchor']['free_fraction']:.2f}%、"
        f"{100*gate['partitions']['val']['rules']['both_lower_two']['anchor']['free_fraction']:.2f}%。"
        "相机四个采样面为 0.35/0.95/1.65/2.50 m。用独立几何投影核对训练/验证各 80 张历史图像，"
        f"正质量区域分别占潜在 BEV 格的 {100*camera_folds['train']['mass_share_of_grid']:.2f}% 和 "
        f"{100*camera_folds['val']['mass_share_of_grid']:.2f}%，有效视野内逐格吻合。", "",
        "## 修复前后读数", "",
        "| 指标 | 原轮 | V2.3-Fix |","|---|---:|---:|",
        f"| 训练 / 验证各前 20 窗 Free | 0 / 0% | {shares['train']:.2f} / {shares['val']:.2f}% |",
        f"| 验证全占据常数的四项已知区占据 IoU 均值 | 100% | {100*gate['constant_occupied_validation_known_iou']:.2f}% |",
        f"| +10 扫全图回波 IoU，延续 / M7 | 27.15 / 12.22% | {pred['persistence']:.2f} / {pred['M7']:.2f}% |",
        f"| 512 点、0.30 m 全域 F，normal / M7 | 29.57 / 19.21% | {geo('normal'):.2f} / {raw:.2f}（raw）/ {diverse:.2f}%（diverse） |",
        f"| 相同名义预算、动态框 F，static / normal | 52.01 / 77.03% | {dstatic:.2f} / {dnormal:.2f}% |", "",
        "旧轮全图回波的高度为 [−2,3) m，新轮仅考察障碍物带。三维参考从 [−2,3) m 改为 [−0.5,3.5) m。"
        "新版等额几何池同样剔除可证自由冲突，且共同预算受 cap=2 限制。表中跨版原值描述各自协议；"
        "方法优劣应在同一版、同一指标支持上比较。", "",
        "## 固定场景预测", "",
        "每格依次为已知区占据 IoU / 已知区空闲 IoU / 全图障碍物回波 IoU（%）。逐种子先合并格次，后对种子等权平均。"
        "未知格仅在全图回波指标中按无回波计。", "",
        "| 方法 | +2 扫（约 0.1 s） | +6 扫（约 0.3 s） | +10 扫（约 0.5 s） |","|---|---:|---:|---:|",
        *forecast_rows, "",
        f"固定新版支持域，+10 扫 M7 全图回波 IoU 相对延续为 {pred['M7']-pred['persistence']:+.2f} 个百分点。"
        f"M4 相对 M1 为 {pred['M4']-pred['M1']:+.2f} 个百分点；冻结 M7 同一权重关闭相机后为 "
        f"{100*(p10['M7_camera_off']['10']['whole_echo']['iou']-p10['M7']['10']['whole_echo']['iou']):+.2f} 个百分点。"
        "前者比较分别训练的模型，后者测量推理时移除输入的影响。无同期单独只换相机平面的重训，不能单独估计高度修复的效应。",
        "", "## 固定 30° 模拟缺损的三维恢复", "",
        "每格为全域 / 动态框三维 F（%，0.30 m）。候选均来自历史 LiDAR 实测行，normal 为雷达速度补偿。"
        "raw 按占据概率乘以一减不确定度排序，diverse 同分数逐 0.25 m XY 格轮询，每格最多两点。"
        "normal、M7_raw_rank 和 M7_diverse 共享补偿后的候选。速度置乱对照在几何传播端改变速度与候选，"
        "M7 雷达置零干预同时改变网络速度输入和传播候选。相机拔除只改变网络路径。", "",
        "| 方法 | 512 点预算 | 1,024 点预算 |","|---|---:|---:|",*recovery_rows,"",
        f"512 点、0.30 m 时，normal 相对 static 的动态框 F 差值为 {dnormal-dstatic:+.2f} 个百分点，"
        f"相对 shuffle 为 {dnormal-dshuffle:+.2f} 个百分点。"
        f"同一补偿候选池内，raw 相对 normal 的全域 F 差值为 {raw-geo('normal'):+.2f} 个百分点，"
        f"diverse 相对 raw 为 {diverse-raw:+.2f} 个百分点。", "",
        f"可用实际输出与隐藏实测点解释空间取舍。normal 为 {selection('normal')}；raw 为 {selection('M7_raw_rank')}；"
        f"diverse 为 {selection('M7_diverse')}。CD 为双侧非空帧的平均双向最近邻距离，零供点帧仍计入汇总召回。"
        "unfiltered 对四种传播方式保留全部原始候选；若绕过学习选点，raw 和 diverse 都回到相同的 normal 原始传播。", "",
        f"两个留出场景的动态参考点数量为 {receive}。{bound} 动态框内只评价实际落入框内的输出。"
        "512 和 1024 均为上限，缺历史或供点不足帧仍纳入。全部档位、实际分母、0.25 m 容差、"
        "全量传播、风险–覆盖与训练时延可在下方 F 盘实测表核对。", "",
        "三项修改在同一次训练中生效，跨版本差异不能单独归因给相机高度或某一项修复。"
        "传统毫米波雷达提供补偿平面速度；动态参考集中且连续帧相关，跨场景收益仍需独立采集片段检验。", "",
        "## 复现及审核", "",
        "从项目目录执行以下命令，新运行会先通过几何、相机和全仓测试门控。", "",
        "```powershell",r"& .\.venv-nuscenes-mini\Scripts\python.exe -B scripts\run_wm_mm_mini.py","```","",
        f"最终全仓：`{final_test}`。数据、运行缓存和权重在 F 盘，代码与公开展示图在 E 盘。"
        "当前状态为开发验证，用户验收另行记录。", "",
        f"[数值复算、逐种子与风险覆盖]({run.as_posix()}/mini_v23_results.md) · "
        f"[训练日志]({run.as_posix()}/train_eval.log) · [配置]({run.as_posix()}/config.json) · "
        f"[原始三维逐帧结果]({run.as_posix()}/recovery/frames.csv) · [前置检查]({run.as_posix()}/pretraining_checks.json) · "
        f"[最终测试]({testlog.as_posix()}) · [三维风险与覆盖]({run.as_posix()}/figures/mm_wm_risk_coverage.png) · "
        "[旧轮逐帧计数及协议](nuscenes_mini_chatgpt_review_20261204.md)",""]
    repo_report.write_text("\n".join(rep),encoding="utf8")

    first = ("在 nuScenes-mini 10 场景原型上，将前视图像与雷达回波对齐至 20 Hz LiDAR 扫描；"
             "13,263 份雷达文件与官方 devkit 逐文件核对。修复自车系射线监督后，四组模型各训两个种子，"
             f"+0.5 s 全图障碍物回波 IoU 为延续 {pred['persistence']:.2f}%、三模态 M7 {pred['M7']:.2f}%。")
    second = (f"在真实历史点上模拟 30° 缺损，以每帧最多 512 点、0.30 m 容差对照动态框三维 F：{nums}。"
              f"{bound} 使用常规毫米波雷达的补偿平面速度，实验范围不含 4D 成像雷达。")
    link = f"[V2.3-Fix 配对实测]({reporturl})"
    figures = "\n\n".join(f"![{caption}](docs/figures/{name})" for name,caption in FIGURES.items())
    blocks = [
        (ROOT/"README.md","## "+TITLE,"\n**跨序列复验与部署核对",
         f"{first}\n\n{second} 固定预算下，同一补偿池的原始排序 / 均匀选点全域 F 为 {raw:.2f}% / {diverse:.2f}%。{link}\n\n{figures}"),
        (next(PACKET.glob("01_*.md")),"### "+TITLE,"\n**Robot-Perception-Lab",f"- {first}\n- {second}"),
        (next(PACKET.glob("02_*.md")),"### "+TITLE,"\n旧 SOR 观察",
         f"{first}\n\n{second}\n\n上述预测和补点各有独立评价支持。所有数值按方法使用本轮同一参考比较。"
         f"[数值与来源哈希]({EVIDENCE}) · [完整表](../../{reporturl})"),
        (next(PACKET.glob("03_*.md")),"### "+TITLE,"\n## RGB-D 与机械臂仿真",
         f"**如何验证射线产生了可用的监督？** 在已知区域分别检查两类 IoU，同时计算两条常数和当前帧延续。"
         f"训练、验证前 20 个锚帧的 free 分别为 {shares['train']:.2f}%、{shares['val']:.2f}%，"
         "并用遮挡物后方保持未知的合成测试检查穿透。\n\n"
         f"**如何判断速度与选点贡献？** 同一缺损和预算下比较速度原值、置零和置乱，动态框内三维 F：{nums}。"
         f"对同一补偿池再比较 raw / diverse，全域 F 为 {raw:.2f}% / {diverse:.2f}%。{bound}"
         "相机拔除和雷达置零干预使用冻结权重。传统毫米波雷达输出补偿平面速度，不能外推到 4D 成像雷达。")]
    edits = {}
    for path,title,end,body in blocks:
        original=path.read_text(encoding="utf8")
        if path.name=="README.md" and "\n**既有 KITTI 时序实测**" in original:
            end="\n**既有 KITTI 时序实测**"
        updated=section(original,title,end,body)
        if path.name.startswith("01_"):
            previous="用 KITTI 时序 BEV 建立未来回波和模拟扇区补点的因果评估。"
            concise=(f"在 nuScenes-mini 10 场景上验证多模态时序预测；30° 模拟缺损、每帧最多 512 点时，"
                     f"传统雷达速度补偿的动态框三维 F 为 {dnormal:.2f}%，速度置乱为 {dshuffle:.2f}%"
                     f"（0.30 m，动态参考主要来自一个场景）。")
            if previous in updated:
                updated=updated.replace(previous,concise,1)
            else:
                signature=(r"在 nuScenes-mini 10 场景上验证多模态时序预测；30° 模拟缺损、每帧最多 512 点时，"
                           r"传统雷达速度补偿的动态框三维 F 为 [0-9.]+%，速度置乱为 [0-9.]+%"
                           r"（0.30 m，动态参考主要来自一个场景）。")
                updated,n=re.subn(signature,lambda _:concise,updated)
                if n != 1:
                    raise ValueError("One-page resume section changed; review before updating")
        if path.name=="README.md" and "**最近完成的时序实测**" in updated:
            before,rest=updated.split("**最近完成的时序实测**",1)
            kitti,mini=rest.split(title,1)
            mini=mini.replace(end,"\n**既有 KITTI 时序实测**"+kitti.rstrip()+"\n"+end,1)
            updated=before+title+mini
        edits[path]=updated
    validate_readme(edits[ROOT/"README.md"])
    evidence = dict(run=str(run),version=cfg["experiment_version"],split=cfg["split"],seeds=cfg["seeds"],
                    test_log=final_test, train_val_free_percent=shares, plus_10_whole_echo_percent=pred,
                    recovery_dynamic_F_percent=dict(static=dstatic,normal=dnormal,shuffle=dshuffle),
                    recovery_whole_F_percent=dict(raw_rank=raw,diverse=diverse),
                    dynamic_reference_points_by_scene=by_scene,inputs={
                        p:digest(run/p) for p in ("config.json","observation_gate.json","camera_gate.json",
                                                 "verified_metrics.json","recovery/frames.csv","network_complete.json")})
    for name in FIGURES:
        shutil.copy2(run/"figures"/name,ROOT/"docs/figures"/name)
    (PACKET/EVIDENCE).write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    for path,updated in edits.items():
        path.write_text(updated,encoding="utf8")
