"""Summarize a finished nuScenes-mini run without opening predictions or training data."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


INTERVENTIONS = ("M7_radar_zero", "M7_camera_off")
REPORT = "mini_research_results.md"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value, factor=1.0):
    if value is None or value == "":
        return "—"
    x = float(value) * factor
    if not math.isfinite(x):
        raise ValueError(f"Nonfinite result: {value}")
    return f"{x:.3f}"


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def require(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Incomplete run, missing or empty: {path}")
    return path


def summarize(run):
    config = load(run / "config.json")
    protocol = load(run / "network_protocol.json")
    completion = load(run / "network_complete.json")
    seeds, groups = config["seeds"], config["groups"]
    if completion["models"] != len(groups) * len(seeds) or protocol["split"] != config["split"]:
        raise ValueError("Network completion or split disagrees with frozen configuration")
    methods = ("persistence", *groups, *INTERVENTIONS)
    horizons = config["target_offsets"]
    protocol_note = (
        "以原始扫描偏移标注预测时长。whole_echo 将整幅栅格中的实测回波作阳性，"
        "在未知处预测占据也会计入其假阳性。它衡量与可见回波的一致性，不能独立证明物理空间空闲。"
        "known_occ 仅在 occupied 或 free 上计分。此次冻结协议的训练和验证目标审计发现 free 为零，"
        "全占据预测即可获得验证 known IoU 1。按该分数选模出现并列时保留最早轮次，"
        "该分数不能证明多模态改进。"
    )
    lines = [
        "# nuScenes-mini 多模态实验实测汇总", "",
        f"运行目录 `{run}`。训练、验证、留出场景依次为 "
        + " / ".join("、".join(config["split"][k]) for k in ("train", "val", "test")) + "。",
        f"缓存锚点数分别为 {protocol['train_anchors']}、{protocol['val_anchors']}、{protocol['test_anchors']}。"
        "未来任务只取完整窗口，当前帧缺损评估还含可用的关键帧。训练种子共用同一套留出场景。",
        "", "## 未来可见回波与当前帧缺损扇区", "", protocol_note, "",
        "M1 使用 LiDAR，M4 增加相机，M5 增加前向雷达，M7 同时使用三者。"
        "persistence 直接延续最后一次输入。M7 的两项干预分别将雷达速度归零和关闭相机，复用冻结权重。",
    ]
    score_rows, dynamic_rows, speed_rows, fit_rows = [], [], [], []
    results = {}
    for method in methods:
        for seed in ([0] if method == "persistence" else seeds):
            packet = load(run / "metrics" / f"{method}_{seed}_summary.json")
            if (packet["method"], packet["seed"]) != (method, seed):
                raise ValueError(f"Mismatched packet for {method}/{seed}")
            scores = {(r["task"], r["sweep_offset"], r["domain"]): r for r in packet["rows"] if r["scene"] == "ALL"}
            results[method, seed] = scores
            for task, offsets in (("future", horizons), ("posterior", [0])):
                for h in offsets:
                    r = scores[task, h, "whole_echo"]
                    score_rows.append([method, seed, h, r["frames"], number(r["iou"], 100),
                                       number(r["macro_iou"], 100), number(r["precision"], 100), number(r["recall"], 100)])
                    d = scores[task, h, "dynamic_head"]
                    m = scores[task, h, "moving_box_occ"]
                    dynamic_rows.append([method, seed, h, d["tp"] + d["fn"], d["defined_frame_ious"],
                                         number(d["f1"], 100), number(d["recall"], 100), number(m["recall"], 100)])
            for scope, latency in packet["time"].items():
                speed_rows.append([method, seed, scope, latency["samples"], packet["timing_batch_size"],
                                   *(number(latency[k]) for k in ("mean_ms", "median_ms", "p95_ms"))])
            if method in groups:
                frozen = load(run / "fit" / method / f"seed_{seed}" / "frozen.json")
                fit_rows.append([method, seed, frozen["best_epoch"], frozen["epochs"], frozen["parameters"],
                                 number(frozen["training_and_validation_seconds"] / 60),
                                 number(frozen["peak_allocated_bytes"] / 2**30),
                                 number(frozen["peak_reserved_bytes"] / 2**30)])
    def headline(method, seed_group):
        vals = [results[method, seed]["future", horizons[-1], "whole_echo"]["iou"] for seed in seed_group]
        return number(mean(vals), 100) if all(x is not None for x in vals) else "—"

    short = (f"最远 +{horizons[-1]} 扫描的 whole_echo micro-IoU 为延续基线 "
             f"{headline('persistence', [0])}%、M1 {headline('M1', seeds)}%、M7 {headline('M7', seeds)}%。"
             "学习方法取各训练种子等权均值。")
    lines.extend(["", short, "", "步长 0 仅在前向 30° 模拟缺损扇区评价。"
                  "IoU、Precision 和 Recall 按各场景合并后的格次数计算，macro IoU 对有定义的逐帧 IoU 取均值。", "",
                  table(["方法", "种子", "扫描步长", "评估锚点", "micro IoU %", "macro IoU %", "Precision %", "Recall %"], score_rows),
                  "", "## 移动目标监督", "", "仅在有速度标注的关键帧计算。阳性是移动框内的实测回波。"
                  "动态头 F1 有独立监督；移动框占据 Recall 衡量同区域占据头。有效帧列统计动态头逐帧 IoU 有定义的次数。", "",
                  table(["方法", "种子", "步长", "动态真值格次", "有效帧", "动态头 F1 %", "动态头 Recall %", "移动框占据 Recall %"], dynamic_rows)])
    with require(run / "recovery/summary.csv").open(encoding="utf-8", newline="") as f:
        recovery = [r for r in csv.DictReader(f) if r["scene"] == "ALL"]
    case_budget = int(config["recovery"]["case_budget"])
    examples, risk, budget_totals = [], [], {}
    for r in recovery:
        method, policy = r["method"], r["policy"]
        capacity, margin = float(r["budget"]) if policy != "unfiltered" else None, float(r["tolerance"])
        if policy == "equal_points":
            # Compare actual emitted points before filtering to the selected views and tolerances.
            if r["domain"] == "all":
                design = (capacity, margin)
                counts = (int(r["frames"]), int(r["selected"]), int(r["n_ref"]))
                if budget_totals.setdefault(design, counts) != counts:
                    raise ValueError(f"Unequal aggregate recovery support or output count at {design}")
            if (r["domain"] == "all" and margin == .30) or capacity == case_budget:
                examples.append([method, r["seed"] or "固定", r["domain"], r["budget"], r["tolerance"],
                                 r["frames"], r["n_out"], r["n_ref"], *(number(r[k], 100) for k in ("precision", "recall", "fscore", "free_rate")),
                                 number(r["chamfer_m"]), r["cd_defined"]])
        if policy == "abstain" and method == "M7" and margin == .30:
            risk.append([r["seed"], r["domain"], r["budget"], r["frames"], r["empty_output"], r["selected"],
                         r["candidates"], number(r["coverage"], 100), number(r["risk"], 100), number(r["recall"], 100)])
    if not examples or not risk:
        raise ValueError("Missing equal-budget or risk-coverage comparisons")
    primary = {(r["method"], r["seed"]): r for r in recovery if r["policy"] == "equal_points"
               and r["domain"] == "all" and float(r["budget"]) == case_budget and float(r["tolerance"]) == .30}
    comparisons = []
    for seed in seeds:
        m7 = primary["M7", str(seed)]
        for other, other_seed in (("normal", ""), ("static", ""), ("M7_camera_off", str(seed)),
                                  ("M7_radar_zero", str(seed))):
            reference = primary[other, other_seed]
            delta = (100 * (float(m7["fscore"]) - float(reference["fscore"]))
                     if m7["fscore"] and reference["fscore"] else None)
            comparisons.append([seed, other, m7["frames"], number(m7["fscore"], 100),
                                number(reference["fscore"], 100), number(delta)])
    lines.extend(["", "## 三维补点与拒绝预测", "",
        "真值是当前真实扫描中被模拟扇区隐藏的回波；候选来自历史 LiDAR。normal、M7 和 M7_camera_off "
        "共享正常速度变换候选，zero 与 M7_radar_zero 共享零速度候选。static、normal 与 zero "
        "可能有不同的候选坐标和体素代表。因此 M7 对 normal 可对比同池筛选，M7 对 static 的差异包含候选生成和筛选两项变化。"
        "按帧以共同容量截断预算。动态框行的输出和真值只计框内点，等额约束适用于完整扇区。", "",
        f"主对照为每帧最多 {case_budget} 点、0.30 m 容差；差值为 M7 减对照的 F 分数。", "",
        table(["种子", "对照", "帧数", "M7 F %", "对照 F %", "差值 pp"], comparisons), "",
        "表中 P/R/F 按距离容差内的双向最近邻累计，Chamfer 为有定义帧上双向平均距离的帧均值。"
        "free 插入率的分母为输出点数。", "",
        table(["方法", "种子", "域", "预算", "容差 m", "帧数", "输出点", "参考点", "P %", "R %", "F %", "free 插入 %", "Chamfer m", "Chamfer 有效帧"], examples),
        "", "M7 在 0.30 m 容差下的风险为已插入点中未匹配隐藏回波的比例。覆盖率的分母为整帧候选点数，动态框行也沿用此分母。"
        "空输出时风险记为缺项。", "",
        table(["种子", "域", "不确定性上限", "帧数", "空输出帧", "全域选点", "全域候选", "覆盖 %", "风险 %", "Recall %"], risk),
        "", "## 可视化与失败案例", ""])
    for case in load(require(run / "recovery/cases.json")):
        lines.append(f"- {case['scene']}/{case['anchor']}，种子 {case['seed']}，选入 {case['selected']} 点，"
                     f"隐藏参考 {case['reference_points']} 点，M7 相对 static 的 F 变化 {number(case['delta_f_pp'])} 个百分点。"
                     f"选择规则为 `{case['selection_rule']}`。")
    for path in sorted((run / "figures").glob("*.png")):
        lines.extend(["", f"[{path.name}](figures/{path.name})"])
    lines.extend(["", "## 训练资源与推理计时", "",
        f"设备 {protocol['gpu']}，PyTorch {protocol['torch']}，全体配置共享的缓存准备耗时 {number(protocol['cache_build_seconds'])} 秒。",
        "", table(["方法", "种子", "选中轮次", "训练轮次", "参数量", "训练含验证 min", "峰值 allocated GiB", "峰值 reserved GiB"], fit_rows),
        "", "model_and_d2h 含模型计算及输出回传，cache_to_prediction 还含缓存读取和输入传输。"
        "两种计时都按批耗时除以批内样本数；原始传感器特征构建耗时单独记录。", "",
        table(["方法", "种子", "计时范围", "锚点", "批大小", "均值 ms", "中位 ms", "P95 ms"], speed_rows),
        "", "## 审核入口", "", "两个留出场景中的相邻扫描高度相关。速度是传统雷达的补偿平面速度。"
        "跨场景泛化、真实传感器缺损下的补点收益和因果机制仍需额外验证。独立审核与用户验收另行记录。", ""])
    for name in ("config.json", "network_protocol.json", "network_complete.json", "train_eval.log", "smoke.log",
                 "metrics/paired_bev.csv", "metrics/seed_summary.csv", "mini_network_cache/preprocess_timing.csv",
                 "recovery/frames.csv", "recovery/summary.csv", "recovery/lineage.csv", "recovery/times.csv"):
        require(run / name)
        lines.append(f"- [{name}]({name})")
    return "\n".join(lines) + "\n", short


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run.resolve()
    path = run / REPORT
    if path.exists():
        parser.exit(1, f"Report already exists: {path}\n")
    report, summary = summarize(run)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(summary, path, sep="\n")


if __name__ == "__main__":
    main()
