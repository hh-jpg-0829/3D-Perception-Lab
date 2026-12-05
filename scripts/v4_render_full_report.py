"""Write the human-readable full-set report from checked AP, strata and latency tables."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    root=a.root.resolve()
    tab=root/"coverage_tables"
    evidence=json.loads((tab/"receipt.json").read_text())
    own=json.loads((root/"detection_coverage/completed.json").read_text())
    primary=json.loads((root/"r2/full_run/complete.json").read_text())
    cond={"clean":"Clean","beam_missing":"缺线","outlier_injection":"均匀注入","cross_talk":"串扰代理","incomplete_echo":"弱回波删除代理"}
    method={"no_processing":"原样","sor":"SOR","ror":"ROR","range_fill":"门控补点"}
    classes=("Car","Pedestrian","Cyclist")
    ap={(r["condition"],r["method"],r["category"]):float(r["ap_percent"]) for r in read(tab/"paired_ap_deltas.csv")
        if r["difficulty"]=="moderate" and r["metric"]=="3d"}
    groups={(r["condition"],r["method"],r["category"],r["group"]):r for r in read(tab/"strata.csv")}
    rates={(r["condition"],r["method"],r["category"]):r for r in read(tab/"operating_points.csv")}
    speed=read(tab/"all_fresh_latency.csv")
    lines=[]
    add=lines.append
    def link(label,path):
        return f"[{label}]({(root/path).as_posix()})"
    add("# V4 · KITTI Object 完整验证集的几何处理与检测对照")
    add("2026-12-01。本报告使用相同 3,769 个原始扫描、点云读序、标定、真实三维框、官方权重、FOV 与检测门限。七种模拟退化全部进入了 R0；R2 在其中四种代表性退化上做完整检测对照。单个原始扫描在每个分支只计一次。")
    add("## 哪些结果是事前登记的")
    add("120 帧初评按官方验证清单等距取样。完整串扰对照在查看初评 AP 前锁定。看到初评结果后，实测的并行吞吐表明可以把余下三个既有条件整体扩展至全量。本报告纳入这三种条件的全部四个既有方法，权重、参数和种子规则保持冻结。此次补充属于同一公开验证集上的描述性评价。补充收据继承的 sample_rule、stopping 两个字段描述历史 120 帧试验；其全量范围由 selection、execution、3,769 个明确 ID 和输出身份记录界定。")
    add(f"全量共有 **{evidence['branches']} 个分支、{3769*evidence['branches']:,} 份帧–分支输出**。Clean 的全部 3,769 份浮点预测来自 V3.5；本轮在 120 帧上重新运行 Clean 并逐字段吻合。每个退化处理分支复用 120 份初评预测并新算 3,649 帧，运行失败数为 {own['failed']+primary['failed']}。评分包括三类、两种框几何、三种难度，共 {evidence['ap_rows']} 个 AP。"+" · ".join([link("初评协议","r2/run/freeze.json"),link("串扰登记","r2/full_freeze/receipt.json"),link("其余条件登记","detection_coverage/freeze.json")]))
    add("## Moderate 三维框 AP_R40")
    add("单位为百分数。最后三列是与同一退化原样输入相比的百分点变化，评价使用同一批验证样本及原生 KITTI 评分。")
    table=["| 观测 | 处理 | 汽车 | 行人 | 骑行者 | Δ汽车 | Δ行人 | Δ骑行者 |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for c,label in cond.items():
        for m,name in method.items():
            if (c,m,"Car") not in ap:
                continue
            values=[ap[c,m,k] for k in classes]
            diffs=[ap[c,m,k]-ap[c,"no_processing",k] for k in classes]
            cells=[label,name,*[f"{n:.2f}" for n in values],*[f"{n:+.2f}" if m!="no_processing" else "—" for n in diffs]]
            table.append("| "+" | ".join(cells)+" |")
    add("\n".join(table))
    add(" · ".join([link("306 项 3D 与 BEV AP 原值","coverage_tables/all_ap_r40.csv"),link("相对 Clean 及同条件的变化","coverage_tables/paired_ap_deltas.csv"),link("全量 AP 图","coverage_tables/full_moderate_ap.png")]))
    add("## 远距、稀疏目标及误报率")
    add("固定分数 0.1；远距指相机 Z ≥40 m；稀疏指干净扫描中原三维框内至多 10 个点。分组只用于事后评价。KITTI 规则忽略某些检测–GT 配对，TP+FN 分母随分支可能略变。误报框占比为 FP/(TP+FP)，另报 FP/帧。背景真负数无自然定义。")
    table=["| 条件 / 汽车处理 | 远距命中 / 可评 | 稀疏命中 / 可评 | 整体 Precision | 整体 Recall | 漏检率 | FP/帧 |","|---|---:|---:|---:|---:|---:|---:|"]
    for c in ("clean","cross_talk","incomplete_echo","beam_missing","outlier_injection"):
        for m in (("no_processing",) if c=="clean" else ("no_processing","sor","range_fill")):
            far=groups[c,m,"Car","far"]
            sparse=groups[c,m,"Car","sparse"]
            r=rates[c,m,"Car"]
            table.append(f"| {cond[c]} / {method[m]} | {far['hit']} / {far['denominator']} | {sparse['hit']} / {sparse['denominator']} | {100*float(r['precision']):.2f}% | {100*float(r['recall']):.2f}% | {100*float(r['miss_rate']):.2f}% | {float(r['fp_per_frame']):.2f} |")
    add("\n".join(table))
    add("完整 51 个操作点和 204 个类别/距离/稀疏度分组都已保存。按帧、类别和 GT 行关联同一被观测对象，变化表只计两分支均可评价的对象；官方 AP 仍使用所有帧。"+" · ".join([link("P/R、漏检与误报","coverage_tables/operating_points.csv"),link("含分母的分组结果","coverage_tables/strata.csv"),link("所有成对命中变化","coverage_tables/common_gt_changes.csv")]))
    add("## 速度、显存和失败例")
    add(f"4 个 CPU 预处理线程和 1 张 GPU。串扰新增 {primary['fresh_predictions']:,} 份预测，耗时 {primary['fresh_wall_s']:.1f} s；补充三条件新增 {own['new_predictions']:,} 份，耗时 {own['wall_s']:.1f} s。各方法的新帧按统一链路记录读盘、预处理、推理及 NMS。补充与串扰采用多线程，单帧延时分析优先参照 120 帧串行数据。完整批处理的 PyTorch 最大已分配 / 保留显存为 {max(float(r['peak_allocated_MiB']) for r in speed):.2f} / {max(float(r['peak_reserved_MiB']) for r in speed):.2f} MiB。"+link("逐分支平均 / 中位数 / P95、显存","coverage_tables/all_fresh_latency.csv"))
    worst=evidence["failure_example"]
    if worst:
        add(f"完整划分中，按门控补点后同一帧新增漏检最多、平手按条件及帧号排序，选出 {worst['condition']} / {worst['frame']}，共有 {len(worst['objects'])} 个目标从命中变为漏检。图中两幅图使用相同视角，标出受影响的真值框。该图体现局部失败，发生频率须查全量记录。"+link("完整划分失败图","coverage_tables/full_failure.png"))
    add("## 原始文件与重跑")
    for label,path in [("新增三条件逐帧原始预测和来源记录","detection_coverage/frames"),("串扰逐帧预测、行映射与冻结配置","r2/full_run"),("补充三条件逐帧 TP/FP/FN","coverage_scores/frame_counts.csv"),("串扰及 Clean 逐帧 TP/FP/FN","r2/full_scores/frame_counts.csv"),("补充三条件官方计数收据","coverage_scores/receipt.json"),("整批结果范围与图的选例规则","coverage_tables/receipt.json")]:
        add(link(label,path))
    add("在 E 盘仓库根目录运行 `./scripts/v4_replay_all_detection.ps1 -OutputDirectory <新目录>` 可顺序重放。需已有本机 WSL2、冻结的 OpenPCDet 环境、官方权重和完整 Object 验证成员。[分步复现与环境](../../docs/v4_interview_demo.md)")
    audit=root/"independent_review/float64_clip_recheck.json"
    if audit.is_file():
        differences=[r for r in json.loads(audit.read_bytes()) if r["absolute_discrepancy"]>1e-6]
        if differences:
            deltas=[r["absolute_discrepancy"] for r in differences]
            frames="、".join("Object/"+s for s in sorted({r["frame"] for r in differences}))
            add(f"本表使用冻结的原生 OpenPCDet 评分。独立双精度重算记录中，仍有 {len(differences)} 个 AP 相差超过 10⁻⁶ 个百分点，范围 {min(deltas):.5f}–{max(deltas):.5f} 个百分点，涉及 {frames}。"+link("双精度复算明细",audit.relative_to(root)))
    with a.output.open("x",encoding="utf8",newline="\n") as f:
        f.write("\n\n".join(lines)+"\n")


if __name__=="__main__":
    main()
